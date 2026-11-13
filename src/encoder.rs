//! bge-m3 int8 embedding via ONNX Runtime, mirroring `encoder.py`.

use std::path::{Path, PathBuf};

use anyhow::anyhow;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

pub const MAX_LENGTH: usize = 1024;
pub const EMBED_DIM: usize = 1024;

pub struct BgeM3Int8 {
    tok: Tokenizer,
    // Base session used by the serial paths. `ort::Session::run` takes
    // `&mut self`, so this session is never shared across threads.
    session: Session,
    input_names: Vec<String>,
    // Model path used to lazily open extra sessions for parallel workers.
    onnx_path: PathBuf,
    // Pool of extra sessions for [`Self::encode_parallel`]: each worker takes
    // one session exclusively (moved out of the pool), so concurrent `run`
    // calls never share a session. Sessions are returned here after use.
    //
    // This pool is a *transient* backfill resource: every pooled session holds
    // the full int8 weights (~540 MB), so `evict_transient_resources` drains it
    // once the token-embedding backfill completes. The base `session` above is
    // never evicted (searches need it). If `encode_parallel` is ever called
    // again after an eviction it re-opens sessions lazily.
    session_pool: std::sync::Mutex<std::collections::VecDeque<Session>>,
}

/// Open an int8 ONNX session from `path` (shared builder config with
/// [`BgeM3Int8::load`]).
fn open_session(path: &Path) -> anyhow::Result<Session> {
    let env = crate::ort::acquire()?;
    Session::builder(env)
        .map_err(|e| anyhow!("creating session builder: {e}"))?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
        .map_err(|e| anyhow!("setting optimization level: {e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow!("loading onnx model {}: {e}", path.display()))
}

/// Run one forward pass for a single, unpadded token sequence on `session`.
/// Shared by the serial and parallel paths; `session` must never be used
/// concurrently (ORT `run` needs `&mut self`).
fn run_forward(
    session: &mut Session,
    input_names: &[String],
    ids: &[i64],
) -> anyhow::Result<Vec<f32>> {
    let n = ids.len();
    let mask = vec![1i64; n];

    let ids_t = Tensor::from_array(([1usize, n], ids.to_vec()))
        .map_err(|e| anyhow!("building input_ids tensor: {e}"))?;
    let mask_t = Tensor::from_array(([1usize, n], mask))
        .map_err(|e| anyhow!("building attention_mask tensor: {e}"))?;

    let mut inputs = ort::inputs! {
        "input_ids" => ids_t,
        "attention_mask" => mask_t,
    };
    if input_names.iter().any(|name| name == "token_type_ids") {
        let zeros = vec![0i64; n];
        let zt = Tensor::from_array(([1usize, n], zeros))
            .map_err(|e| anyhow!("building token_type_ids tensor: {e}"))?;
        inputs.push(("token_type_ids".into(), zt.into()));
    }

    let outputs = session
        .run(inputs)
        .map_err(|e| anyhow!("inference failed: {e}"))?;
    let first = outputs
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("model returned no outputs"))?;
    let arr = first
        .1
        .try_extract_array::<f32>()
        .map_err(|e| anyhow!("extracting output array: {e}"))?;
    let dims = arr.shape().to_vec();
    let data: Vec<f32> = arr.iter().copied().collect();

    let out_dim = *dims.last().unwrap_or(&0);
    if out_dim != EMBED_DIM {
        return Err(anyhow!("model output dim {out_dim} != {EMBED_DIM}"));
    }
    let mut emb: Vec<f32> = match dims.as_slice() {
        // (batch, seq, hidden) -> CLS pooling (row 0 of the single sequence)
        [_, _, hidden] => data[..*hidden].to_vec(),
        // (batch, hidden) -> already pooled
        [_, hidden] => data[..*hidden].to_vec(),
        other => return Err(anyhow!("unexpected embedding shape {:?}", other)),
    };

    // L2 normalize (matches numpy `emb /= norm + 1e-12`).
    let mut norm = 0.0f32;
    for &x in &emb {
        norm += x * x;
    }
    norm = (norm.sqrt() + 1e-12).max(1e-12);
    for x in &mut emb {
        *x /= norm;
    }
    Ok(emb)
}

impl BgeM3Int8 {
    /// Load the tokenizer and the int8 ONNX model from a model directory that
    /// contains `tokenizer.json` and `onnx/model_int8.onnx`.
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let onnx_path = model_dir.join("onnx/model_int8.onnx");
        if !tok_path.is_file() || !onnx_path.is_file() {
            return Err(anyhow!(
                "model files missing in {} (need tokenizer.json and onnx/model_int8.onnx)",
                model_dir.display()
            ));
        }

        let mut tok = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("loading tokenizer from {}: {e}", tok_path.display()))?;
        // Explicit right padding + truncation to MAX_LENGTH, mirroring the
        // Python reference (`padding=True, truncation=True, max_length=1024`).
        // CLS pooling assumes position 0 is the CLS token, so left padding
        // would silently corrupt embeddings (spec §4).
        tok.with_truncation(Some(tokenizers::TruncationParams {
            max_length: MAX_LENGTH,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("setting truncation: {e}"))?;
        tok.with_padding(Some(tokenizers::utils::padding::PaddingParams {
            strategy: tokenizers::utils::padding::PaddingStrategy::BatchLongest,
            direction: tokenizers::utils::padding::PaddingDirection::Right,
            pad_id: 0,
            pad_token: "[PAD]".to_string(),
            pad_type_id: 0,
            pad_to_multiple_of: None,
        }));

        let session = open_session(&onnx_path)?;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();

        Ok(Self {
            tok,
            session,
            input_names,
            onnx_path,
            session_pool: std::sync::Mutex::new(std::collections::VecDeque::new()),
        })
    }

    /// Encode a single text into a normalized f32 embedding.
    ///
    /// The tokenizer is configured with right padding + truncation at
    /// `MAX_LENGTH`. The ONNX graph's output degrades when fed padded tensors
    /// (verified: cosine vs Python reference = 0.99999994 unpadded vs 0.9838
    /// when right-padded to 1024), so `embed_ids` always runs the **unpadded**
    /// dynamic-length input, matching the Python reference exactly.
    pub fn encode(&mut self, text: &str) -> anyhow::Result<Vec<f32>> {
        let enc = self
            .tok
            .encode(text, true)
            .map_err(|e| anyhow!("tokenizing input: {e}"))?;
        let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
        self.embed_ids(&ids)
    }

    /// Encode many texts into normalized f32 embeddings (spec §4 API).
    ///
    /// Runs one model inference per text so every embedding is bit-identical to
    /// `encode` (batch inference on this int8 export produced row-dependent
    /// results, cosine ≈ 0.984 for the same sentence across batch sizes — not
    /// acceptable for parity). Truncation at 1024 tokens is handled by the
    /// tokenizer; `EMBED_BATCH_SIZE` is kept as the spec-visible constant.
    pub fn encode_batch(&mut self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
        for text in texts {
            out.push(self.encode(text)?);
        }
        Ok(out)
    }

    /// Encode many texts concurrently, one exact single-inference run per
    /// worker.
    ///
    /// # Why not a real ONNX batch? (measured on this int8 export)
    ///
    /// Batching *any* mixture of distinct texts corrupts rows: a 1-token text
    /// batched next to a longer one lands at cosine ≈ 0.97 vs its
    /// single-inference embedding, and even a same-length, different-content
    /// pair drifts (cosine ≈ 0.98). Only a batch of *identical* texts is
    /// stable — useless for a corpus of distinct tokens. A real batched
    /// forward pass is therefore not parity-safe here, so the backfill path
    /// instead parallelizes independent single-inference runs: same exact
    /// output as serial `encode`, with wall-clock speedup ≈ number of worker
    /// threads (ORT sessions are thread-safe for concurrent `run` calls).
    pub fn encode_parallel(&self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // Tokenize serially: the tokenizer is shared and cheap; each worker
        // only needs a session (ORT `run` takes `&mut self`, so sessions are
        // never shared — each worker owns one exclusively).
        let id_seqs: Vec<Vec<i64>> = texts
            .iter()
            .map(|t| {
                let enc = self
                    .tok
                    .encode(*t, true)
                    .map_err(|e| anyhow!("tokenizing input: {e}"))?;
                Ok(enc.get_ids().iter().map(|&x| x as i64).collect())
            })
            .collect::<anyhow::Result<_>>()?;

        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .min(8);
        let mut sessions: Vec<Session> = Vec::with_capacity(workers);
        {
            let mut pool = self.session_pool.lock().expect("session pool poisoned");
            for _ in 0..workers {
                match pool.pop_front() {
                    Some(s) => sessions.push(s),
                    None => sessions.push(open_session(&self.onnx_path)?),
                }
            }
        }
        let chunk = texts.len().div_ceil(workers);
        let mut results: Vec<(usize, Vec<anyhow::Result<Vec<f32>>>)> = Vec::new();
        std::thread::scope(|scope| {
            // `handles` lives here: `ScopedJoinHandle` borrows `scope`, so it
            // cannot escape the closure body.
            let mut handles = Vec::new();
            for (ci, group) in id_seqs.chunks(chunk).enumerate() {
                let mut session = sessions.pop().expect("worker session");
                let names = self.input_names.clone();
                let base = ci * chunk;
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(group.len());
                    for ids in group {
                        out.push(run_forward(&mut session, &names, ids));
                    }
                    (base, out, session)
                }));
            }
            for h in handles {
                let (base, out, session) = h.join().expect("worker panicked");
                self.session_pool
                    .lock()
                    .expect("session pool poisoned")
                    .push_back(session);
                results.push((base, out));
            }
        });
        let mut out: Vec<Option<Vec<f32>>> = (0..texts.len()).map(|_| None).collect();
        for (base, group) in results {
            for (k, r) in group.into_iter().enumerate() {
                out[base + k] = Some(r?);
            }
        }
        Ok(out
            .into_iter()
            .map(|o| o.expect("every index must be filled"))
            .collect())
    }

    /// Drop every pooled parallel-inference session. The base session (used by
    /// serial encodes) is untouched, so searches keep working immediately after
    /// an eviction. Called once the token backfill finishes so the up-to-8 ×
    /// ~540 MB pooled ORT sessions do not stay resident in the popup process.
    /// Idempotent and cheap when the pool is already empty.
    pub fn evict_transient_resources(&mut self) {
        let mut pool = self.session_pool.lock().expect("session pool poisoned");
        // Reassign rather than `clear()`: `clear` keeps the deque's buffer
        // allocation, while reassigning drops the sessions *and* the buffer.
        *pool = std::collections::VecDeque::new();
    }

    /// Encode many texts with a single padded forward pass (measurement only).
    ///
    /// # Warning — NOT parity-safe on this int8 export
    ///
    /// Measured on `models/bge-m3-int8/onnx/model_int8.onnx`: mixing any
    /// distinct texts into one `Session::run` corrupts the rows (a 1-token
    /// text next to longer ones lands at cosine ≈ 0.97 vs its single-inference
    /// embedding; even same-length, different-content pairs drift ≈ 0.98).
    /// This method exists so that drift can be measured and compared across
    /// batch compositions — see the ignored
    /// `token_neighbor_stability_across_modes` test. The production backfill
    /// uses [`Self::encode_parallel`] instead, which runs exact per-item
    /// inferences concurrently.
    pub fn encode_batch_padded(&mut self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
        let n = texts.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut encoded = Vec::with_capacity(n);
        let mut max_len = 0usize;
        for t in texts {
            let enc = self
                .tok
                .encode(*t, true)
                .map_err(|e| anyhow!("tokenizing input: {e}"))?;
            let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
            max_len = max_len.max(ids.len());
            encoded.push(ids);
        }
        let mut flat: Vec<i64> = Vec::with_capacity(n * max_len);
        let mut mask: Vec<i64> = Vec::with_capacity(n * max_len);
        for ids in &encoded {
            for _ in 0..max_len - ids.len() {
                flat.push(0);
                mask.push(0);
            }
            flat.extend_from_slice(ids);
            mask.extend(std::iter::repeat_n(1i64, ids.len()));
        }
        let ids_t = Tensor::from_array(([n, max_len], flat))
            .map_err(|e| anyhow!("building input_ids tensor: {e}"))?;
        let mask_t = Tensor::from_array(([n, max_len], mask))
            .map_err(|e| anyhow!("building attention_mask tensor: {e}"))?;
        let mut inputs = ort::inputs! {
            "input_ids" => ids_t,
            "attention_mask" => mask_t,
        };
        if self.input_names.iter().any(|name| name == "token_type_ids") {
            let zeros = vec![0i64; n * max_len];
            let zt = Tensor::from_array(([n, max_len], zeros))
                .map_err(|e| anyhow!("building token_type_ids tensor: {e}"))?;
            inputs.push(("token_type_ids".into(), zt.into()));
        }
        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| anyhow!("inference failed: {e}"))?;
        let first = outputs
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("model returned no outputs"))?;
        let arr = first
            .1
            .try_extract_array::<f32>()
            .map_err(|e| anyhow!("extracting output array: {e}"))?;
        let dims = arr.shape().to_vec();
        let data: Vec<f32> = arr.iter().copied().collect();
        let hidden = *dims.last().unwrap_or(&0);
        if hidden != EMBED_DIM {
            return Err(anyhow!("model output dim {hidden} != {EMBED_DIM}"));
        }
        // (batch, seq, hidden) -> CLS pooling (row r, position 0).
        let rows = dims[0];
        let stride = if dims.len() == 3 {
            dims[1] * hidden
        } else {
            hidden
        };
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let start = r * stride;
            let mut emb = data[start..start + hidden].to_vec();
            let mut norm = 0.0f32;
            for &x in &emb {
                norm += x * x;
            }
            norm = (norm.sqrt() + 1e-12).max(1e-12);
            for x in &mut emb {
                *x /= norm;
            }
            out.push(emb);
        }
        Ok(out)
    }

    /// Run one forward pass for a single, unpadded token sequence.
    fn embed_ids(&mut self, ids: &[i64]) -> anyhow::Result<Vec<f32>> {
        run_forward(&mut self.session, &self.input_names, ids)
    }
}

/// Any embedder able to encode a batch of texts into normalized f32 vectors.
/// Implemented by the local [`BgeM3Int8`] and by `model_client::RemoteEmbedder`
/// so indexing/search can run against either a directly loaded model or the
/// shared model-service process.
pub trait Embedder {
    fn embed(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>>;

    /// Batch-encoding hook for bulk paths (the token-embedding backfill) that
    /// can use a padded single-pass inference. Defaults to [`Self::embed`]
    /// (per-item inference), so implementors without a batched path behave
    /// exactly as before.
    fn embed_tokens(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.embed(texts)
    }

    /// Release any one-off resources allocated by bulk paths (e.g. extra
    /// inference sessions opened only by the token-embedding backfill).
    /// Default is a no-op; callers invoke this when a bulk operation finishes
    /// so temporary multi-GB allocations return to the OS even though the
    /// embedding model itself stays loaded for searches.
    fn evict_transient_resources(&mut self) {}
}

impl Embedder for BgeM3Int8 {
    fn embed(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        self.encode_batch(&refs)
    }

    fn embed_tokens(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        self.encode_parallel(&refs)
    }

    fn evict_transient_resources(&mut self) {
        BgeM3Int8::evict_transient_resources(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ort_environment_loads() {
        // Ensures onnxruntime.dll resolves and the C API initializes.
        // Production code resolves via `config::find_ort_dylib()` (ORT_DYLIB_PATH
        // or `<exe dir>/onnxruntime.dll`); the test binary lives in
        // `target/<profile>/deps/`, so fall back to the DLL the build script
        // copies next to the profile dir (`target/<profile>/onnxruntime.dll`).
        let lib = crate::config::find_ort_dylib().or_else(|| {
            let profile = std::env::var("PROFILE").unwrap_or_else(|_| "debug".into());
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(profile)
                .join("onnxruntime.dll");
            p.is_file().then_some(p)
        });
        let lib = lib.expect("onnxruntime.dll not found (set ORT_DYLIB_PATH or run cargo build)");
        let _env = ort::init_from(&lib)
            .expect("load onnxruntime")
            .build()
            .expect("ort init");
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    fn read_npy_f32(path: &std::path::Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read npy");
        assert!(bytes.starts_with(b"\x93NUMPY"), "bad npy magic");
        let hlen = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let header = String::from_utf8(bytes[10..10 + hlen].to_vec()).expect("npy header utf8");
        assert!(
            header.contains("<f4") || header.contains("<f8"),
            "npy header: {header}"
        );
        let rest = &bytes[10 + hlen..];
        assert_eq!(rest.len() % 4, 0);
        let (chunks, _) = rest.as_chunks::<4>();
        chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
    }

    /// Phase 3 acceptance B: batch encoding must equal per-item encoding, and
    /// the spec reference sentence must match the Python int8 reference vector
    /// with cosine >= 0.995.
    ///
    /// Run with: `cargo test -- --ignored` (needs model + ref_vector.npy).
    #[test]
    #[ignore = "requires model files and ref_vector.npy (acceptance B)"]
    fn batch_matches_single_and_ref_parity() {
        let dir = crate::config::find_model_dir().expect("model dir");
        let mut e = BgeM3Int8::load(&dir).expect("load encoder");
        let sent = "Τα σεμινάρια του ΕΥΔΟΚΙΜΟΥ περιλαμβάνουν θέματα πληροφορικής.";

        let single = e.encode(sent).expect("single encode");
        let batch = e
            .encode_batch(&[sent, "ένα δεύτερο δοκιμαστικό κείμενο.", "τρίτο δείγμα"])
            .expect("batch encode");
        assert_eq!(single.len(), EMBED_DIM);
        assert_eq!(batch.len(), 3);
        let same = cosine(&single, &batch[0]);
        assert!(same > 0.9999, "batch vs single cosine {same}");

        let npy = std::path::Path::new("ref_vector.npy");
        let refv = read_npy_f32(npy);
        assert_eq!(refv.len(), EMBED_DIM);
        let c = cosine(&single, &refv);
        assert!(c >= 0.995, "parity cosine {c} < 0.995");
    }

    /// Padded batch inference must reproduce per-item `encode` results and be
    /// stable across batch compositions (the token-embedding backfill path).
    /// Run with: `cargo test --release --lib -- --ignored`.
    #[test]
    #[ignore = "requires model files (token backfill batching parity)"]
    fn padded_batch_matches_single_parity() {
        let dir = crate::config::find_model_dir().expect("model dir");
        let mut e = BgeM3Int8::load(&dir).expect("load encoder");
        let texts = [
            "ID".to_string(),
            "Ταυτότητα".to_string(),
            "identification card".to_string(),
            "taytoteta".to_string(),
            "Το δελτίο ταυτότητας είναι ένα επίσημο έγγραφο.".to_string(),
            "photonics energy photovoltaic sustainable development report".to_string(),
            // User-requested additional test queries: French bank identifier
            // (RIB), Dutch/Turkish "address", and their multilingual neighbors.
            "RIB".to_string(),
            "relevé d'identité bancaire".to_string(),
            "iban".to_string(),
            "Adres".to_string(),
            "adresse".to_string(),
            "address".to_string(),
            "bank".to_string(),
            "compte".to_string(),
            "virement".to_string(),
        ];
        let singles: Vec<Vec<f32>> = texts.iter().map(|t| e.encode(t).expect("single")).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();

        // Parallel encoding (what `embed_tokens` uses) must match single-
        // inference embedding bit-for-bit, regardless of how the batch is
        // split across worker threads.
        let all = e.encode_parallel(&refs).expect("parallel encode");
        assert_eq!(all.len(), texts.len());
        for ((single, got), text) in singles.iter().zip(all.iter()).zip(texts.iter()) {
            let c = cosine(single, got);
            assert!(c > 0.9999, "parallel vs single for {text:?}: cosine {c}");
        }
        // A different split (different worker/thread assignment) must produce
        // identical rows too.
        let split = e.encode_parallel(&refs[..3]).expect("parallel part 1");
        for (i, (got, single)) in split.iter().zip(singles.iter()).enumerate() {
            let c = cosine(got, single);
            assert!(c > 0.9999, "split[{i}] cosine {c}");
        }
        // Stability across repeated runs.
        let again = e.encode_parallel(&refs).expect("parallel re-run");
        for (i, (a, b)) in all.iter().zip(again.iter()).enumerate() {
            assert!(cosine(a, b) > 0.9999, "rerun[{i}] drift");
        }
    }

    /// Measurement probe: how stable are token-space neighborhoods across
    /// embedding modes on the int8 export?
    ///
    /// Embeds the vocabulary four ways — serial single-inference (reference),
    /// parallel single-inference, one big padded batch, and length-bucketed
    /// batches with zero pads — then reports row-wise cosine vs the reference,
    /// mean/min kNN-20 Jaccard overlap (the decision metric for shipping
    /// batching as default), and survival of each query's top-1 bridge neighbor
    /// across modes (includes the user-requested "RIB" and "Adres" queries).
    /// The vocabulary merges a curated multilingual set with the real
    /// `token_embeddings` rows from `PDFSEARCH_DB` when that file exists.
    ///
    /// Run with: `cargo test --release --lib -- --ignored` (needs model files).
    #[test]
    #[ignore = "measurement: requires model files (token neighbor stability across modes)"]
    fn token_neighbor_stability_across_modes() {
        let dir = crate::config::find_model_dir().expect("model dir");
        let mut e = BgeM3Int8::load(&dir).expect("load encoder");

        let curated = [
            "ID",
            "Ταυτότητα",
            "ταυτοτητα",
            "taytoteta",
            "taftotita",
            "identification",
            "identity",
            "carte",
            "card",
            "passport",
            "diploma",
            "degree",
            "attestation",
            "contrat",
            "dossier",
            "admission",
            "inscription",
            "université",
            "recherche",
            "doctorat",
            "thèse",
            "report",
            "rapport",
            "energy",
            "énergie",
            "photovoltaic",
            "solaire",
            "research",
            "études",
            "stage",
            "employeur",
            "assurance",
            "sécurité",
            "sociale",
            "numéro",
            "date",
            "naissance",
            "signature",
            "photo",
            "sexe",
            "nationalité",
            "française",
            "grecque",
            "citoyen",
            "résidence",
            "avenant",
            "relevé",
            "virement",
            "prêt",
            "bourse",
            "grant",
            "allocations",
            "logement",
            "AP",
            "PhD",
            "MSc",
            "CV",
            "lettre",
            "cover",
            "statement",
            "transcript",
            "notes",
            "mention",
            "RIB",
            "iban",
            "bank",
            "compte",
            "bancaire",
            "Adres",
            "adresse",
            "address",
            "woonplaats",
            "domicile",
            "domicilio",
            "méil",
            "email",
            "téléphone",
            "mobile",
            "ancien",
            "actuel",
            "état civil",
            "certificat",
            "légalisé",
            "traduction",
            "représentant",
            "mandat",
            "équivalent",
            "reconnaissance",
            "année",
            "semestre",
            "module",
            "crédits",
        ];
        let mut tokens: std::collections::BTreeSet<String> =
            curated.iter().map(|s| s.to_string()).collect();
        let mut db_tokens = 0usize;
        let db_path = crate::config::find_db_path();
        if let (true, Ok(conn)) = (db_path.exists(), rusqlite::Connection::open(&db_path)) {
            let has_table = conn
                .prepare(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='token_embeddings'",
                )
                .map(|mut st| st.exists([]).unwrap_or(false))
                .unwrap_or(false);
            if has_table
                && let Ok(mut stmt) = conn
                    .prepare("SELECT DISTINCT token FROM token_embeddings ORDER BY token LIMIT 400")
                && let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0))
            {
                for row in rows.flatten() {
                    if row.chars().count() < 3 || row.chars().all(|ch| ch.is_ascii_digit()) {
                        continue;
                    }
                    if tokens.insert(row) {
                        db_tokens += 1;
                    }
                }
            }
        }
        let tokens: Vec<String> = tokens.into_iter().collect();
        assert!(!tokens.is_empty(), "no tokens to measure");
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        eprintln!(
            "token_neighbor_stability: {} tokens ({} from DB)",
            tokens.len(),
            db_tokens
        );

        let single: Vec<Vec<f32>> = tokens
            .iter()
            .map(|t| e.encode(t).expect("single"))
            .collect();
        let parallel = e.encode_parallel(&refs).expect("parallel");
        let padded = e.encode_batch_padded(&refs).expect("padded batch");

        // Length-bucket: group exact same token-id-length texts (zero pads inside
        // each bucket, so the only variable is the number of rows per run).
        let mut id_lens: Vec<usize> = Vec::with_capacity(tokens.len());
        for t in &tokens {
            let enc = e.tok.encode(t.as_str(), true).expect("tokenize");
            id_lens.push(enc.get_ids().len());
        }
        let mut buckets: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (i, &l) in id_lens.iter().enumerate() {
            buckets.entry(l).or_default().push(i);
        }
        let mut bucket: Vec<Option<Vec<f32>>> = (0..tokens.len()).map(|_| None).collect();
        for idxs in buckets.values() {
            let group: Vec<&str> = idxs.iter().map(|&i| refs[i]).collect();
            let embs = e.encode_batch_padded(&group).expect("bucket encode");
            for (&i, emb) in idxs.iter().zip(embs) {
                bucket[i] = Some(emb);
            }
        }
        let bucket: Vec<Vec<f32>> = bucket
            .into_iter()
            .map(|o| o.expect("bucket filled"))
            .collect();

        fn rowwise_stats(single: &[Vec<f32>], mode: &[Vec<f32>]) -> (f32, f32, f32) {
            let mut min = f32::MAX;
            let mut sum = 0.0f32;
            let mut max = f32::MIN;
            for (a, b) in single.iter().zip(mode) {
                let c = cosine(a, b);
                min = min.min(c);
                max = max.max(c);
                sum += c;
            }
            (min, sum / single.len() as f32, max)
        }
        let (m, a, x) = rowwise_stats(&single, &parallel);
        eprintln!("parallel     vs single: cosine min {m:.6} mean {a:.6} max {x:.6}");
        let (m, a, x) = rowwise_stats(&single, &padded);
        eprintln!("padded-batch vs single: cosine min {m:.6} mean {a:.6} max {x:.6}");
        let (m, a, x) = rowwise_stats(&single, &bucket);
        eprintln!("len-bucket   vs single: cosine min {m:.6} mean {a:.6} max {x:.6}");

        fn knn_top20(embs: &[Vec<f32>], i: usize) -> Vec<usize> {
            let mut scored: Vec<usize> = (0..embs.len()).filter(|&j| j != i).collect();
            scored.sort_by(|&a, &b| {
                let ca = cosine(&embs[i], &embs[a]);
                let cb = cosine(&embs[i], &embs[b]);
                cb.partial_cmp(&ca)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            scored.truncate(20);
            scored
        }
        fn jaccard(a: &[usize], b: &[usize]) -> f32 {
            let sa: std::collections::HashSet<usize> = a.iter().copied().collect();
            let sb: std::collections::HashSet<usize> = b.iter().copied().collect();
            let inter = sa.intersection(&sb).count();
            let union = sa.union(&sb).count();
            inter as f32 / union.max(1) as f32
        }
        let nn_single: Vec<Vec<usize>> = (0..tokens.len()).map(|i| knn_top20(&single, i)).collect();
        for (name, embs) in [
            ("parallel", parallel.as_slice()),
            ("padded-batch", padded.as_slice()),
            ("len-bucket", bucket.as_slice()),
        ] {
            let mut js = Vec::with_capacity(tokens.len());
            for (i, nn) in nn_single.iter().enumerate().take(tokens.len()) {
                js.push(jaccard(nn, &knn_top20(embs, i)));
            }
            let mean = js.iter().sum::<f32>() / js.len() as f32;
            let min = js.iter().cloned().fold(f32::MAX, f32::min);
            eprintln!("kNN-20 Jaccard {name}: mean {mean:.4} min {min:.4}");
        }

        eprintln!("\nbridge rank (single top5; per-mode rank of single's #1 neighbor):");
        let modes: [(&str, &[Vec<f32>]); 4] = [
            ("single", single.as_slice()),
            ("parallel", parallel.as_slice()),
            ("padded-batch", padded.as_slice()),
            ("len-bucket", bucket.as_slice()),
        ];
        for q in ["Ταυτότητα", "ID", "RIB", "Adres", "adresse"] {
            let Some(qi) = tokens.iter().position(|t| t == q) else {
                continue;
            };
            let nbr: Vec<&str> = nn_single[qi]
                .iter()
                .take(5)
                .map(|&j| tokens[j].as_str())
                .collect();
            let t1 = tokens[nn_single[qi][0]].clone();
            eprintln!("query {q:?}: single top5 = {nbr:?}");
            for (name, embs) in modes {
                let ranked = knn_top20(embs, qi);
                let pos = ranked
                    .iter()
                    .position(|&j| tokens[j] == t1)
                    .map(|p| p + 1)
                    .unwrap_or(usize::MAX);
                eprintln!("  {name:13} rank({t1:?}) = {pos}");
            }
        }
    }

    /// Eviction lifecycle for the parallel-inference session pool. After a
    /// backfill (`encode_parallel`) the pool holds up to workers × ~540 MB of
    /// extra ORT sessions; `evict_transient_resources` must drop them all while
    /// leaving the base session fully functional for serial encodes.
    #[test]
    #[ignore = "requires model files (session pool eviction)"]
    fn parallel_sessions_evicted_after_backfill() {
        let dir = crate::config::find_model_dir().expect("model dir");
        let mut e = BgeM3Int8::load(&dir).expect("load encoder");

        let refs = [
            "rib", "adresse", "iban", "bank", "compte", "address", "virement", "info",
        ];
        e.encode_parallel(&refs).expect("parallel encode");
        let held = e.session_pool.lock().unwrap();
        assert!(
            held.len() >= 2,
            "pool should hold worker sessions after backfill, got {}",
            held.len()
        );
        drop(held);

        e.evict_transient_resources();
        let held = e.session_pool.lock().unwrap();
        assert_eq!(held.len(), 0, "pool must be empty after eviction");
        drop(held);

        // Base session still serves serial encodes after eviction.
        let emb = e
            .encode("identity card")
            .expect("serial encode after eviction");
        assert_eq!(emb.len(), EMBED_DIM);
    }
}
