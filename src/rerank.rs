//! Multilingual cross-encoder reranking (jina-reranker-v2-base-multilingual,
//! int8 ONNX). Mirrors `BgeM3Int8` loading, but scores (query, document)
//! pairs: logits are mapped through sigmoid or softmax to a relevance score in
//! [0, 1] (spec_rerank.md §5.1–5.2).

use std::path::Path;

use anyhow::anyhow;
use ndarray::ArrayD;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

/// Max tokens per (query, document) pair (model window, spec §5.1). Tuned to
/// 512: the candidate text limit (see below) produces sequences well under
/// this, so 1024 would only pay for sparse padding/attention.
pub const PAIR_MAX_LENGTH: usize = 512;
/// Pairs per ONNX forward pass (spec §5.2 batching).
pub const RERANK_BATCH_SIZE: usize = 16;
/// Candidate document truncation limit in characters (spec §5.3). ~420 chars
/// ≈ 110 BPE tokens; long enough to capture the core paragraph of a candidate
/// chunk while keeping CPU inference in the popup latency budget.
pub const CANDIDATE_TEXT_LIMIT: usize = 420;

/// A scorer that turns (query, documents) pairs into relevance scores.
pub trait Scorer {
    /// Score `docs` against `query`; returns one score in [0, 1] per document
    /// (higher = more relevant).
    fn score_pairs(&mut self, query: &str, docs: &[String]) -> anyhow::Result<Vec<f32>>;
}

/// The Jina int8 cross-encoder.
pub struct Reranker {
    tok: Tokenizer,
    session: Session,
    has_token_type_ids: bool,
}

impl Reranker {
    /// Load the tokenizer and int8 ONNX model from `model_dir` (needs
    /// `tokenizer.json` and `onnx/model_int8.onnx`), then pre-warm the graph
    /// with one dummy pair so the first real inference pays no
    /// graph-initialisation cost (spec §6).
    ///
    /// # Errors
    ///
    /// Missing model files, ORT initialization, or a failed warm-up inference.
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let onnx_path = model_dir.join("onnx/model_int8.onnx");
        if !tok_path.is_file() || !onnx_path.is_file() {
            return Err(anyhow!(
                "reranker model files missing in {} (need tokenizer.json and onnx/model_int8.onnx)",
                model_dir.display()
            ));
        }

        let mut tok = Tokenizer::from_file(&tok_path).map_err(|e| {
            anyhow!(
                "loading reranker tokenizer from {}: {e}",
                tok_path.display()
            )
        })?;
        tok.with_truncation(Some(tokenizers::TruncationParams {
            max_length: PAIR_MAX_LENGTH,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("setting reranker truncation: {e}"))?;
        tok.with_padding(Some(tokenizers::utils::padding::PaddingParams {
            strategy: tokenizers::utils::padding::PaddingStrategy::BatchLongest,
            direction: tokenizers::utils::padding::PaddingDirection::Right,
            pad_id: 0,
            pad_token: "[PAD]".to_string(),
            pad_type_id: 0,
            pad_to_multiple_of: None,
        }));

        let env = crate::ort::acquire()?;
        let session = Session::builder(env)
            .map_err(|e| anyhow!("creating session builder: {e}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
            .map_err(|e| anyhow!("setting optimization level: {e}"))?
            .commit_from_file(&onnx_path)
            .map_err(|e| anyhow!("loading onnx model {}: {e}", onnx_path.display()))?;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let has_token_type_ids = input_names.iter().any(|n| n == "token_type_ids");

        let mut rr = Self {
            tok,
            session,
            has_token_type_ids,
        };

        // Pre-warm: one dummy pair forces graph initialization now, off the
        // first real query's critical path.
        let warm = rr.score_pairs("warmup", &["warmup document".to_string()])?;
        debug_assert_eq!(warm.len(), 1);
        Ok(rr)
    }
}

impl Scorer for Reranker {
    fn score_pairs(&mut self, query: &str, docs: &[String]) -> anyhow::Result<Vec<f32>> {
        let mut scores = Vec::with_capacity(docs.len());
        for chunk in docs.chunks(RERANK_BATCH_SIZE) {
            let encodings = chunk
                .iter()
                .map(|d| {
                    self.tok
                        .encode((query, d.as_str()), true)
                        .map_err(|e| anyhow!("tokenizing rerank pair: {e}"))
                })
                .collect::<Result<Vec<_>, _>>()?;

            let batch_len = encodings.len();
            let max_len = encodings
                .iter()
                .map(|e| e.get_ids().len())
                .max()
                .unwrap_or(0);
            let mut input_ids = Vec::with_capacity(batch_len * max_len);
            let mut attention_mask = Vec::with_capacity(batch_len * max_len);
            let mut token_types = Vec::with_capacity(batch_len * max_len);
            for enc in &encodings {
                let ids_len = enc.get_ids().len();
                input_ids.extend(enc.get_ids().iter().map(|&x| x as i64));
                attention_mask.extend(enc.get_attention_mask().iter().map(|&x| x as i64));
                token_types.extend(enc.get_type_ids().iter().map(|&x| x as i64));
                input_ids.resize(input_ids.len() + (max_len - ids_len), 0);
                attention_mask.resize(attention_mask.len() + (max_len - ids_len), 0);
                token_types.resize(token_types.len() + (max_len - ids_len), 0);
            }

            let shape = [batch_len, max_len];
            let ids_t = Tensor::from_array((shape, input_ids))
                .map_err(|e| anyhow!("building input_ids tensor: {e}"))?;
            let mask_t = Tensor::from_array((shape, attention_mask))
                .map_err(|e| anyhow!("building attention_mask tensor: {e}"))?;
            let mut inputs = ort::inputs! {
                "input_ids" => ids_t,
                "attention_mask" => mask_t,
            };
            if self.has_token_type_ids {
                let types_t = Tensor::from_array((shape, token_types))
                    .map_err(|e| anyhow!("building token_type_ids tensor: {e}"))?;
                inputs.push(("token_type_ids".into(), types_t.into()));
            }

            let outputs = self
                .session
                .run(inputs)
                .map_err(|e| anyhow!("reranker inference failed: {e}"))?;
            let logits = outputs
                .iter()
                .find(|(name, _)| *name == "logits")
                .map(|(_, v)| v)
                .ok_or_else(|| anyhow!("reranker model returned no logits output"))?;
            let arr = logits
                .try_extract_array::<f32>()
                .map_err(|e| anyhow!("extracting logits: {e}"))?
                .to_owned();
            let batch_scores = logits_to_scores(&arr)?;
            debug_assert_eq!(batch_scores.len(), batch_len);
            scores.extend(batch_scores);
        }
        Ok(scores)
    }
}

/// Map a logits matrix to relevance scores: `(batch, 1)` → sigmoid,
/// `(batch, 2)` → softmax column 1 (spec §5.2). Applying softmax to a
/// single-logit model would always return 1.0, so the shape decides.
fn logits_to_scores(logits: &ArrayD<f32>) -> anyhow::Result<Vec<f32>> {
    if logits.ndim() != 2 {
        return Err(anyhow!("unexpected logits shape {:?}", logits.shape()));
    }
    let batch = logits.shape()[0];
    let cols = logits.shape()[1];
    let mut scores = Vec::with_capacity(batch);
    if cols == 1 {
        for row in logits.outer_iter() {
            let x = row[0];
            let s = if x >= 0.0 {
                1.0 / (1.0 + (-x).exp())
            } else {
                let e = x.exp();
                e / (1.0 + e)
            };
            scores.push(s);
        }
    } else if cols == 2 {
        for row in logits.outer_iter() {
            let m = row[0].max(row[1]);
            let e0 = (row[0] - m).exp();
            let e1 = (row[1] - m).exp();
            scores.push(e1 / (e0 + e1));
        }
    } else {
        return Err(anyhow!("unexpected logits width {cols}"));
    }
    Ok(scores)
}

/// Truncate `text` to roughly `limit` characters, cutting at the last sentence
/// boundary (`.`, `!`, `?`, newline) at or before the limit when one exists
/// (spec §5.3). Never splits mid-token.
pub fn truncate_for_rerank(text: &str, limit: usize) -> String {
    let mut out = String::new();
    let mut last_break = 0usize;
    let mut consumed = 0usize;
    for (i, ch) in text.char_indices() {
        if i >= limit {
            break;
        }
        out.push(ch);
        consumed = i + ch.len_utf8();
        if matches!(ch, '.' | '!' | '?' | '\n') {
            last_break = consumed;
        }
    }
    if text.len() > consumed && last_break > 0 {
        out.truncate(last_break);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logits_single_column_uses_sigmoid() {
        let arr = ArrayD::from_shape_vec(vec![3, 1], vec![0.0f32, 3.0, -3.0]).unwrap();
        let scores = logits_to_scores(&arr).unwrap();
        assert!((scores[0] - 0.5).abs() < 1e-6);
        assert!(
            scores[1] > 0.9,
            "positive logit -> high score: {}",
            scores[1]
        );
        assert!(
            scores[2] < 0.1,
            "negative logit -> low score: {}",
            scores[2]
        );
        assert!(scores.iter().all(|s| (0.0..=1.0).contains(s)));
    }

    #[test]
    fn logits_two_columns_uses_softmax_col1() {
        let arr = ArrayD::from_shape_vec(vec![2, 2], vec![2.0f32, 1.0, -1.0, 1.0]).unwrap();
        let scores = logits_to_scores(&arr).unwrap();
        // Row 0: softmax([2, 1]) -> col 1 ~ 0.2689; row 1: softmax([-1, 1]) -> col 1 ~ 0.8808.
        assert!((scores[0] - 0.2689).abs() < 1e-3);
        assert!((scores[1] - 0.8808).abs() < 1e-3);
        assert!(scores[1] > scores[0]);
    }

    #[test]
    fn logits_rejects_other_widths() {
        let arr = ArrayD::from_shape_vec(vec![1, 3], vec![0.0f32; 3]).unwrap();
        assert!(logits_to_scores(&arr).is_err());
    }

    #[test]
    fn truncate_cuts_at_sentence_boundary_near_limit() {
        let long = "First sentence is short. Second sentence continues with a lot of filler words that make it very long indeed.";
        assert_eq!(truncate_for_rerank(long, 25), "First sentence is short.");
        // No sentence boundary inside the window: keep up to the limit.
        let no_break = "a".repeat(200);
        assert_eq!(truncate_for_rerank(&no_break, 100).chars().count(), 100);
        // Short text is unchanged.
        let short = "Ως σύντομο κείμενο.";
        assert_eq!(truncate_for_rerank(short, 1000), short);
    }

    /// Acceptance C: the real model ranks known pairs and crosses Greek/English.
    /// Run with `cargo test -- --ignored` (needs model files).
    #[test]
    #[ignore = "requires models/jina-reranker-v2-int8 (267 MB ONNX model)"]
    fn model_ranks_known_pairs_and_cross_lingual() {
        // Test binaries live in target/<profile>/deps/, so mirror the encoder
        // test's fallback: point ORT_DYLIB_PATH at the DLL the build script
        // copied next to the profile dir.
        let lib = crate::config::find_ort_dylib().or_else(|| {
            let profile = std::env::var("PROFILE").unwrap_or_else(|_| "debug".into());
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(profile)
                .join("onnxruntime.dll");
            p.is_file().then_some(p)
        });
        let lib = lib.expect("onnxruntime.dll not found (set ORT_DYLIB_PATH or run cargo build)");
        // SAFETY: single-threaded test; no other code reads ORT_DYLIB_PATH yet.
        unsafe { std::env::set_var("ORT_DYLIB_PATH", &lib) };

        let dir = crate::config::find_reranker_dir().expect("reranker model dir");
        let mut rr = Reranker::load(&dir).expect("load reranker");

        let q = "How do solar photovoltaic panels convert sunlight into electricity?";
        let good_en = "Photovoltaic cells use the photovoltaic effect to convert sunlight directly into electrical energy via semiconductor junctions.".to_string();
        let bad_en =
            "The company's quarterly revenue growth exceeded analyst expectations last quarter."
                .to_string();
        let good_el = "Τα φωτοβολταϊκά στοιχεία μετατρέπουν το ηλιακό φως απευθείας σε ηλεκτρική ενέργεια μέσω των ημιαγωγών.".to_string();

        let scores = rr
            .score_pairs(q, &[good_en.clone(), bad_en.clone(), good_el])
            .expect("score");
        assert!(scores.iter().all(|s| (0.0..=1.0).contains(s)), "{scores:?}");
        assert!(
            scores[0] > scores[1],
            "EN relevant pair must beat EN distractor: {scores:?}"
        );
        assert!(
            scores[2] > scores[1],
            "EL matching pair must beat EN distractor: {scores:?}"
        );
    }
}
