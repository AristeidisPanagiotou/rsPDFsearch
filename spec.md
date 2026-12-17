# pdfsearch-demo — Rust Port Specification

**Document type:** Implementation spec for an automated porting agent.
**Source:** working Python prototype at `C:\Users\Aris_\Downloads\pdfsearch-demo`.
**Target:** native Windows binary, single `.exe`, no Python runtime.
**Secondary goal:** preserve DB compatibility (existing `file_index.db` must remain queryable by the Rust binary without reindexing) and preserve retrieval parity (top-5 for a given query must match the Python reference).

---

## 0. One-paragraph context

A local semantic PDF search tool for Windows. It walks the user's profile, extracts text from PDFs, chunks it, embeds chunks with an int8 ONNX export of BAAI bge-m3, and stores them in a single SQLite database using the `sqlite-vec` extension. A hotkey popup accepts a natural-language query, embeds it, retrieves the 50 nearest chunks, aggregates them to file level, and shows the top 5 PDFs (path, page, snippet). Double-click opens the file in Explorer. Everything runs offline. No LLM is involved in this project.

---

## 1. Repository layout (target)

```
pdfsearch-rs/
├─ Cargo.toml
├─ models/
│   └─ bge-m3-int8/
│       ├─ config.json
│       ├─ tokenizer.json
│       ├─ tokenizer_config.json
│       ├─ special_tokens_map.json
│       └─ onnx/model_int8.onnx       # ~542 MB, from HF repo Teradata/bge-m3
├─ src/
│   ├─ main.rs          # CLI dispatch: `index <root> [--limit N]` | `search <query>` | `popup`
│   ├─ db.rs
│   ├─ encoder.rs
│   ├─ indexer.rs
│   ├─ search.rs
│   ├─ walker.rs
│   └─ popup.rs
└─ file_index.db        # created on first run
```

---

## 2. Data schema — MUST be preserved byte-compatible with Python

The Python DB uses this exact schema. The Rust port must open an existing `file_index.db` created by Python **without migration**.

```sql
CREATE TABLE IF NOT EXISTS files(
  path TEXT PRIMARY KEY,
  mtime REAL,
  size INTEGER,
  content_hash TEXT
);

CREATE TABLE IF NOT EXISTS chunks(
  rowid INTEGER PRIMARY KEY,
  file_path TEXT NOT NULL,
  page INTEGER,
  chunk_idx INTEGER,
  text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_file ON chunks(file_path);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_embeddings USING vec0(
  chunk_rowid INTEGER PRIMARY KEY,
  embedding FLOAT[1024]
);
```

**Connection pragmas (apply on every open):**
```sql
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA temp_store=MEMORY;
```

**Extension loading:** SQLite blocks `.load_extension` by default in Python. In Rust the equivalent gate must be opened before loading `sqlite_vec`, and re-locked after. Concretely: `Connection::load_extension_enable()` → load vec0 → `load_extension_disable()`. If using `rusqlite`, ensure the `load_extension` feature is enabled at build time.

**Vector serialization:** little-endian `f32[1024]` blob, 4096 bytes. sqlite-vec's `serialize_float32` in Python is just `np.asarray(v, dtype="<f4").tobytes()` — reproduce exactly.

**vec0 `DELETE` constraint:** vectors may only be deleted by primary key (`chunk_rowid`). The reindex path therefore:
1. `SELECT rowid FROM chunks WHERE file_path = ?`
2. `DELETE FROM chunk_embeddings WHERE chunk_rowid = ?` for each returned rowid
3. `DELETE FROM chunks WHERE file_path = ?`
4. reinsert

Do **not** attempt `DELETE FROM chunk_embeddings WHERE chunk_rowid IN (SELECT ...)` in a single statement if the vec0 planner rejects it; verify or fall back to per-row deletes.

---

## 3. Constants — hardcode these, they are tuned

```rust
const DB_FILE: &str               = "file_index.db";
const MODEL_DIR: &str             = "models/bge-m3-int8";
const EMBED_DIM: usize            = 1024;
const CHUNK_CHARS: usize          = 1000;
const CHUNK_OVERLAP: usize        = 100;
const MIN_CHUNK_CHARS: usize      = 80;
const HEADER_FOOTER_PCT: f32      = 0.07;
const MAX_SIZE_MB: u64            = 200;
const MAX_PATH_LEN: usize         = 240;
const RETRIEVE_K_CHUNKS: usize    = 50;
const TOP_FILES: usize            = 5;
const EMBED_BATCH_SIZE: usize     = 32;
const ENCODER_MAX_LEN: usize      = 1024;
```

Excluded directory names (case-insensitive, matched on the basename at every level):
```
appdata, $recycle.bin, node_modules, .git, .hg, .svn,
__pycache__, .venv, venv, env, .env,
.cache, .conda, anaconda3, miniconda3, site-packages,
.vscode, .idea, .gradle, .nuget, .cargo, .rustup,
onedrive, dropbox, google drive,
.ollama, models,
tmp, temp, windows
```

---

## 4. Encoder (`encoder.rs`)

**Model:** `models/bge-m3-int8/onnx/model_int8.onnx` via ONNX Runtime. Providers: `CPUExecutionProvider` only.

**Tokenizer:** HuggingFace `tokenizers` crate, loading from `models/bge-m3-int8/tokenizer.json`. **Set `padding_side = right` explicitly** — CLS pooling below assumes position 0 is the CLS token. Left padding silently produces garbage embeddings (~0.3–0.6 cosine vs reference). This is the single most common porting failure.

**Pooling:** bge-m3 uses **CLS pooling**, not mean pooling. The output tensor is either 3D `(batch, seq, hidden)` or already-pooled 2D `(batch, hidden)` depending on ONNX export — handle both:

```
if output.rank == 3:  emb = output[:, 0, :]      // CLS token
if output.rank == 2:  emb = output              // export already pooled
else:                 error
```

**Post-processing:** cast to f32, then L2-normalize per row: `emb[i] /= ||emb[i]||_2 + 1e-12`.

**No query prefix.** bge-m3 needs no `query:` or `passage:` prefix. The Python version originally had one and it was removed after testing. Do not reintroduce.

**Batch size:** 32 for indexing; 1 for query embedding.

**Public API (semantics to preserve):**
```
fn encode_batch(&self, texts: &[&str], normalize: bool) -> Vec<[f32; 1024]>
fn encode_one(&self, text: &str, normalize: bool) -> [f32; 1024]
```

**Parity requirement:** for the reference sentence `"Τα σεμινάρια του ΕΥΔΟΚΙΜΟΥ περιλαμβάνουν θέματα πληροφορικής."`, the cosine similarity between the Rust encoder output and the Python int8 encoder output must be **≥ 0.995**. (Python int8 vs fp32 reference is 0.9797; Rust int8 vs Python int8 should be much tighter because both run the same ONNX file.)

---

## 5. Walker (`walker.rs`)

Inputs: root path (Windows, e.g. `C:\Users\Aris_`), optional `--limit N`, optional `.indexignore` at root.

Algorithm:
1. Read `.indexignore` if present (one pattern per line, `#` comments, case-insensitive substring match against the lowercased path with `\` normalized to `/`).
2. Recursively walk `root`. Do **not** follow symlinks / junctions. Silently skip directories the OS refuses to open (permission denied).
3. At each directory, prune child directories whose basename (lowercased) is in `EXCLUDE_DIRS` or matches an ignore pattern.
4. Yield files whose extension (lowercased) equals `.pdf` and:
   - absolute path length ≤ `MAX_PATH_LEN`, else **skip and print a warning line** to stderr (Python version silently skipped — improve this);
   - `stat().len() ≤ MAX_SIZE_MB * 1024 * 1024`;
   - path does not match any ignore pattern.

Output: an ordered list of `PathBuf`. Order is not important; the caller will iterate.

**Note:** traversal is not the bottleneck, but Rust should still use `jwalk` or `rayon`-parallelised walk if it costs less code than `walkdir` sequential — either is fine.

---

## 6. Indexer (`indexer.rs`)

One function: `fn index_pdf(path, conn) -> Result<IndexOutcome, Error>` where `IndexOutcome` is `Indexed | Unchanged | Empty`.

**Step 1 — fast path**
```
rel = canonicalize(path)
st  = metadata(path)
row = SELECT content_hash, mtime, size FROM files WHERE path = ?
if row.mtime == st.mtime AND row.size == st.size:  return Unchanged
```

**Step 2 — content hash**
```
file_hash = sha256 of file bytes, streamed in 1 MiB blocks
if row.content_hash == file_hash:  return Unchanged
```

**Step 3 — delete old chunks (see §2 for vec0 constraint)**
```
old_rowids = SELECT rowid FROM chunks WHERE file_path = rel
for rid in old_rowids:
    DELETE FROM chunk_embeddings WHERE chunk_rowid = rid
DELETE FROM chunks WHERE file_path = rel
```

**Step 4 — extract**
For each page, call the PDF extractor's block-level API (equivalent to PyMuPDF `page.get_text("blocks")`). Blocks are `(x0, y0, x1, y1, text, block_type)` where `block_type == 0` means text. Drop blocks whose `y1 < page_height * 0.07` (header) or `y0 > page_height * 0.93` (footer). Concatenate surviving blocks with `"\n\n"` between them. Skip pages where no blocks survive. Record page number as 1-based.

**Step 5 — chunk + dedupe**
```
seen = HashSet<String>
flat = Vec<(page_no, chunk_idx, text)>
for (page_no, page_text) in pages:
    for (ci, c) in sliding_chunks(page_text, 1000, 100):
        if c.trim().len() < 80:  continue
        ch = sha1(normalize_whitespace_lowercase(c))
        if ch in seen:  continue
        seen.insert(ch)
        flat.push((page_no, ci, c))
```

`normalize_whitespace_lowercase` = split on any Unicode whitespace, lowercase, join with single ASCII space. Must match Python's `" ".join(text.lower().split())`.

**Step 6 — embed**
```
embs = encoder.encode_batch(all texts in flat, normalize=true, batch=32)
```

**Step 7 — write**
```
for ((page_no, ci, text), emb) in zip(flat, embs):
    INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES (rel, page_no, ci, text)
    rid = last_insert_rowid()
    INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (rid, serialize(emb))

INSERT OR REPLACE INTO files(path, mtime, size, content_hash) VALUES (rel, st.mtime, st.size, file_hash)
COMMIT
```

Commit **per file** — an interrupted run must leave already-indexed files valid. Do not defer commit to the end.

**Critical bug to avoid:** the Python prototype initially reused the variable `h` for both file hash and chunk hash, silently corrupting the `content_hash` column. Use distinct names in Rust.

---

## 7. Search (`search.rs`)

```
q_emb = encoder.encode_one(query, normalize=true)            // no query prefix

rows = SELECT c.file_path, c.page, c.text, ce.distance
       FROM chunk_embeddings ce
       JOIN chunks c ON c.rowid = ce.chunk_rowid
       WHERE ce.embedding MATCH ? AND k = ?
       ORDER BY ce.distance
       LIMIT ?

-- bind: q_emb as blob, RETRIEVE_K_CHUNKS, RETRIEVE_K_CHUNKS
```

The `k = ?` hidden column is the sqlite-vec kNN hint; the `LIMIT ?` is redundant when `k` works, but acts as a safety net on older sqlite-vec builds. Keep both.

**Aggregation to file level:**
```
best: HashMap<PathBuf, (distance, page, text)>
for row in rows:
    if row.file_path not in best OR row.distance < best[row.file_path].distance:
        best[row.file_path] = (row.distance, row.page, row.text)

ranked = best.items sorted by distance ascending, take TOP_FILES
```

Return `Vec<SearchHit>` where `SearchHit { path, page, snippet, distance }`. Snippet is the full chunk text (≤1000 chars); popup truncates for display.

**Latency target (warm):** < 300 ms total for query on a DB with up to ~100k chunks.

---

## 8. CLI (`main.rs`)

Three subcommands, not required to match Python exactly but useful for parity testing:

- `pdfsearch-rs index <root> [--limit N]` — walker + indexer, progress bar to stderr (indicatif crate), summary line at end (`indexed=N unchanged=M failed=K`).
- `pdfsearch-rs search <query> [--top K]` — embed query, retrieve, print one line per hit: `{distance:.3}  {path}  p.{page}`.
- `pdfsearch-rs popup` — see §9.

The `search` subcommand is essential: it lets a test script diff Rust vs Python output without touching the GUI.

---

## 9. Popup (`popup.rs`)

Global hotkey: `Ctrl+Alt+Space`. Behaviour:

1. Hotkey pressed → show window (top-most, focused, positioned centre-ish), clear search box.
2. Type query → press `Enter` → run `search.rs` search synchronously (warm latency < 300 ms so no async needed) → populate a result list.
3. Each list row shows: `filename.pdf   —  p.<page>`, with the snippet shown as a tooltip or second line (either is acceptable).
4. Double-click a row, or select + `Enter` → open Explorer at that file:
   ```
   explorer.exe /select,"C:\full\path\file.pdf"
   ```
   Then hide window.
5. `Esc` → hide window without action.
6. `Ctrl+Alt+Space` while window is visible → hide (toggle).

Implementation: `global-hotkey` crate for registration, `tao` + `winit` + `egui` (or `eframe` — simplest) for the window. Pre-warm the encoder on process start so first query is not penalised by model load; if warm startup exceeds ~500 ms, spawn the encoder load on a background thread and gate queries on a cond-ready signal.

> **Superseded (2026-11-04, v2):** the shipped watcher (`src/bin/hotkey.rs`) uses a raw Win32 low-level keyboard hook (`SetWindowsHookExW`, pure std FFI) instead of the `global-hotkey` crate, and the popup is `eframe`/`egui`; the `global-hotkey` dependency was removed 2026-11-12.
>
> **Current (2026-12-17, v3):** one `pdfsearch.exe` contains the watcher and the popup. `src/watcher.rs` owns the low-level hook on a dedicated thread; `src/popup.rs` starts an `EngineSession` on each hotkey and drops it when the popup closes, so models are resident only during an active session. The UI is CPU-rendered with `cpui`; no `egui`/`eframe` or GPU backend remains.

---

## 10. Crate suggestions (not mandates)

| Concern | Suggested crate | Notes |
|---|---|---|
| SQLite | `rusqlite` (features: `bundled`, `load_extension`) | Verify `bundled` SQLite version supports `vec0`; sqlite-vec requires SQLite ≥ 3.38 |
| sqlite-vec | `sqlite-vec` cargo crate **or** bundle the `vec0.dll`/`vec0.so` and `load_extension` | Either is fine; the crate is simpler |
| ONNX | `ort` (v2.x) | Pin to a version whose `onnxruntime` bundle matches the CPU build you ship |
| Tokenizer | `tokenizers` | Load from `tokenizer.json` (already downloaded by Python setup) |
| PDF | `pdf_oxide` (fast) or `pdfium-render` (robust) or `lopdf` (portable, slowest) | `pdf_oxide` claims large speedups vs PyMuPDF; benchmark on your corpus first. Whatever you pick **must expose per-block bounding boxes** — the header/footer strip in §6 depends on it |
| Hashing | `sha2` (sha256), `sha1` | streamed, 1 MiB blocks |
| Traversal | `jwalk` or `walkdir` | `jwalk` if you want parallel traversal |
| Parallelism | `rayon` | Optional — see §11 |
| Progress bar | `indicatif` | |
| Hotkey | `global-hotkey` | |
| GUI | `eframe` (egui wrapper) | Simplest path to a working popup |
| Shell open | `std::process::Command::new("explorer.exe").args(["/select,", path])` | Path must be quoted as a single arg `"/select,C:\path\file.pdf"` — the comma is part of the first arg |

---

## 11. Optional: pipeline parallelism (the real Rust speedup)

The Python version processes files strictly sequentially. Rust can overlap stages:

- Thread A (rayon pool): walk + extract + chunk + dedupe → sends `Vec<(rel, page_no, ci, text)>` to a bounded channel.
- Thread B: receives batches from channel, runs `encode_batch` (batch size 32 across files), sends `Vec<(rel, page_no, ci, text, emb)>` to writer.
- Thread C (single): receives from B, performs DB writes inside a transaction, commits per file.

Bounded channels (capacity ~4–8 batches) to cap memory. `ORT` runtime is internally parallel already; do **not** spawn multiple `Session` instances. Ship the sequential version first (simpler, correct); add parallelism behind a `--parallel` flag and only enable it by default if benchmarks show a ≥1.3× improvement.

---

## 12. Acceptance criteria — the agent is done when all of these pass

Run these after porting. Every one must succeed before declaring the port finished.

**A. Schema compatibility**
1. Copy the Python-created `file_index.db` to the Rust project directory.
2. Run `pdfsearch-rs search "some query that returned a known PDF in Python"`.
3. Verify the Rust binary returns the same top-1 file as the Python reference, and top-5 overlap ≥ 3/5.

**B. Encoder parity**
1. Load `models/bge-m3-int8/` in the Rust binary.
2. Encode the reference sentence `"Τα σεμινάρια του ΕΥΔΟΚΙΜΟΥ περιλαμβάνουν θέματα πληροφορικής."`.
3. Compute cosine against the Python int8 output (dump Python vector to a file; compare in either language).
4. **Pass:** cosine ≥ 0.995. **Fail:** nearly always wrong padding side or wrong pooling.

**C. Indexing correctness**
1. Delete `file_index.db`.
2. `pdfsearch-rs index <test_folder> --limit 20` on a folder with 20 PDFs.
3. Re-run the same command. **Pass:** second run reports `indexed=0 unchanged=20` and finishes in < 5 seconds.
4. Modify one PDF's content (touch mtime + alter bytes). Re-run. **Pass:** reports `indexed=1 unchanged=19`.
5. Query DB directly: `SELECT COUNT(*) FROM chunks` and `SELECT COUNT(*) FROM chunk_embeddings` must match. `SELECT COUNT(*) FROM chunk_embeddings WHERE chunk_rowid NOT IN (SELECT rowid FROM chunks)` must be 0.

**D. Search quality**
1. Index the same 20 PDFs with Python and with Rust into two separate DBs.
2. For 5 queries with known answers, verify the top-3 files overlap ≥ 2/3 between the two DBs.
3. Slight ranking differences are acceptable; wholesale disagreement indicates an embedding bug.

**E. Popup behaviour**
1. Launch `pdfsearch-rs popup`.
2. Press `Ctrl+Alt+Space` → window appears.
3. Type a query → Enter → 5 results shown with filename + page.
4. Double-click row → Explorer opens with the file highlighted.
5. Esc → window hidden.
6. First query latency (after model load) < 300 ms on a DB with ~50k chunks.

**F. Cold start** (the main reason to port at all)
1. Time `pdfsearch-rs popup` from process start to hotkey-responsive (window appears on first `Ctrl+Alt+Space`).
2. Target: **< 800 ms**. Python reference is typically 2–4 s.

---

## 13. Non-goals / explicitly out of scope

- **Do not add an LLM.** This project retrieves files; it does not answer questions. The Python repo has an unrelated `rag.py` for a different project; ignore it.
- **Do not add OCR.** Scanned image-only PDFs are marked Empty and skipped. Introducing Tesseract later is a separate project.
- **Do not add a file watcher.** Reindexing is an explicit user action (`pdfsearch-rs index <root>`), re-runs are cheap due to the mtime+size fast path.
- **Do not change chunk size, overlap, or the retrieval K values.** They are tuned; any change requires re-validating acceptance criteria.
- **Do not change the schema.** A schema change breaks the ability to open a Python-created DB and would require a migration path.

---

## 14. Failure modes to watch for (agent checklist)

Before declaring done, confirm you have not fallen into any of these:

- [ ] Left-padded tokenizer (should be `right`).
- [ ] Mean pooling instead of CLS pooling.
- [ ] `query:` prefix added to the query embedding (must not be).
- [ ] Single vec0 table with aux columns instead of the two-table split (breaks `DELETE` by `file_path`).
- [ ] Deleting from `chunk_embeddings` by `chunk_rowid IN (...)` in one statement when the vec0 planner rejects subqueries — use per-row deletes.
- [ ] Storing `distance` as ascending-is-better when it is actually smaller-is-better (cosine distance from sqlite-vec is `1 − similarity`, lower = closer).
- [ ] Forgetting `LIMIT ?` alongside `k = ?` in the kNN query.
- [ ] Reusing a single hash variable for both the file hash and the chunk hash (see §6).
- [ ] Committing once at the end instead of per file (breaks resume).
- [ ] Passing `/select,` and the path as two separate args to `explorer.exe` — it must be one arg: `"/select,C:\full\path.pdf"`.
- [ ] Pre-warming the encoder only on first query instead of at process start (first-query latency explodes to ~1 s).
- [ ] Bundled SQLite version older than 3.38 (sqlite-vec requires ≥ 3.38 for virtual-table features; ≥ 3.41 recommended).

---

## 15. Reference artifacts the agent should be given alongside this spec

- `db.py`, `encoder.py`, `indexer.py`, `search.py`, `build_index.py`, `popup.py` — the working Python implementation.
- `models/bge-m3-int8/` — the already-downloaded int8 ONNX model and tokenizer files.
- A sample `file_index.db` produced by Python (for parity testing against a real DB).
- A sample PDF folder (5–20 files) that includes at least one Greek-named PDF and one English-named PDF, for the C.1–C.5 acceptance tests.