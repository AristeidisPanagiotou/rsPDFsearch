//! Central background engine of the PDF Search monolith.
//!
//! A single worker thread owns the BGE-M3 int8 model and the corpus database,
//! so loading happens exactly once per process and both search and indexing go
//! through the same in-process model (no model-service process, no pipe). The
//! UI thread only exchanges small commands/messages over mpsc channels.
//!
//! Note: the model is not `Sync` and is used from this one thread only, so no
//! locking is required; long-running index jobs serialize search requests
//! behind them (one worker, FIFO queue).

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread;

use crate::config;
use crate::encoder::BgeM3Int8;
use crate::ocr::{OcrConfig, OcrEngine, OcrMode, TesseractOcr};
use crate::rerank::Reranker;
use crate::warn;
use crate::{indexer, search};

/// Commands sent from the UI to the engine worker.
pub enum Cmd {
    /// Index every PDF under `root` (with an optional `--limit`-style cap).
    Index {
        root: PathBuf,
        limit: Option<usize>,
        /// OCR session configuration for this run (sparse-page fallback).
        ocr: OcrConfig,
    },
    /// Run a semantic search for `query`.
    Search { query: String },
    /// Stop the worker so it drops the model and reranker. Sent when a popup
    /// session ends; the watcher thread stays resident in the same process.
    Shutdown,
}

/// Messages delivered from the engine worker back to the UI.
pub enum Msg {
    /// Progress line from the indexing walk (also appended to the session log).
    Progress(String),
    /// Indexing finished (or failed). `IndexStats` on success.
    IndexDone(Result<indexer::IndexStats, String>),
    /// Search finished (or failed); the `bool` reports whether the results
    /// were reranked by the cross-encoder (`false` = fused-only fallback while
    /// the reranker is still loading or failed to load).
    SearchDone(Result<(Vec<search::SearchResult>, bool), String>),
    /// The embedding model finished loading (eagerly, at worker start). `Ok`
    /// means Search may proceed once the reranker is also ready.
    ModelReady(Result<(), String>),
    /// The reranker finished loading (or failed to load). Searches are allowed
    /// either way, but an `Err` demotes ranking to fused-only with an explicit
    /// note in the UI.
    DbReady(Result<(), String>),
    RerankerReady(Result<(), String>),
}

/// Cheap clone-able handle to the engine worker.
#[derive(Clone)]
pub struct Engine {
    tx: Sender<Cmd>,
}

/// Owns one monolith session: the worker thread plus the model and reranker it
/// holds. Dropping the session stops the worker (**and its reranker loader**)
/// and joins both threads, so the ~870 MB of model weights are released before
/// the watcher accepts the next hotkey.
pub struct EngineSession {
    pub engine: Engine,
    pub msgs: Receiver<Msg>,
    worker: Option<thread::JoinHandle<()>>,
}

impl EngineSession {
    /// Spawn a worker with the real reranker loader.
    pub fn spawn() -> Self {
        Self::spawn_with_loader(Box::new(load_reranker))
    }

    fn spawn_with_loader(loader: RerankerLoader) -> Self {
        let (cmd_tx, cmd_rx) = channel();
        let (msg_tx, msg_rx) = channel();
        let worker = thread::spawn(move || worker(cmd_rx, msg_tx, loader));
        Self {
            engine: Engine { tx: cmd_tx },
            msgs: msg_rx,
            worker: Some(worker),
        }
    }
}

impl Drop for EngineSession {
    fn drop(&mut self) {
        let _ = self.engine.send(Cmd::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Boxed factory for the 267 MB reranker; injectable so tests can stall or
/// fail the load deterministically.
type RerankerLoader = Box<dyn FnOnce() -> anyhow::Result<Reranker> + Send>;

impl Engine {
    /// Spawn the worker thread; returns the handle plus the UI-side message
    /// receiver to poll each frame.
    pub fn spawn() -> (Engine, Receiver<Msg>) {
        Self::spawn_with_loader(Box::new(load_reranker))
    }

    fn spawn_with_loader(reranker_loader: RerankerLoader) -> (Engine, Receiver<Msg>) {
        let (cmd_tx, cmd_rx) = channel();
        let (msg_tx, msg_rx) = channel();
        thread::spawn(move || worker(cmd_rx, msg_tx, reranker_loader));
        (Engine { tx: cmd_tx }, msg_rx)
    }

    /// Queue a command. Returns `Err(())` only if the worker has stopped
    /// (the UI is closing).
    #[allow(clippy::result_unit_err)]
    pub fn send(&self, cmd: Cmd) -> Result<(), ()> {
        self.tx.send(cmd).map_err(|_| ())
    }
}

fn load_reranker() -> anyhow::Result<Reranker> {
    let dir = config::find_reranker_dir().ok_or_else(|| {
        anyhow::anyhow!("reranker model directory not found (set PDFSEARCH_RERANK_MODEL_DIR)")
    })?;
    Reranker::load(&dir)
}

/// Background loader for the 267 MB reranker. The load runs on its own thread
/// so it never blocks the engine worker's request path; searches fall back to
/// fused-only ranking until `try_get()` returns a loaded model (spec §6).
struct RerankerHandle {
    rx: Receiver<anyhow::Result<Reranker>>,
    loader: Option<thread::JoinHandle<()>>,
}

impl RerankerHandle {
    fn spawn_with_loader(loader: RerankerLoader) -> Self {
        let (tx, rx) = channel();
        let loader = thread::spawn(move || {
            let _ = tx.send(loader());
        });
        Self {
            rx,
            loader: Some(loader),
        }
    }

    /// `Some(Ok(model))` when loaded; `Some(Err(_))` when loading failed;
    /// `None` while loading is still in flight (or the loader stopped).
    fn try_get(&mut self) -> Option<anyhow::Result<Reranker>> {
        self.rx.try_recv().ok()
    }
}

impl Drop for RerankerHandle {
    fn drop(&mut self) {
        // If a load is still in flight when the session ends, wait for it to
        // finish and drop its result; otherwise its weights stay mapped until
        // process exit, defeating the unload-on-file-open guarantee.
        if let Some(loader) = self.loader.take() {
            let _ = loader.join();
        }
    }
}

fn load_model() -> anyhow::Result<BgeM3Int8> {
    let dir = config::find_model_dir()
        .ok_or_else(|| anyhow::anyhow!("model directory not found (set PDFSEARCH_MODEL_DIR)"))?;
    BgeM3Int8::load(&dir)
}

/// `Ok(Some(model))` if the model is loaded (loading here on first need),
/// `Ok(None)` if it is already loaded, `Err` if loading failed.
fn ensure_model(model: &mut Option<BgeM3Int8>) -> anyhow::Result<&mut BgeM3Int8> {
    if model.is_none() {
        *model = Some(load_model()?);
    }
    Ok(model.as_mut().expect("model was just set"))
}

/// `Ok(())` when the corpus database exists, opens, and holds at least one
/// indexed file. Gates the Search button on every pipeline stage being ready
/// (model + reranker + corpus). Never creates the database file.
fn db_ready_report() -> Result<(), String> {
    let db = config::find_db_path();
    if !db.is_file() {
        return Err("no database yet (index a folder first)".to_string());
    }
    let conn = match crate::db::connect(&db) {
        Ok(c) => c,
        Err(e) => return Err(format!("database open failed: {e:#}")),
    };
    let files: i64 = match conn.query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0)) {
        Ok(n) => n,
        Err(e) => return Err(format!("database unreadable: {e:#}")),
    };
    if files == 0 {
        return Err("database empty — index a folder first".to_string());
    }
    Ok(())
}

fn worker(cmd_rx: Receiver<Cmd>, msg_tx: Sender<Msg>, reranker_loader: RerankerLoader) {
    let mut model: Option<BgeM3Int8> = None;
    let mut reranker_handle = RerankerHandle::spawn_with_loader(reranker_loader);
    // Resolved reranker outcome; `None` while still loading. Kept here so the
    // loader channel is consumed exactly once and every search reuses it.
    let mut reranker: Option<anyhow::Result<Reranker>> = None;
    const POLL_TICK: std::time::Duration = std::time::Duration::from_millis(100);

    // Eager model load at worker start so the UI can gate Search on *all*
    // pipeline parts being hot (the embedding model is needed by every search).
    let model_ready = match ensure_model(&mut model) {
        Ok(_) => Ok(()),
        Err(e) => Err(format!("{e:#}")),
    };
    let db_ready = db_ready_report();
    if msg_tx.send(Msg::DbReady(db_ready)).is_err() {
        return;
    }

    if msg_tx.send(Msg::ModelReady(model_ready)).is_err() {
        return; // UI gone before startup finished
    }

    loop {
        // Report reranker completion as soon as it resolves, even while no
        // command is queued (Search button gating depends on it).
        if reranker.is_none()
            && let Some(result) = reranker_handle.try_get()
        {
            let report = match &result {
                Ok(_) => Ok(()),
                Err(e) => Err(format!("{e:#}")),
            };
            reranker = Some(result);
            if msg_tx.send(Msg::RerankerReady(report)).is_err() {
                return;
            }
        }

        match cmd_rx.recv_timeout(POLL_TICK) {
            Ok(Cmd::Index { root, limit, ocr }) => {
                let outcome = (|| -> anyhow::Result<indexer::IndexStats> {
                    let embedder = ensure_model(&mut model)?;
                    let db = config::find_db_path();
                    let progress_tx = msg_tx.clone();
                    // The OCR session is scoped to this command and dropped
                    // before IndexDone is sent (it never outlives indexing).
                    let mut ocr_session = match ocr.mode {
                        OcrMode::Off => None,
                        _ => match TesseractOcr::try_new(ocr) {
                            Ok(s) => Some(s),
                            Err(e) => {
                                let note = format!("OCR disabled for this run: {e:#}");
                                warn::append_error_log(&note);
                                let _ = progress_tx.send(Msg::Progress(note));
                                None
                            }
                        },
                    };
                    let stats = indexer::index_tree(
                        &root,
                        &db,
                        limit,
                        Some(&move |i, u, f, s, _n, _o, line| {
                            let msg = format!(
                                "[{i} new / {u} cached / {f} failed / {s} scanned] \
                                 {line}"
                            );
                            warn::append_error_log(&msg);
                            let _ = progress_tx.send(Msg::Progress(msg));
                        }),
                        ocr_session.as_mut().map(|s| s as &mut dyn OcrEngine),
                        embedder,
                    )?;
                    Ok(stats)
                })();
                // Index-time token backfill opens extra parallel ORT sessions on
                // the embedder; evict them whether indexing succeeded or failed
                // so they do not remain allocated for the popup process lifetime.
                if let Some(m) = model.as_mut() {
                    m.evict_transient_resources();
                }
                if msg_tx
                    .send(Msg::IndexDone(outcome.map_err(|e| format!("{e:#}"))))
                    .is_err()
                {
                    let refreshed = db_ready_report();
                    let _ = msg_tx.send(Msg::DbReady(refreshed));
                    return; // UI gone; stop processing further jobs
                }
            }
            Ok(Cmd::Search { query }) => {
                let outcome = (|| -> anyhow::Result<(Vec<search::SearchResult>, bool)> {
                    let embedder = ensure_model(&mut model)?;
                    let db = config::find_db_path();
                    // Fused-only fallback whenever the reranker is still loading
                    // or failed; the UI gates on readiness, but the worker stays
                    // defensive against late/queued searches.
                    match reranker.as_mut() {
                        Some(Ok(rr)) => {
                            let (results, trace) = search::search_reranked_traced(
                                &query,
                                &db,
                                embedder,
                                rr,
                                search::K_CHUNKS,
                                search::RERANK_CANDIDATES,
                                search::TOP_FILES,
                            )?;
                            warn::append_error_log(&trace.fmt_block());
                            Ok((results, true))
                        }
                        _ => {
                            let (results, trace) = search::search_traced(
                                &query,
                                &db,
                                embedder,
                                search::K_CHUNKS,
                                search::TOP_FILES,
                            )?;
                            warn::append_error_log(&trace.fmt_block());
                            Ok((results, false))
                        }
                    }
                })();
                if msg_tx
                    .send(Msg::SearchDone(outcome.map_err(|e| format!("{e:#}"))))
                    .is_err()
                {
                    return;
                }
            }
            Ok(Cmd::Shutdown) => break, // drops `model` + `reranker_handle`
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::{connect, ensure_chunks_fts_backfilled, serialize_float32, setup_schema};
    use crate::encoder::Embedder;

    /// Deterministic spec §7.F: the first query while the reranker is still
    /// warming must return fused-only results (reranked=false), never block,
    /// and never panic. The loader is stalled via a channel so the outcome does
    /// not depend on how long the real 267 MB model takes to load.
    #[test]
    #[ignore = "requires models/bge-m3-int8"]
    fn cold_start_falls_back_to_fused_only_while_reranker_warms() {
        crate::ort::ensure_test_ort_dylib();
        let dir = std::env::temp_dir().join(format!("rspdf_engine_cold_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("file_index.db");
        // SAFETY: single-threaded setup; no other thread reads PDFSEARCH_DB yet.
        unsafe { std::env::set_var("PDFSEARCH_DB", &db) };

        // Seed one real hit using the actual embedder so dense retrieval returns
        // it (embed query vector, store it, search it).
        let model_dir = crate::config::find_model_dir().expect("bge model dir");
        let mut ed = BgeM3Int8::load(&model_dir).expect("bge");
        let v = ed
            .embed(&["photovoltaic solar energy systems".to_string()])
            .unwrap()
            .pop()
            .unwrap();
        let conn = connect(&db).unwrap();
        setup_schema(&conn).unwrap();
        conn.execute(
            "INSERT INTO files(path, mtime, size, content_hash) VALUES ('seed.pdf', 0, 10, 'h')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunks(file_path, page, chunk_idx, text) VALUES ('seed.pdf', 1, 0, 'Photovoltaic solar energy systems.')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (1, ?)",
            rusqlite::params![serialize_float32(&v)],
        )
        .unwrap();
        assert!(ensure_chunks_fts_backfilled(&conn).unwrap());
        drop(conn);

        let (tx, rx): (std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>) = channel();
        let loader = move || {
            let _ = rx.recv(); // stall until the test releases us
            Err(anyhow::anyhow!("stalled loader"))
        };
        let (engine, msgs) = Engine::spawn_with_loader(Box::new(loader));
        engine
            .send(Cmd::Search {
                query: "photovoltaic panels".into(),
            })
            .unwrap();

        loop {
            // Budget: a debug-profile first search includes a cold ORT +
            // BGE load inside the engine worker (~4.5-7 s measured), so a
            // fixed 5 s recv_timeout flaked on slower/cold machines. 30 s
            // keeps the "never blocks / no panic" guarantee honest without
            // penalizing slow debug builds.
            let received = msgs.recv_timeout(std::time::Duration::from_secs(30));
            match received {
                Ok(Msg::SearchDone(outcome)) => {
                    let (results, reranked) = outcome.expect("search must succeed");
                    assert!(
                        !reranked,
                        "while warming the search must fall back to fused-only"
                    );
                    assert!(!results.is_empty(), "seeded corpus must return a hit");
                    assert_eq!(results[0].path, "seed.pdf");
                    break;
                }
                Ok(_) => continue,
                Err(e) => panic!("timed out waiting for fallback result: {e}"),
            }
        }
        drop(tx); // release the stalled loader so the background thread can exit
        let _ = std::fs::remove_dir_all(&dir);
    }
}
