//! Headless end-to-end probe of the engine worker's full search pipeline:
//! spawns the real worker (model + reranker + DB readiness gating), submits a
//! search once every gate is hot, prints the results, then echoes the
//! `[search]` trace lines from the persistent session log.
//!
//! Requirements: `PDFSEARCH_MODEL_DIR`, `PDFSEARCH_RERANK_MODEL_DIR`;
//! optional `PDFSEARCH_DB` and `PDFSEARCH_INDEX_ROOT` (index first when set).

use pdfsearch_rs::engine::{Cmd, Engine, Msg};
use pdfsearch_rs::warn;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn main() -> anyhow::Result<()> {
    warn::init_session_log();
    let model_dir = std::env::var("PDFSEARCH_MODEL_DIR").ok();
    let rr_dir = std::env::var("PDFSEARCH_RERANK_MODEL_DIR").ok();
    if model_dir.is_none() || rr_dir.is_none() {
        eprintln!(
            "usage: PDFSEARCH_MODEL_DIR=… PDFSEARCH_RERANK_MODEL_DIR=… \
             [PDFSEARCH_DB=…] [PDFSEARCH_INDEX_ROOT=…] \
             cargo run --example search_trace_probe -- \"query words\""
        );
        std::process::exit(2);
    }

    let query = std::env::args().nth(1).unwrap_or_else(|| "ID".to_string());
    let (engine, rx) = Engine::spawn();
    let deadline = Instant::now() + Duration::from_secs(600);
    let mut saw_done = false;

    if let Ok(root) = std::env::var("PDFSEARCH_INDEX_ROOT") {
        eprintln!("[probe] indexing {root}");
        if engine
            .send(Cmd::Index {
                root: PathBuf::from(root),
                limit: None,
                ocr: pdfsearch_rs::ocr::OcrConfig::default(),
            })
            .is_err()
        {
            anyhow::bail!("engine stopped");
        }
    }

    let mut model_gate = false;
    let mut rr_gate = false;
    let mut db_gate = false;
    let mut submitted = false;
    while Instant::now() < deadline && !saw_done {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(Msg::Progress(line)) => println!("[progress] {line}"),
            Ok(Msg::ModelReady(r)) => {
                model_gate = r.is_ok();
                eprintln!("[probe] model gate = {model_gate}");
                if let Err(e) = r {
                    eprintln!("model load failed: {e}");
                }
            }
            Ok(Msg::RerankerReady(r)) => {
                rr_gate = r.is_ok();
                eprintln!("[probe] reranker gate = {rr_gate}");
                if let Err(e) = r {
                    eprintln!("reranker load failed: {e}");
                }
            }
            Ok(Msg::DbReady(r)) => {
                db_gate = r.is_ok();
                eprintln!("[probe] db gate = {db_gate}");
                if let Err(e) = r {
                    eprintln!("db not ready: {e}");
                }
            }
            Ok(Msg::IndexDone(outcome)) => match outcome {
                Ok(stats) => println!(
                    "[index] {} new / {} unchanged / {} failed / {} scanned",
                    stats.indexed, stats.unchanged, stats.failed, stats.scanned
                ),
                Err(e) => println!("[index] failed: {e}"),
            },
            Ok(Msg::SearchDone(outcome)) => {
                saw_done = true;
                match outcome {
                    Ok((results, reranked)) => {
                        println!(
                            "\n== top {} result(s) (reranked={reranked}) ==",
                            results.len()
                        );
                        for (i, r) in results.iter().enumerate() {
                            println!("{}  {:>8.3}  {}  p.{}", i + 1, r.distance, r.path, r.page);
                        }
                    }
                    Err(e) => {
                        println!("search failed: {e}");
                    }
                }
            }
            Err(_) => {}
        }
        if !submitted && model_gate && rr_gate && db_gate {
            submitted = true;
            eprintln!("[probe] submitting search {query:?}");
            if engine
                .send(Cmd::Search {
                    query: query.clone(),
                })
                .is_err()
            {
                anyhow::bail!("engine stopped");
            }
        }
    }
    if !saw_done {
        anyhow::bail!("timed out waiting for the worker");
    }

    let log = warn::session_log_path();
    if let Ok(text) = std::fs::read_to_string(&log) {
        println!("\n== session log trace lines ({}) ==", log.display());
        for line in text.lines().filter(|l| l.contains("[search]")) {
            println!("{line}");
        }
    }
    Ok(())
}
