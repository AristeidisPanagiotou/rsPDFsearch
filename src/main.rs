//! PDF Search monolith: local RAG over PDFs (bge-m3 int8 + sqlite-vec + egui)
//!
//! Usage:
//!   pdfsearch.exe              run the PDF Search monolith (popup UI). The
//!                             resident hotkey watcher (pdfsearch-hotkey.exe)
//!                             spawns/shows/hides/quits this process.
//!   pdfsearch.exe index <root> [--limit N] [--ocr auto|off|force]
//!                             [--ocr-max-pages N] [--ocr-dpi N]
//!                             index all PDFs under <root> using a local model
//!                             (--ocr: OCR sparse pages with embedded Tesseract
//!                             + pdfium; default auto)
//!   pdfsearch.exe search "<query>" [--top K] [--rerank]
//!                             print top-K matches for a query; --rerank
//!                             additionally reorders candidates with the Jina
//!                             multilingual cross-encoder (slower, more accurate)
//!   pdfsearch.exe --probe     print a GPU/system capability report and exit
//!                             (diagnoses instant-close popups; no window)
//!
//! Environment:
//!   PDFSEARCH_MODEL_DIR         path to bge-m3-int8 model folder
//!   PDFSEARCH_DB                path to SQLite database file
//!   PDFSEARCH_SHOW_ON_START     1 = open the popup visible on startup (set by
//!                               the watcher when it spawns this process)
//!   PDFSEARCH_BACKEND          dx12 | warp | gl — force a GPU backend (the
//!                               watcher auto-selects one when unset)
//!   PDFSEARCH_PROBE_SUMMARY    watcher-supplied probe summary (logged at
//!                               monolith start so instant exits leave evidence)

use std::path::PathBuf;

use pdfsearch_rs::{config, encoder, indexer, ocr, popup, probe, rerank, search, warn};

fn print_usage() {
    eprintln!(
        "usage: pdfsearch [index <root> [--limit N] [--ocr auto|off|force] [--ocr-max-pages N] [--ocr-dpi N] | search \"<query>\" [--top K] [--rerank] | --probe]"
    );
}

fn parse_limit(args: &[String]) -> Option<usize> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--limit" && i + 1 < args.len() {
            return args[i + 1].parse().ok();
        }
        i += 1;
    }
    None
}

/// Parse `--ocr auto|off|force`, `--ocr-max-pages N`, `--ocr-dpi N` from the
/// index command line; unknown values fall back to defaults with a warning.
fn parse_ocr_args(args: &[String]) -> ocr::OcrConfig {
    let mut cfg = ocr::OcrConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ocr" if i + 1 < args.len() => {
                cfg.mode = match args[i + 1].as_str() {
                    "auto" => ocr::OcrMode::Auto,
                    "off" => ocr::OcrMode::Off,
                    "force" => ocr::OcrMode::Force,
                    other => {
                        eprintln!("warning: unknown --ocr mode {other}, using auto");
                        ocr::OcrMode::Auto
                    }
                };
                i += 2;
            }
            "--ocr-max-pages" if i + 1 < args.len() => {
                cfg.max_pages = args[i + 1].parse().unwrap_or(ocr::MAX_OCR_PAGES);
                i += 2;
            }
            "--ocr-dpi" if i + 1 < args.len() => {
                cfg.dpi = args[i + 1].parse().unwrap_or(ocr::DEFAULT_OCR_DPI);
                i += 2;
            }
            _ => i += 1,
        }
    }
    cfg
}

fn cmd_index(args: &[String]) -> anyhow::Result<()> {
    if args.is_empty() {
        print_usage();
        std::process::exit(2);
    }
    let root = PathBuf::from(&args[0]);
    if !root.is_dir() {
        anyhow::bail!("root folder does not exist: {}", root.display());
    }
    let db = config::find_db_path();
    let limit = parse_limit(args);
    let ocr_cfg = parse_ocr_args(args);
    // CLI indexing runs against a local model directly (no window, no engine).
    let model_dir = config::find_model_dir()
        .ok_or_else(|| anyhow::anyhow!("model directory not found (set PDFSEARCH_MODEL_DIR)"))?;
    let mut embedder = encoder::BgeM3Int8::load(&model_dir)?;
    // Scoped OCR session: fail soft (missing pdfium.dll / no traineddata) so
    // text-layer indexing still completes untouched.
    let mut ocr_session = match ocr_cfg.mode {
        ocr::OcrMode::Off => None,
        _ => match ocr::TesseractOcr::try_new(ocr_cfg) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("warning: OCR unavailable ({e:#}); continuing without OCR");
                None
            }
        },
    };
    let stats = indexer::index_tree(
        &root,
        &db,
        limit,
        Some(&|i, u, f, s, _n, _m, _o, line| {
            eprintln!(
                "[{i} new / {u} cached / {f} failed / {s} scanned] \
                 {line}"
            );
        }),
        ocr_session.as_mut().map(|s| s as &mut dyn ocr::OcrEngine),
        &mut embedder,
    )?;
    let mut summary = format!(
        "done: {} indexed, {} unchanged, {} failed, {} scanned",
        stats.indexed, stats.unchanged, stats.failed, stats.scanned
    );
    if stats.ocr_pages > 0 {
        summary.push_str(&format!(
            ", {} OCR pages / {} chars",
            stats.ocr_pages, stats.ocr_chars
        ));
    }
    if stats.mchunks > 0 {
        summary.push_str(&format!(", {} mini-chunks", stats.mchunks));
    }
    println!("{summary}");
    Ok(())
}

fn cmd_search(args: &[String]) -> anyhow::Result<()> {
    if args.is_empty() {
        print_usage();
        std::process::exit(2);
    }
    // Parse `--top K`, `--rerank`, `--mode {dense|hybrid}`; treat everything
    // else as query words.
    let mut top = search::TOP_FILES;
    let mut rerank = false;
    let mut dense_only = false;
    let mut query_parts: Vec<&String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--top" && i + 1 < args.len() {
            top = args[i + 1].parse().unwrap_or(search::TOP_FILES);
            i += 2;
        } else if args[i] == "--rerank" {
            rerank = true;
            i += 1;
        } else if args[i] == "--mode" && i + 1 < args.len() {
            match args[i + 1].as_str() {
                "dense" => dense_only = true,
                "hybrid" => dense_only = false,
                other => anyhow::bail!("unknown --mode: {other} (expected dense|hybrid)"),
            }
            i += 2;
        } else {
            query_parts.push(&args[i]);
            i += 1;
        }
    }
    if rerank && dense_only {
        anyhow::bail!("--rerank requires --mode hybrid (reranking needs RRF candidates)");
    }
    let query = query_parts
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let db = config::find_db_path();
    let model_dir = config::find_model_dir()
        .ok_or_else(|| anyhow::anyhow!("model directory not found (set PDFSEARCH_MODEL_DIR)"))?;
    let mut embedder = encoder::BgeM3Int8::load(&model_dir)?;
    let results = if rerank {
        let rr_dir = config::find_reranker_dir().ok_or_else(|| {
            anyhow::anyhow!("reranker model directory not found (set PDFSEARCH_RERANK_MODEL_DIR)")
        })?;
        let mut rr = rerank::Reranker::load(&rr_dir)?;
        search::search_reranked(
            &query,
            &db,
            &mut embedder,
            &mut rr,
            search::K_CHUNKS,
            search::RERANK_CANDIDATES,
            top,
        )?
    } else if dense_only {
        search::search_dense_only(&query, &db, &mut embedder, search::K_CHUNKS, top)?
    } else {
        search::search(&query, &db, &mut embedder, search::K_CHUNKS, top)?
    };
    for r in &results {
        println!("{:.3}  {}  p.{}", r.distance, r.path, r.page);
    }
    Ok(())
}

/// Install a panic hook that records panics in the unified session log
/// (`pdfsearch.log`). The GUI binary has no console; without this a crash in
/// any thread silently aborts the process (the “popup flashes and closes”
/// symptom) and leaves zero evidence.
fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let msg = format!("panic: {info}");
        eprintln!("{msg}");
        warn::append_error_log(&msg);
    }));
}

/// `pdfsearch.exe --probe [--verbose]`: print what GPU backends the host
/// supports, then exit. Runs no model loading and opens no window — safe on
/// any machine. `--verbose` adds per-step HRESULT diagnostics.
fn cmd_probe(args: &[String]) -> anyhow::Result<()> {
    let verbose = args.iter().any(|a| a == "--verbose");
    let (report, detail) = probe::detect_with_log();
    print!("{}", probe::report_text(&report));
    if verbose {
        for line in &detail {
            println!("  {line}");
        }
    }
    match probe::recommended_backend(&report) {
        Some(b) => println!("recommended backend: {}", b.as_str()),
        None => println!("recommended backend: none (UI may need a GPU driver)"),
    }
    Ok(())
}

fn run_monolith() -> anyhow::Result<()> {
    // Unified session log: truncate + header once per monolith start.
    warn::init_session_log();
    // Persist the watcher's pre-spawn probe and any backend override so the
    // log tells the full story even when the GUI dies instantly.
    if let Ok(summary) = std::env::var("PDFSEARCH_PROBE_SUMMARY") {
        if !summary.is_empty() {
            warn::append_error_log(&format!("watcher probe: {summary}"));
        }
    }
    if let Ok(backend) = std::env::var("PDFSEARCH_BACKEND") {
        if !backend.is_empty() {
            warn::append_error_log(&format!("gpu: backend chosen by watcher/env: {backend}"));
        }
    }
    popup::run_popup()
}

fn main() -> anyhow::Result<()> {
    install_panic_hook();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        None => run_monolith(),
        Some("index") => cmd_index(&args[1..]),
        Some("search") => cmd_search(&args[1..]),
        Some("--probe") => cmd_probe(&args[1..]),
        Some("-h") | Some("--help") => {
            print_usage();
            Ok(())
        }
        Some(other) => {
            eprintln!("unknown command: {other}");
            print_usage();
            std::process::exit(2);
        }
    }
}
