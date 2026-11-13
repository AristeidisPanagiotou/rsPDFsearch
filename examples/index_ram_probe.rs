//! RAM probe: index + token-backfill memory must be evicted once indexing
//! completes (the popup engine path keeps the embedding model loaded for
//! searches, so pooled parallel ORT sessions must not stay resident). Prints
//! WorkingSet around an in-process `index_tree` run over the Bureau corpus; a
//! sampler thread logs RSS every 250 ms so the backfill peak is visible too.
//!
//! Run:
//!   cargo build --release --example index_ram_probe
//!   $env:PDFSEARCH_DB = path\to\fresh\file_index.db
//!   .\target\release\examples\index_ram_probe.exe

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[allow(non_snake_case)]
#[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[allow(non_snake_case)]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn GetProcessMemoryInfo(
        process: *mut c_void,
        ppsmemcounters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
}

fn rss_mb() -> f64 {
    let mut pmc: ProcessMemoryCounters = unsafe { std::mem::MaybeUninit::zeroed().assume_init() };
    pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
    unsafe {
        GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb);
    }
    pmc.working_set_size as f64 / (1024.0 * 1024.0)
}

fn main() -> anyhow::Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_sampler = stop.clone();
    let sampler = std::thread::spawn(move || {
        while !stop_sampler.load(Ordering::Relaxed) {
            println!("[sample] rss={:.1} MB", rss_mb());
            std::thread::sleep(Duration::from_millis(250));
        }
    });

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/Bureau");
    let db = pdfsearch_rs::config::find_db_path();
    let model_dir = pdfsearch_rs::config::find_model_dir().expect("PDFSEARCH_MODEL_DIR not set");

    let mut embedder = pdfsearch_rs::encoder::BgeM3Int8::load(&model_dir)?;
    println!("baseline (model loaded, before index): {:.1} MB", rss_mb());

    let stats = pdfsearch_rs::indexer::index_tree(&root, &db, None, None, None, &mut embedder)?;
    println!(
        "index done: {} indexed, {} scanned, {} OCR pages",
        stats.indexed, stats.scanned, stats.ocr_pages
    );

    // Let the sampler record the post-index (post-eviction) steady state.
    std::thread::sleep(Duration::from_millis(1200));
    stop.store(true, Ordering::Relaxed);
    sampler.join().unwrap();

    println!(
        "final (after index + backfill eviction): {:.1} MB",
        rss_mb()
    );
    Ok(())
}
