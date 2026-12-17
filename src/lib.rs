//! Library crate for the `pdfsearch` executable (watcher, popup, engine).
//!
//! Modules are shared by the single binary and its tests/examples so the
//! watcher, popup and engine load the same encoder/config code.

#[cfg(test)]
pub mod bench;
pub mod config;
pub mod db;
pub mod encoder;
pub mod engine;
pub mod indexer;
pub mod names;
pub mod ocr;
pub mod ort;
pub mod pdf;
pub mod popup;
pub mod probe;
pub mod rerank;
pub mod search;
pub mod single_instance;
pub mod walker;
pub mod warn;
pub mod watcher;
