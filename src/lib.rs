//! Library crate for the `pdfsearch-rs` binaries (popup, GUI, model service).
//!
//! Modules are shared across the binaries so the model service
//! (`pdfsearch-model.exe`) can load the same encoder/config code as the popup
//! and the GUI.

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
pub mod picker;
pub mod popup;
pub mod probe;
pub mod rerank;
pub mod search;
pub mod single_instance;
pub mod walker;
pub mod warn;
pub mod watcher;
