//! Path resolution for the model directory and the SQLite database.

use std::path::{Path, PathBuf};

pub const MODEL_SUBDIR: &str = "models/bge-m3-int8";
/// Reranker model subdirectory (jina-reranker-v2-base-multilingual int8).
pub const RERANK_MODEL_SUBDIR: &str = "models/jina-reranker-v2-int8";
pub const DEFAULT_DB_NAME: &str = "file_index.db";
pub const EMBED_BATCH_SIZE: usize = 32;

/// Where a resolved model directory came from; shown in the GUI so the user can
/// see which discovery rule produced the path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSource {
    Env,
    Prefs,
    Exe,
    ExeParent,
    ExeGrandparent,
    Cwd,
}

/// Shared discovery chain for a model subdirectory: env override, saved prefs,
/// exe-relative probes, then cwd.
fn resolve_model_dir(subdir: &str, env_var: &str) -> Option<(PathBuf, ModelSource)> {
    if let Ok(p) = std::env::var(env_var) {
        let p = PathBuf::from(p);
        if p.is_dir() {
            return Some((p, ModelSource::Env));
        }
    }
    if let Some(p) = load_prefs().model_dir
        && p.is_dir()
    {
        return Some((p, ModelSource::Prefs));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let mut cand = dir.join(subdir);
        if cand.is_dir() {
            return Some((cand, ModelSource::Exe));
        }
        cand = dir.join("..").join(subdir);
        if cand.is_dir() {
            return Some((cand, ModelSource::ExeParent));
        }
        cand = dir.join("../..").join(subdir);
        if cand.is_dir() {
            return Some((cand, ModelSource::ExeGrandparent));
        }
    }
    let cand = std::env::current_dir().ok()?.join(subdir);
    if cand.is_dir() {
        Some((cand, ModelSource::Cwd))
    } else {
        None
    }
}

/// Resolve the bge-m3 model directory, returning the path and its source.
/// Order of preference:
/// 1. `PDFSEARCH_MODEL_DIR` environment variable
/// 2. Saved `model_dir` preference (see [load_prefs])
/// 3. `<exe dir>/models/bge-m3-int8`
/// 4. `<exe dir>/../models/bge-m3-int8`  (exe in `target/debug`, `target/release`)
/// 5. `<exe dir>/../../models/bge-m3-int8` (exe in `target/debug/…` deeper)
/// 6. `<cwd>/models/bge-m3-int8`
pub fn find_model_dir_with_source() -> Option<(PathBuf, ModelSource)> {
    resolve_model_dir(MODEL_SUBDIR, "PDFSEARCH_MODEL_DIR")
}

/// Resolve the model directory (path only, see [find_model_dir_with_source]).
pub fn find_model_dir() -> Option<PathBuf> {
    find_model_dir_with_source().map(|(p, _)| p)
}

/// Resolve the reranker model directory, returning the path and its source.
/// Mirrors [find_model_dir_with_source] but for the Jina cross-encoder:
/// `PDFSEARCH_RERANK_MODEL_DIR` env override, else `models/jina-reranker-v2-int8`
/// via the same exe/cwd probes.
pub fn find_reranker_dir_with_source() -> Option<(PathBuf, ModelSource)> {
    resolve_model_dir(RERANK_MODEL_SUBDIR, "PDFSEARCH_RERANK_MODEL_DIR")
}

/// Resolve the reranker model directory (path only, see
/// [find_reranker_dir_with_source]).
pub fn find_reranker_dir() -> Option<PathBuf> {
    find_reranker_dir_with_source().map(|(p, _)| p)
}

/// Resolve the database path. Order of preference:
/// 1. `PDFSEARCH_DB` environment variable
/// 2. `<exe dir>/file_index.db` (created there if absent)
/// 3. `<cwd>/file_index.db`
pub fn find_db_path() -> PathBuf {
    if let Ok(p) = std::env::var("PDFSEARCH_DB") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        return dir.join(DEFAULT_DB_NAME);
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(DEFAULT_DB_NAME)
}

pub fn path_to_string(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

// ---- User preferences (paths persist across launches) ----

/// Persistent user preferences, stored as `key=value` lines in
/// `%APPDATA%\pdfsearch-rs\prefs.txt` (fallback: next to the exe).
#[derive(Debug, Clone, Default)]
pub struct Prefs {
    pub model_dir: Option<PathBuf>,
    pub root_dir: Option<PathBuf>,
    pub db_path: Option<PathBuf>,
}

pub fn prefs_path() -> PathBuf {
    if let Ok(dir) = std::env::var("APPDATA") {
        PathBuf::from(dir).join("pdfsearch-rs").join("prefs.txt")
    } else {
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("prefs.txt")
    }
}

pub fn load_prefs() -> Prefs {
    let mut prefs = Prefs::default();
    let Ok(text) = std::fs::read_to_string(prefs_path()) else {
        return prefs;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        match key.trim() {
            "model_dir" => prefs.model_dir = Some(PathBuf::from(value)),
            "root_dir" => prefs.root_dir = Some(PathBuf::from(value)),
            "db_path" => prefs.db_path = Some(PathBuf::from(value)),
            _ => {}
        }
    }
    prefs
}

pub fn save_prefs(prefs: &Prefs) {
    let path = prefs_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut out = String::new();
    if let Some(p) = &prefs.model_dir {
        out.push_str(&format!("model_dir={}\n", path_to_string(p)));
    }
    if let Some(p) = &prefs.root_dir {
        out.push_str(&format!("root_dir={}\n", path_to_string(p)));
    }
    if let Some(p) = &prefs.db_path {
        out.push_str(&format!("db_path={}\n", path_to_string(p)));
    }
    let _ = std::fs::write(path, out);
}

/// Resolve the ONNX Runtime shared library. Order of preference:
/// 1. `ORT_DYLIB_PATH` environment variable
/// 2. `<exe dir>/onnxruntime.dll`
pub fn find_ort_dylib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH")
        && !p.is_empty()
    {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let cand = dir.join("onnxruntime.dll");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}
