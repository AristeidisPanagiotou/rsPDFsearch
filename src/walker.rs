//! PDF walker mirroring `build_index.py`'s `iter_pdfs`.

use std::path::{Path, PathBuf};

pub const EXCLUDE_DIRS: &[&str] = &[
    "appdata",
    "$recycle.bin",
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".env",
    ".cache",
    ".conda",
    "anaconda3",
    "miniconda3",
    "site-packages",
    ".vscode",
    ".idea",
    ".gradle",
    ".nuget",
    ".cargo",
    ".rustup",
    "onedrive",
    "dropbox",
    "google drive",
    ".ollama",
    "models",
    "tmp",
    "temp",
    "windows",
];

pub const MAX_SIZE_MB: u64 = 200;
pub const MAX_PATH_LEN: usize = 240;

pub fn is_excluded_dir(name: &str) -> bool {
    EXCLUDE_DIRS.iter().any(|e| e.eq_ignore_ascii_case(name))
}

/// `.indexignore` rules: one pattern per line, `#` comments, case-insensitive
/// substring match against the lowercased path with `\` normalized to `/`
/// (spec §5).
pub struct IgnoreRules {
    patterns: Vec<String>,
}

impl IgnoreRules {
    pub fn from_root(root: &Path) -> Self {
        let mut patterns = Vec::new();
        let path = root.join(".indexignore");
        if let Ok(content) = std::fs::read_to_string(&path) {
            for line in content.lines() {
                // Strip BOM (Windows tools often write UTF-8 with BOM).
                let l = line.trim().trim_start_matches('\u{FEFF}');
                if l.is_empty() || l.starts_with('#') {
                    continue;
                }
                patterns.push(l.to_lowercase());
            }
        }
        Self { patterns }
    }

    fn normalized_lower(path: &Path) -> String {
        path.to_string_lossy().replace('\\', "/").to_lowercase()
    }

    pub fn is_ignored(&self, path: &Path) -> bool {
        let np = Self::normalized_lower(path);
        self.patterns.iter().any(|pat| np.contains(pat.as_str()))
    }
}

pub fn iter_pdfs(root: &Path) -> Vec<PathBuf> {
    let ignore = IgnoreRules::from_root(root);
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        // Collect into a Vec first because directories must be processed in a
        // deterministic order (walk order affects nothing downstream, though).
        let mut subdirs = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let ft = match entry.file_type() {
                Ok(t) => t,
                Err(_) => continue,
            };
            if ft.is_dir() {
                if let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && !is_excluded_dir(name)
                    && !ignore.is_ignored(&path)
                {
                    subdirs.push(path);
                }
            } else if ft.is_file() {
                let lower = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if !lower.ends_with(".pdf") {
                    continue;
                }
                let plen = path.to_string_lossy().len();
                if plen > MAX_PATH_LEN {
                    eprintln!(
                        "warning: skipping {}: path too long ({plen} > {MAX_PATH_LEN})",
                        path.display()
                    );
                    continue;
                }
                if ignore.is_ignored(&path) {
                    continue;
                }
                if let Ok(md) = entry.metadata()
                    && md.len() > MAX_SIZE_MB * 1024 * 1024
                {
                    continue;
                }
                out.push(path);
            }
        }
        subdirs.sort();
        for d in subdirs.into_iter().rev() {
            stack.push(d);
        }
    }
    out.sort();
    out
}
