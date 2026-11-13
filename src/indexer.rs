//! Indexing pipeline mirroring `indexer.py`.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use rusqlite::Connection;
use sha1::Digest;

use crate::db::{ensure_chunks_fts_backfilled, file_row, serialize_float32, setup_schema};
use crate::encoder::Embedder;
use crate::ocr::OcrEngine;
use crate::pdf::{extract_pdf, pdfium_pages_text};
use crate::search::ensure_token_embeddings_backfilled;
use crate::walker::iter_pdfs;

pub const CHUNK_CHARS: usize = 1000;
pub const OVERLAP: usize = 100;
pub const MIN_CHUNK_CHARS: usize = 80;
/// Floor for the fallback "mini-chunk" pass. When a small document's native
/// text yields no chunk ≥ [`MIN_CHUNK_CHARS`] (e.g. ID cards, short forms), the
/// same sliding chunker runs again at this lower threshold so short-but-real
/// text is indexed without triggering OCR.
pub const MIN_MCHUNK_CHARS: usize = 10;

/// Page number used for the synthetic standalone filename chunk. Content
/// chunks always start at page 1; the filename chunk shares page 1 (matching
/// the legacy fallback's presentation) but uses [`FILENAME_CHUNK_IDX`] so it
/// sorts after every real chunk on that page.
pub const FILENAME_CHUNK_PAGE: u32 = 1;

/// `chunk_idx` sentinel for the synthetic filename chunk — far larger than
/// any real per-page chunk index, so `ORDER BY page, chunk_idx` places it
/// last (a true trailing chunk).
pub const FILENAME_CHUNK_IDX: i64 = 1_000_000_000;

/// Sliding chunks measured in **characters** (matches the Python reference:
/// `CHUNK_CHARS = 1000` chars with `OVERLAP = 100` chars). Byte offsets are
/// derived from the char index so slices are always valid UTF-8.
pub fn chunks(text: &str) -> Vec<String> {
    let idx: Vec<(usize, char)> = text.char_indices().collect();
    let n = idx.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < n {
        let end = (start + CHUNK_CHARS).min(n);
        let byte_start = idx[start].0;
        let byte_end = if end < n { idx[end].0 } else { text.len() };
        out.push(text[byte_start..byte_end].to_string());
        if end >= n {
            break;
        }
        start += CHUNK_CHARS - OVERLAP;
    }
    out
}

/// sha1 of whitespace-normalized lowercase text (matches `chunk_hash`).
pub fn chunk_hash(text: &str) -> String {
    let normalized = text
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let digest = sha1::Sha1::digest(normalized.as_bytes());
    format!("{:x}", digest)
}

/// sha256 hex of a file's contents.
pub fn file_hash(path: &Path) -> anyhow::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let f = std::fs::File::open(path)?;
    let mut reader = std::io::BufReader::new(f);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn mtime_secs(path: &Path) -> anyhow::Result<f64> {
    let md = std::fs::metadata(path)?;
    let m = md.modified().unwrap_or(SystemTime::now());
    Ok(m.duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0))
}

/// Basename without its last extension (e.g. `cv_2023.pdf` -> `cv_2023`).
/// Used for filename injection into the first chunk; the `.pdf` suffix is
/// deliberately stripped so a query like "pdf" does not match every file.
fn filename_stem(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(|n| {
            let stem = std::path::Path::new(n)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(n);
            stem.trim().to_string()
        })
        .unwrap_or_default()
}

/// Index one PDF. Returns `true` if (re)indexed, `false` if unchanged.
/// Mirrors `index_pdf` including per-file commit and the vec0 per-row delete
/// pattern.
/// Canonical absolute path as a plain Windows path string (strips the `\\?\`
/// verbatim prefix that `canonicalize` adds; the prefix breaks `explorer`'s
/// `/select,` argument).
fn canonical_rel_string(path: &Path) -> String {
    let p = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let s = crate::config::path_to_string(&p);
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

/// Delete every row belonging to one tracked file: embedding vectors, FTS5
/// rows, chunk text, and the file row itself. Used both when a present file
/// is reindexed with different content and when a tracked file vanishes from
/// disk during a tree walk.
fn remove_file_rows(conn: &Connection, rel: &str) -> anyhow::Result<()> {
    let old_ids: Vec<i64> = {
        let mut stmt = conn.prepare("SELECT rowid FROM chunks WHERE file_path = ?1")?;
        let rows = stmt.query_map([rel], |r| r.get::<_, i64>(0))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };
    for rid in old_ids {
        conn.execute("DELETE FROM chunk_embeddings WHERE chunk_rowid = ?1", [rid])
            .with_context(|| format!("delete embedding rows for chunk {rid}"))?;
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?1", [rid])
            .with_context(|| format!("delete fts rows for chunk {rid}"))?;
    }
    conn.execute("DELETE FROM chunks WHERE file_path = ?1", [rel])
        .with_context(|| format!("delete chunk rows for {rel}"))?;
    conn.execute(
        "DELETE FROM files_fts WHERE rowid IN (SELECT rowid FROM files WHERE path = ?1)",
        [rel],
    )
    .with_context(|| format!("delete files_fts rows for {rel}"))?;
    conn.execute("DELETE FROM files WHERE path = ?1", [rel])
        .with_context(|| format!("delete file row for {rel}"))?;
    Ok(())
}

/// Outcome of indexing one PDF: whether it was (re)indexed plus per-tier chunk
/// counts used for logging (normal text chunks, fallback mini-chunks, OCR
/// chunks).
#[derive(Debug, Clone, Copy, Default)]
pub struct FileIndexOutcome {
    pub indexed: bool,
    pub normal_chunks: usize,
    pub mchunks: usize,
    pub ocr_chunks: usize,
    /// Whether the normal text-layer chunking pass ran for this file.
    pub normal_fired: bool,
    /// Whether the mini-chunk fallback pass ran (only when the normal pass
    /// yielded zero usable chunks).
    pub mini_fired: bool,
    /// Whether the OCR fallback ran (only when both text passes yielded zero
    /// usable chunks and an OCR engine was available).
    pub ocr_fired: bool,
}

impl FileIndexOutcome {
    /// Per-tier strategy report for logs, e.g. `chunk 12 mchunk - ocr 0`.
    ///
    /// Token rules: strategy fired + chunks retrieved → the count; fired but
    /// zero chunks → `0`; never fired → `-`.
    pub fn strategy_report(&self) -> String {
        let tok = |fired: bool, n: usize| {
            if fired {
                n.to_string()
            } else {
                "-".to_string()
            }
        };
        format!(
            "chunk {} mchunk {} ocr {}",
            tok(self.normal_fired, self.normal_chunks),
            tok(self.mini_fired, self.mchunks),
            tok(self.ocr_fired, self.ocr_chunks),
        )
    }
}

pub fn index_pdf(
    path: &Path,
    conn: &mut Connection,
    embedder: &mut dyn Embedder,
    ocr: Option<&mut dyn OcrEngine>,
) -> anyhow::Result<FileIndexOutcome> {
    let rel = canonical_rel_string(path);
    let size = std::fs::metadata(path)?.len() as i64;
    let mtime = mtime_secs(path)?;

    let existing = file_row(conn, &rel)?;
    if let Some((_, m, s)) = &existing
        && (*m - mtime).abs() < f64::EPSILON
        && *s == size
    {
        return Ok(FileIndexOutcome {
            indexed: false,
            normal_chunks: 0,
            mchunks: 0,
            ocr_chunks: 0,
            normal_fired: false,
            mini_fired: false,
            ocr_fired: false,
        }); // fast path
    }

    let fh = file_hash(path)?;
    if let Some((h, _, _)) = &existing
        && h == &fh
    {
        return Ok(FileIndexOutcome {
            indexed: false,
            normal_chunks: 0,
            mchunks: 0,
            ocr_chunks: 0,
            normal_fired: false,
            mini_fired: false,
            ocr_fired: false,
        }); // contents unchanged
    }

    // --- delete old vectors by primary key, then old text rows ---
    remove_file_rows(conn, &rel)?;

    // --- extract + chunk + dedupe (text layer) ---
    let (pages, page_count) = extract_pdf(path)?;
    let mut seen = std::collections::HashSet::new();
    // (page_no, chunk_idx, text, is_ocr)
    let mut flat: Vec<(u32, i64, String, i64, i64)> = Vec::new();
    let mut normal_chunks = 0usize;
    let mut ocr_chunks = 0usize;
    let mut mchunks = 0usize;
    // Whether the OCR fallback ran (set when triggered below).
    let mut ocr_fired = false;
    for page in &pages {
        for (ci, c) in chunks(&page.text).into_iter().enumerate() {
            if c.trim().chars().count() < MIN_CHUNK_CHARS {
                continue;
            }
            let ch = chunk_hash(&c);
            if !seen.insert(ch) {
                continue;
            }
            flat.push((page.page_no, ci as i64, c, 0, 0));
            normal_chunks += 1;
        }
    }

    // --- mini-chunk fallback ---
    // Small documents (ID cards, short forms) often have native text below the
    // MIN_CHUNK_CHARS floor on every page, which would previously send them
    // through OCR. If the normal pass produced zero usable chunks, re-run the
    // same sliding chunker at MIN_MCHUNK_CHARS so short-but-real text is indexed
    // without the OCR cost; OCR remains reserved for truly scanned/image-only
    // documents.
    let mini_fired = flat.is_empty();
    if flat.is_empty() {
        for page in &pages {
            for (ci, c) in chunks(&page.text).into_iter().enumerate() {
                if c.trim().chars().count() < MIN_MCHUNK_CHARS {
                    continue;
                }
                let ch = chunk_hash(&c);
                if !seen.insert(ch) {
                    continue;
                }
                flat.push((page.page_no, ci as i64, c, 0, 1));
                mchunks += 1;
            }
        }
        // Pdfium text-layer fallback (mchunk tier): if pdf_oxide still produced
        // nothing usable, ask the same renderer used for OCR for its text. This
        // runs before OCR so scanned-looking-but-text-bearing PDFs are indexed
        // at the cheap mini-tier instead of consuming an OCR budget.
        if flat.is_empty() {
            let recovered = pdfium_pages_text(path, pages.iter().map(|p| p.page_no));
            for (page_no, text) in recovered {
                for (ci, c) in chunks(&text).into_iter().enumerate() {
                    if c.trim().chars().count() < MIN_MCHUNK_CHARS {
                        continue;
                    }
                    let ch = chunk_hash(&c);
                    if !seen.insert(ch) {
                        continue;
                    }
                    flat.push((page_no, ci as i64, c, 0, 1));
                    mchunks += 1;
                }
            }
        }
    }

    // --- OCR fallback (spec §3): session-scoped, fail-soft ---
    // OCR is a per-file fallback: it runs only when native text extraction
    // produced no indexable chunks (scanned/image-only PDFs). Files with any
    // usable text-layer chunk are never OCR'd, so a document never yields both
    // native and OCR copies of the same content.
    if flat.is_empty()
        && let Some(ocr) = ocr
    {
        ocr_fired = true;
        let text_pages: Vec<(u32, String)> =
            pages.iter().map(|p| (p.page_no, p.text.clone())).collect();
        match ocr.ocr_pages(path, &text_pages, page_count) {
            Ok(ocr_pages) => {
                for (page_no, text) in ocr_pages {
                    for (ci, c) in chunks(&text).into_iter().enumerate() {
                        if c.trim().chars().count() < MIN_CHUNK_CHARS {
                            continue;
                        }
                        // No hash-dedupe among OCR chunks: identical OCR content
                        // on different scanned pages must not be collapsed away.
                        flat.push((page_no, ci as i64, c, 1, 0));
                        ocr_chunks += 1;
                    }
                }
            }
            Err(e) => {
                eprintln!("[ocr] FAIL {}: {e:#}", path.display());
            }
        }
    }

    // --- standalone filename chunk (semantic filename search) ---
    // Append exactly one synthetic trailing chunk per file whose text is an
    // expanded form of the basename stem (original spelling, folded,
    // and Greek→Latin transliterations — see `crate::names`). It participates
    // in the dense + lexical index as an ordinary candidate, so name matches
    // are ranked in-band (RRF fusion + reranker) instead of being injected
    // into content text or appended out-of-order after retrieval.
    let stem = filename_stem(path);
    if !stem.is_empty() {
        let fname_text = format!(
            "{} {}",
            crate::names::FILENAME_MATCH_SNIPPET_PREFIX,
            crate::names::expand_document_name(&stem)
        );
        flat.push((FILENAME_CHUNK_PAGE, FILENAME_CHUNK_IDX, fname_text, 0, 0));
    }

    if flat.is_empty() {
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT OR REPLACE INTO files(path, mtime, size, content_hash) VALUES (?1,?2,?3,?4)",
            rusqlite::params![rel, mtime, size, fh],
        )?;
        tx.commit()?;
        crate::db::sync_file_fts(conn, &rel)?;
        return Ok(FileIndexOutcome {
            indexed: true,
            normal_chunks,
            mchunks,
            ocr_chunks,
            normal_fired: true,
            mini_fired,
            ocr_fired,
        });
    }

    // --- embed, then insert chunks + vectors in one transaction ---
    let tx = conn.transaction()?;
    // Batch-embed in EMBED_BATCH_SIZE groups (spec §4/§6), then write rows.
    for batch in flat.chunks(crate::config::EMBED_BATCH_SIZE) {
        let texts: Vec<String> = batch.iter().map(|(_, _, t, _, _)| t.clone()).collect();
        let embs = embedder.embed(&texts)?;
        for ((page_no, ci, text, ocr_flag, mchunk_flag), emb) in batch.iter().zip(embs) {
            tx.execute(
                "INSERT INTO chunks(file_path, page, chunk_idx, text, ocr, mchunk) VALUES (?1,?2,?3,?4,?5,?6)",
                rusqlite::params![rel, page_no, ci, text, ocr_flag, mchunk_flag],
            )?;
            let rowid = tx.last_insert_rowid();
            let blob = serialize_float32(&emb);
            tx.execute(
                "INSERT INTO chunk_embeddings(chunk_rowid, embedding) VALUES (?1, ?2)",
                rusqlite::params![rowid, blob],
            )?;
            tx.execute(
                "INSERT INTO chunks_fts(rowid, text) VALUES (?1, ?2)",
                rusqlite::params![rowid, crate::db::normalize_for_fts(text)],
            )?;
        }
    }
    tx.execute(
        "INSERT OR REPLACE INTO files(path, mtime, size, content_hash) VALUES (?1,?2,?3,?4)",
        rusqlite::params![rel, mtime, size, fh],
    )?;
    tx.commit()?;
    crate::db::sync_file_fts(conn, &rel)?;
    Ok(FileIndexOutcome {
        indexed: true,
        normal_chunks,
        mchunks,
        ocr_chunks,
        normal_fired: true,
        mini_fired,
        ocr_fired,
    })
}

pub struct IndexStats {
    pub scanned: usize,
    pub indexed: usize,
    pub unchanged: usize,
    pub failed: usize,
    /// Pages OCR'd during this run (per-file fallback).
    pub ocr_pages: usize,
    /// Characters kept from OCR output during this run.
    pub ocr_chars: usize,
    /// Fallback mini-chunks indexed across every file in this run.
    pub mchunks: usize,
}

/// Progress callback type: (indexed, unchanged, failed, scanned, normal chunks,
/// mchunks, ocr chunks, detail line).
pub type ProgressFn = dyn Fn(usize, usize, usize, usize, usize, usize, usize, &str);

/// After walking `root`, remove rows for files that used to be tracked under
/// `root` but no longer exist on disk. Sweeps only paths beneath `root`
/// (case-insensitive, boundary-checked) so other roots' files stay intact.
fn prune_missing_files(
    conn: &mut Connection,
    root: &Path,
    seen: &std::collections::HashSet<String>,
) -> anyhow::Result<usize> {
    let root_str = canonical_rel_string(root);
    let root_lc = root_str.to_lowercase();
    let paths: Vec<String> = {
        let mut stmt = conn.prepare("SELECT path FROM files")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };
    let mut removed = 0;
    for p in paths {
        if seen.contains(&p) {
            continue;
        }
        let lc = p.to_lowercase();
        let under_root = match lc.strip_prefix(&root_lc) {
            Some(rest) => rest.is_empty() || rest.starts_with('\\') || rest.starts_with('/'),
            None => false,
        };
        if !under_root {
            continue;
        }
        remove_file_rows(conn, &p)?;
        removed += 1;
    }
    Ok(removed)
}

/// Walk `root`, index every PDF, committing per file.
pub fn index_tree(
    root: &Path,
    db_path: &Path,
    limit: Option<usize>,
    progress: Option<&ProgressFn>,
    mut ocr: Option<&mut dyn OcrEngine>,
    embedder: &mut dyn Embedder,
) -> anyhow::Result<IndexStats> {
    let pdfs = iter_pdfs(root);
    let pdfs: Vec<_> = match limit {
        Some(n) => pdfs.into_iter().take(n).collect(),
        None => pdfs,
    };

    let mut conn = crate::db::connect(db_path)?;
    setup_schema(&conn)?;
    ensure_chunks_fts_backfilled(&conn)?;
    crate::db::ensure_files_fts_backfilled(&conn)?;

    let mut stats = IndexStats {
        scanned: pdfs.len(),
        indexed: 0,
        unchanged: 0,
        failed: 0,
        ocr_pages: 0,
        ocr_chars: 0,
        mchunks: 0,
    };
    for pdf in &pdfs {
        let result = match ocr.as_deref_mut() {
            Some(e) => index_pdf(pdf, &mut conn, embedder, Some(e)),
            None => index_pdf(pdf, &mut conn, embedder, None),
        };
        match result {
            Ok(outcome) => {
                if outcome.indexed {
                    stats.indexed += 1;
                } else {
                    stats.unchanged += 1;
                    stats.mchunks += outcome.mchunks;
                }
                if let Some(p) = progress {
                    let status = if outcome.indexed { "ok" } else { "unchanged" };
                    p(
                        stats.indexed,
                        stats.unchanged,
                        stats.failed,
                        stats.scanned,
                        outcome.normal_chunks,
                        outcome.mchunks,
                        outcome.ocr_chunks,
                        &format!("{} {status} {}", outcome.strategy_report(), pdf.display()),
                    );
                }
            }
            Err(e) => {
                stats.failed += 1;
                if let Some(p) = progress {
                    p(
                        stats.indexed,
                        stats.unchanged,
                        stats.failed,
                        stats.scanned,
                        0,
                        0,
                        0,
                        &format!("FAIL {}: {e:#}", pdf.display()),
                    );
                }
                continue;
            }
        }
    }

    // Tombstone sweep: tracked files under `root` that vanished since the last
    // walk are removed from chunks/chunks_fts/chunk_embeddings/files (spec
    // §7.A.4).
    let seen: std::collections::HashSet<String> =
        pdfs.iter().map(|p| canonical_rel_string(p)).collect();
    let pruned = prune_missing_files(&mut conn, root, &seen)?;
    if pruned > 0
        && let Some(p) = progress
    {
        p(
            stats.indexed,
            stats.unchanged,
            stats.failed,
            stats.scanned,
            0,
            0,
            0,
            &format!("pruned {pruned} deleted file(s)"),
        );
    }

    // Token-embedding backfill (spec §5.4 expansion bridge) runs at the end of
    // indexing so the first search after a fresh DB never pays a multi-minute
    // lazy backfill. Skipped when meta already marks it done (incremental
    // reindexes).
    if ensure_token_embeddings_backfilled(&conn, embedder)?
        && let Some(p) = progress
    {
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM token_embeddings", [], |r| r.get(0))?;
        p(
            stats.indexed,
            stats.unchanged,
            stats.failed,
            stats.scanned,
            0,
            0,
            0,
            &format!("token embeddings backfilled ({n} tokens)"),
        );
    }

    if let Some(ocr) = ocr.as_mut() {
        let s = ocr.stats();
        stats.ocr_pages = s.pages;
        stats.ocr_chars = s.chars;
    }

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_never_split_utf8() {
        // Multi-byte characters plus long ASCII runs exercise every slice boundary.
        let text = "héllo wörld βeta ".repeat(140);
        for c in chunks(&text) {
            assert!(!c.is_empty());
            assert!(c.is_char_boundary(0));
            assert!(std::str::from_utf8(c.as_bytes()).is_ok());
        }
        // The concatenation must still begin with the original first characters.
        let all: String = chunks(&text).concat();
        assert!(all.starts_with("héllo wörld"));
    }

    #[test]
    fn chunks_overlap_produces_progressive_window() {
        let text = "a".repeat(5000);
        let out = chunks(&text);
        assert!(out.len() >= 5);
        assert_eq!(out[0].chars().count(), CHUNK_CHARS);
        // Each subsequent window starts CHUNK_CHARS - OVERLAP characters later.
        for (i, c) in out.iter().enumerate() {
            let start = i * (CHUNK_CHARS - OVERLAP);
            let expected = (CHUNK_CHARS.min(5000 - start)).max(1);
            assert_eq!(c.chars().count(), expected);
        }
    }

    #[test]
    fn chunks_greek_counts_chars_not_bytes() {
        // Greek characters are multi-byte in UTF-8; chunking must be measured
        // in characters to match the Python reference.
        let greek = "Τα σεμινάρια του ΕΥΔΟΚΙΜΟΥ περιλαμβάνουν θέματα πληροφορικής.";
        let long: String = greek.repeat(60);
        let out = chunks(&long);
        assert!(out.len() >= 2);
        assert_eq!(out[0].chars().count(), CHUNK_CHARS);
        for c in &out {
            let n = c.chars().count();
            assert!(n > 0 && n <= CHUNK_CHARS);
            assert!(c.is_char_boundary(0));
            assert!(std::str::from_utf8(c.as_bytes()).is_ok());
        }
    }

    #[test]
    fn chunk_hash_matches_sha1_hex() {
        let h = chunk_hash("  Hello   WORLD ");
        assert_eq!(h.len(), 40);
        assert!(h.chars().all(|c| c.is_ascii_hexdigit()));
    }

    /// Test-only embedder returning a 1024-dim zero vector per text.
    struct FakeEmbedder;

    impl crate::encoder::Embedder for FakeEmbedder {
        fn embed(&mut self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts.iter().map(|_| vec![0.0f32; 1024]).collect())
        }
    }

    /// Test-only OCR engine that records calls and returns one synthetic OCR
    /// page's text (>= MIN_CHUNK_CHARS) whenever invoked.
    struct CountingOcr {
        calls: usize,
        last_page_count: u32,
        last_text_pages_len: usize,
        /// When true, ocr_pages returns an empty result (simulates a failed or
        /// empty OCR run, e.g. when the routed language is not embedded).
        empty: bool,
    }

    impl CountingOcr {
        fn new() -> Self {
            Self {
                calls: 0,
                last_page_count: 0,
                last_text_pages_len: 0,
                empty: false,
            }
        }

        fn empty() -> Self {
            Self {
                empty: true,
                ..Self::new()
            }
        }
    }

    impl crate::ocr::OcrEngine for CountingOcr {
        fn ocr_pages(
            &mut self,
            _path: &Path,
            text_pages: &[(u32, String)],
            page_count: u32,
        ) -> anyhow::Result<Vec<crate::ocr::OcrPageText>> {
            self.calls += 1;
            self.last_page_count = page_count;
            self.last_text_pages_len = text_pages.len();
            if self.empty {
                return Ok(Vec::new());
            }
            Ok(vec![(
                1,
                "OCR extracted identity card number ID 12345. ".repeat(6),
            )])
        }

        fn stats(&self) -> crate::ocr::OcrStats {
            crate::ocr::OcrStats {
                pages: self.calls,
                chars: 0,
            }
        }
    }

    /// Hand-written single-page PDF whose content stream contains no text
    /// operators, so pdf_oxide extracts zero text blocks (simulates a scanned
    /// PDF without needing a real scan fixture).
    fn minimal_textless_pdf(dir: &std::path::Path) -> std::path::PathBuf {
        let mut buf = String::new();
        let mut offsets = Vec::new();
        offsets.push(buf.len());
        buf.push_str("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        offsets.push(buf.len());
        buf.push_str("2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
        offsets.push(buf.len());
        buf.push_str("3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n");
        offsets.push(buf.len());
        buf.push_str("4 0 obj\n<< /Length 10 >>\nstream\nq Q BT ET\nendstream\nendobj\n");
        let xref_pos = buf.len();
        buf.push_str(&format!(
            "xref\n0 {}\n0000000000 65535 f \n",
            offsets.len() + 1
        ));
        for off in &offsets {
            buf.push_str(&format!("{off:010} 00000 n \n"));
        }
        buf.push_str(&format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
            offsets.len() + 1
        ));
        let path = dir.join("scanned_like.pdf");
        std::fs::write(&path, buf).unwrap();
        path
    }

    #[test]
    fn ocr_skipped_when_text_layer_produces_chunks() {
        let corpus = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata")
            .join("rerank_corpus");
        let src = corpus.join("solar_pv_systems.pdf");
        if !src.exists() {
            eprintln!("skip: rerank corpus missing (run `python make_testdata.py`)");
            return;
        }
        let dir =
            std::env::temp_dir().join(format!("rspdf_indexer_ocr_skip_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pdf = dir.join("doc.pdf");
        std::fs::copy(&src, &pdf).unwrap();

        let db_path = dir.join("t.db");
        let mut conn = crate::db::connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        ensure_chunks_fts_backfilled(&conn).expect("backfill");

        let mut ed = FakeEmbedder;
        let mut ocr = CountingOcr::new();
        let oc = index_pdf(&pdf, &mut conn, &mut ed, Some(&mut ocr)).expect("index");
        assert!(oc.indexed);

        // Text layer produced chunks -> OCR must NOT run (per-file fallback).
        assert_eq!(ocr.calls, 0, "no OCR expected for textual PDF");
        let ocr_rows: i64 = conn
            .query_row("SELECT count(*) FROM chunks WHERE ocr = 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(ocr_rows, 0, "no OCR chunks expected for textual PDF");
        let total: i64 = conn
            .query_row("SELECT count(*) FROM chunks", [], |r| r.get(0))
            .unwrap();
        assert!(total > 0, "text-layer chunks must exist");
    }

    #[test]
    fn ocr_runs_only_when_file_yields_zero_chunks() {
        let dir =
            std::env::temp_dir().join(format!("rspdf_indexer_ocr_run_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pdf = minimal_textless_pdf(&dir);

        let db_path = dir.join("t.db");
        let mut conn = crate::db::connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        ensure_chunks_fts_backfilled(&conn).expect("backfill");

        let mut ed = FakeEmbedder;
        let mut ocr = CountingOcr::new();
        let oc = index_pdf(&pdf, &mut conn, &mut ed, Some(&mut ocr)).expect("index");
        assert!(oc.indexed);

        // Zero native chunks -> fallback triggers OCR for the whole file.
        assert_eq!(ocr.calls, 1, "OCR fallback must run for textless PDF");
        assert_eq!(ocr.last_page_count, 1);
        assert_eq!(
            ocr.last_text_pages_len, 0,
            "textless PDF reports no text pages"
        );
        let ocr_rows: i64 = conn
            .query_row("SELECT count(*) FROM chunks WHERE ocr = 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert!(ocr_rows > 0, "OCR chunks must be indexed");
        // The standalone filename chunk is the only non-OCR row.
        let native: i64 = conn
            .query_row("SELECT count(*) FROM chunks WHERE ocr = 0", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(native, 1, "only the filename chunk is non-OCR");

        // OCR content chunks are untouched by name injection; the filename
        // chunk carries the expanded basename instead.
        let stemmed_ocr: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks WHERE ocr = 1 AND instr(text, 'scanned_like') > 0",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(stemmed_ocr, 0, "OCR chunks must not be stem-injected");
        let fname: String = conn
            .query_row("SELECT text FROM chunks WHERE ocr = 0", [], |r| r.get(0))
            .unwrap();
        assert!(fname.starts_with("[filename match] "), "{fname}");
        assert!(fname.contains("scanned_like"), "{fname}");
    }

    #[test]
    fn ocr_empty_still_indexes_synthetic_filename_chunk() {
        // OCR ran but produced nothing usable (e.g. language not embedded or a
        // blank scan). The file must still be retrievable by filename: a
        // synthetic first chunk carrying the stem is created so it joins the
        // content tier (dense + lexical) instead of relying on the filename
        // fallback tier alone.
        let dir =
            std::env::temp_dir().join(format!("rspdf_indexer_ocr_empty_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pdf = minimal_textless_pdf(&dir);

        let db_path = dir.join("t.db");
        let mut conn = crate::db::connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        ensure_chunks_fts_backfilled(&conn).expect("backfill");

        let mut ed = FakeEmbedder;
        let mut ocr = CountingOcr::empty();
        let oc = index_pdf(&pdf, &mut conn, &mut ed, Some(&mut ocr)).expect("index");
        assert!(oc.indexed);

        assert_eq!(ocr.calls, 1, "OCR fallback must still run");

        // Exactly one synthetic, non-OCR chunk carrying the stem.
        let rows: Vec<(i64, i64, String)> = conn
            .prepare("SELECT ocr, count(*), min(text) FROM chunks GROUP BY ocr")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows.len(), 1, "only the synthetic chunk exists: {rows:?}");
        let (ocr_flag, count, text) = rows[0].clone();
        assert_eq!(ocr_flag, 0, "synthetic chunk is not an OCR chunk");
        assert_eq!(count, 1);
        assert!(
            text.starts_with("[filename match] ") && text.contains("scanned_like"),
            "synthetic chunk text must be the expanded filename: {text}"
        );

        // It is embedded and lexically searchable by stem.
        let emb: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunk_embeddings e JOIN chunks c ON c.rowid = e.chunk_rowid WHERE c.text LIKE '[filename match]%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(emb, 1, "synthetic chunk must be embedded");
        let hit: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?1",
                ["\"scanned_like\""],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(hit, 1, "synthetic chunk must be FTS-searchable by stem");
    }

    #[test]
    fn index_pdf_appends_standalone_filename_chunk() {
        let corpus = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata")
            .join("rerank_corpus");
        let src = corpus.join("solar_pv_systems.pdf");
        if !src.exists() {
            eprintln!("skip: rerank corpus missing (run `python make_testdata.py`)");
            return;
        }

        // Run against a copy so the canonical corpus stays untouched.
        let dir = std::env::temp_dir().join(format!("rspdf_indexer_fname_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pdf = dir.join("solar_pv_systems.pdf");
        std::fs::copy(&src, &pdf).unwrap();

        let db_path = dir.join("t.db");
        let mut conn = crate::db::connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        ensure_chunks_fts_backfilled(&conn).expect("backfill");

        let mut ed = FakeEmbedder;
        let oc = index_pdf(&pdf, &mut conn, &mut ed, None).expect("index");
        assert!(oc.indexed);

        // Exactly one trailing synthetic filename chunk: the first content
        // chunk is untouched (no stem injection), and the last chunk by
        // chunk_idx is the standalone filename chunk with the expanded
        // basename text.
        let first: (i64, String, i64) = conn
            .query_row(
                "SELECT rowid, text, chunk_idx FROM chunks ORDER BY chunk_idx ASC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert!(
            !first.1.starts_with("[filename match]"),
            "content chunk mutated: {}",
            first.1
        );

        let last: (i64, String, i64) = conn
            .query_row(
                "SELECT rowid, text, chunk_idx FROM chunks ORDER BY chunk_idx DESC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(
            last.2, FILENAME_CHUNK_IDX,
            "filename chunk must be the trailing chunk"
        );
        assert!(last.1.starts_with("[filename match] "), "{}", last.1);
        assert!(last.1.contains("solar_pv_systems"), "{}", last.1);
        assert!(last.1.contains("solar pv systems"), "{}", last.1);

        let stems: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks WHERE instr(text, 'solar_pv_systems') > 0",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(stems, 1, "only the filename chunk may carry the stem");

        // The filename chunk is lexically searchable by its normalized token
        // forms (unicode61 splits `solar_pv_systems` into solar/pv/systems).
        for tok in ["solar", "pv", "systems"] {
            let hit: i64 = conn
                .query_row(
                    "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?1 AND rowid = ?2",
                    rusqlite::params![format!("\"{tok}\""), last.0],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(hit, 1, "filename chunk must be FTS-searchable by {tok}");
        }
    }

    #[test]
    fn index_pdf_inserts_fts_rows_and_reindex_refreshes_them() {
        let corpus = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata")
            .join("rerank_corpus");
        let src_a = corpus.join("solar_pv_systems.pdf");
        let src_b = corpus.join("stats_adaptive_trials.pdf");
        if !src_a.exists() || !src_b.exists() {
            eprintln!("skip: rerank corpus missing (run `python make_testdata.py`)");
            return;
        }

        // Run against *copies* so the canonical corpus stays untouched.
        let dir = std::env::temp_dir().join(format!("rspdf_indexer_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pdf = dir.join("doc.pdf");
        std::fs::copy(&src_a, &pdf).unwrap();

        let db_path = dir.join("t.db");
        let mut conn = crate::db::connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        ensure_chunks_fts_backfilled(&conn).expect("backfill");

        let mut ed = FakeEmbedder;
        let oc = index_pdf(&pdf, &mut conn, &mut ed, None).expect("first index");
        assert!(oc.indexed);

        let chunks_count: i64 = conn
            .query_row("SELECT count(*) FROM chunks", [], |r| r.get(0))
            .unwrap();
        let fts_count: i64 = conn
            .query_row("SELECT count(*) FROM chunks_fts", [], |r| r.get(0))
            .unwrap();
        assert!(
            chunks_count > 0,
            "expected the corpus PDF to produce chunks"
        );
        assert_eq!(chunks_count, fts_count, "FTS row count must mirror chunks");

        let files_total: i64 = conn
            .query_row("SELECT count(*) FROM files", [], |r| r.get(0))
            .unwrap();
        let files_fts_total: i64 = conn
            .query_row("SELECT count(*) FROM files_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(files_total, files_fts_total, "files_fts must mirror files");

        let pv_hits: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                ["photovoltaic"],
                |r| r.get(0),
            )
            .unwrap();
        assert!(pv_hits >= 1, "lexical lookup should find 'photovoltaic'");

        // Reindex the same path with different content: old FTS rows must be
        // deleted and replaced (mirror delete + insert).
        std::fs::copy(&src_b, &pdf).unwrap();
        let oc = index_pdf(&pdf, &mut conn, &mut ed, None).expect("reindex");
        assert!(oc.indexed);

        let chunks_after: i64 = conn
            .query_row("SELECT count(*) FROM chunks", [], |r| r.get(0))
            .unwrap();
        let fts_after: i64 = conn
            .query_row("SELECT count(*) FROM chunks_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(
            chunks_after, fts_after,
            "FTS mirror must hold after reindex"
        );

        let files_fts_after: i64 = conn
            .query_row("SELECT count(*) FROM files_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(files_fts_after, 1, "reindex keeps one mirrored file row");
        let fname: String = conn
            .query_row("SELECT name FROM files_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fname, "doc");

        let pv_stale: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                ["photovoltaic"],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(pv_stale, 0, "stale FTS rows must be removed on reindex");

        let adaptive_hits: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                ["adaptive"],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            adaptive_hits >= 1,
            "lexical lookup should find 'adaptive' after reindex"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn index_tree_prunes_deleted_files() {
        let corpus = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata")
            .join("rerank_corpus");
        let src_a = corpus.join("solar_pv_systems.pdf");
        let src_b = corpus.join("stats_adaptive_trials.pdf");
        if !src_a.exists() || !src_b.exists() {
            eprintln!("skip: rerank corpus missing (run `python make_testdata.py`)");
            return;
        }

        let dir =
            std::env::temp_dir().join(format!("rspdf_indexer_tree_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let root = dir.join("root");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::copy(&src_a, root.join("a.pdf")).unwrap();
        std::fs::copy(&src_b, root.join("b.pdf")).unwrap();
        let db_path = dir.join("t.db");

        let mut ed = FakeEmbedder;
        let stats1 = index_tree(&root, &db_path, None, None, None, &mut ed).expect("first walk");
        assert_eq!(stats1.scanned, 2);

        // Delete a.pdf and walk again: its rows must be pruned everywhere.
        std::fs::remove_file(root.join("a.pdf")).unwrap();
        let stats2 = index_tree(&root, &db_path, None, None, None, &mut ed).expect("second walk");
        assert_eq!(stats2.scanned, 1);

        let conn = crate::db::connect(&db_path).expect("reconnect");
        let files: Vec<String> = conn
            .prepare("SELECT path FROM files ORDER BY path")
            .unwrap()
            .query_map([], |r| r.get::<_, String>(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            files.len(),
            1,
            "only the surviving file stays tracked: {files:?}"
        );
        assert!(files[0].ends_with("b.pdf"));

        let counts: (i64, i64, i64, i64) = conn
            .query_row(
                "SELECT (SELECT count(*) FROM chunks),
                        (SELECT count(*) FROM chunks_fts),
                        (SELECT count(*) FROM chunk_embeddings),
                        (SELECT count(*) FROM files_fts)",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap();
        assert_eq!(counts.0, counts.1, "FTS mirror must hold after prune");
        assert_eq!(
            counts.0, counts.2,
            "embedding rows must mirror chunks after prune"
        );
        // files_fts mirrors the files table (one row per tracked file), not the
        // chunks table — which now also holds the standalone filename chunk.
        let fcount: i64 = conn
            .query_row("SELECT count(*) FROM files", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fcount, counts.3, "files_fts must mirror files after prune");
        assert!(counts.0 > 0, "surviving file must still have chunks");

        let pv_hits: i64 = conn
            .query_row(
                "SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?",
                ["photovoltaic"],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(pv_hits, 0, "pruned file's lexical rows must be gone");
        drop(conn);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Hand-written single-page PDF whose content stream carries a *short*
    /// line of native text (≈45 chars, well below MIN_CHUNK_CHARS per chunk),
    /// so the normal text pass yields zero chunks and the mini-chunk fallback
    /// must engage instead of OCR.
    fn minimal_tiny_text_pdf(dir: &std::path::Path) -> std::path::PathBuf {
        let sample = "Short native text for an ID card.";
        let mut buf = String::new();
        let mut offsets = Vec::new();
        offsets.push(buf.len());
        buf.push_str("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        offsets.push(buf.len());
        buf.push_str("2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
        offsets.push(buf.len());
        buf.push_str("3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> /Contents 4 0 R >>\nendobj\n");
        let stream = format!("BT /F1 12 Tf 72 720 Td ({sample}) Tj ET");
        offsets.push(buf.len());
        buf.push_str(&format!(
            "4 0 obj\n<< /Length {} >>\nstream\n{stream}\nendstream\nendobj\n",
            stream.len()
        ));
        let xref_pos = buf.len();
        buf.push_str(&format!(
            "xref\n0 {}\n0000000000 65535 f \n",
            offsets.len() + 1
        ));
        for off in &offsets {
            buf.push_str(&format!("{off:010} 00000 n \n"));
        }
        buf.push_str(&format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
            offsets.len() + 1
        ));
        let path = dir.join("tiny_identity.pdf");
        std::fs::write(&path, buf).unwrap();
        path
    }

    /// A tiny textual PDF (short native text below MIN_CHUNK_CHARS per chunk)
    /// must index via the mini-chunk pass and must NOT trigger OCR, and the
    /// returned outcome must report the per-tier chunk counts.
    #[test]
    fn tiny_text_layer_uses_minichunks_not_ocr() {
        let dir = std::env::temp_dir().join(format!("rspdf_indexer_mchunk_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pdf = minimal_tiny_text_pdf(&dir);

        let db_path = dir.join("t.db");
        let mut conn = crate::db::connect(&db_path).expect("connect");
        setup_schema(&conn).expect("setup_schema");
        ensure_chunks_fts_backfilled(&conn).expect("backfill");

        let mut ed = FakeEmbedder;
        let mut ocr = CountingOcr::new();
        let oc = index_pdf(&pdf, &mut conn, &mut ed, Some(&mut ocr)).expect("index");
        assert!(oc.indexed);
        assert_eq!(ocr.calls, 0, "mini-chunk pass must preempt OCR");
        assert_eq!(
            oc.normal_chunks, 0,
            "short text must not produce normal chunks"
        );
        assert!(oc.mchunks > 0, "short native text must become mini-chunks");
        assert_eq!(oc.ocr_chunks, 0);
        assert!(oc.normal_fired, "text pass must be marked fired");
        assert!(oc.mini_fired, "mini-chunk pass must be marked fired");
        assert!(!oc.ocr_fired, "OCR must be marked not-fired");

        let m_rows: i64 = conn
            .query_row("SELECT count(*) FROM chunks WHERE mchunk = 1", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert!(m_rows > 0, "mini-chunks must be flagged in the DB");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The walk's progress callback must receive per-file chunk-tier counts
    /// (normal chunks, mini-chunks, OCR chunks) in every progress line.
    #[test]
    fn progress_lines_report_per_file_chunk_counts() {
        let corpus = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("testdata")
            .join("rerank_corpus");
        let src = corpus.join("solar_pv_systems.pdf");
        if !src.exists() {
            eprintln!("skip: rerank corpus missing (run `python make_testdata.py`)");
            return;
        }
        let dir = std::env::temp_dir().join(format!("rspdf_indexer_prog_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let root = dir.join("root");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::copy(&src, root.join("doc.pdf")).unwrap();

        let db_path = dir.join("t.db");
        let mut ed = FakeEmbedder;
        let lines = std::rc::Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
        let lines_capture = lines.clone();
        let stats = index_tree(
            &root,
            &db_path,
            None,
            Some(&move |i, u, f, s, n, m, o, line| {
                lines_capture
                    .borrow_mut()
                    .push(format!("{i} {u} {f} {s} {n} {m} {o} {line}"));
            }),
            None,
            &mut ed,
        )
        .expect("walk");
        assert!(stats.indexed >= 1, "corpus PDF must index");
        let got = lines.borrow();
        assert!(!got.is_empty(), "expected progress lines, got {got:?}");
        // Every progress line must carry the per-strategy report with tokens
        // for chunk/mchunk/ocr (count, "-" when never fired, or "0" when fired
        // with no chunks).
        assert!(
            got.iter()
                .filter(|l| !l.contains("token embeddings backfilled"))
                .all(|l| l.contains("chunk ") && l.contains("mchunk ") && l.contains("ocr ")),
            "progress lines must carry per-strategy tokens: {got:?}"
        );
        // The token-embedding backfill (runs at the end of indexing) must be
        // reported as its own progress line.
        assert!(
            got.iter()
                .any(|l| l.contains("token embeddings backfilled")),
            "expected token backfill progress line, got {got:?}"
        );
        let ok = got
            .iter()
            .find(|l| l.contains("doc.pdf") && l.contains(" ok "))
            .expect("an ok line for doc.pdf must exist");
        let chunk_tok = ok
            .split("chunk ")
            .nth(1)
            .and_then(|s| s.split(' ').next())
            .expect("chunk token");
        let n: usize = chunk_tok.parse().expect("chunk token must be a number");
        assert!(n > 0, "corpus PDF must yield normal chunks: {ok}");
        assert!(
            ok.contains("ocr -"),
            "OCR disabled ⇒ ocr token must be '-': {ok}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Token rules for [`FileIndexOutcome::strategy_report`]: count when
    /// fired, "0" when fired with no chunks, "-" when never fired.
    #[test]
    fn strategy_report_token_rules() {
        let fired_with_counts = FileIndexOutcome {
            indexed: true,
            normal_chunks: 3,
            mchunks: 0,
            ocr_chunks: 0,
            normal_fired: true,
            mini_fired: true,
            ocr_fired: false,
        };
        assert_eq!(
            fired_with_counts.strategy_report(),
            "chunk 3 mchunk 0 ocr -"
        );

        let nothing_fired = FileIndexOutcome::default();
        assert_eq!(nothing_fired.strategy_report(), "chunk - mchunk - ocr -");

        let ocr_only_empty = FileIndexOutcome {
            ocr_chunks: 5,
            ocr_fired: true,
            ..Default::default()
        };
        assert_eq!(ocr_only_empty.strategy_report(), "chunk - mchunk - ocr 5");

        let normal_fired_below_floor = FileIndexOutcome {
            normal_fired: true,
            ..Default::default()
        };
        assert_eq!(
            normal_fired_below_floor.strategy_report(),
            "chunk 0 mchunk - ocr -"
        );
    }
}
