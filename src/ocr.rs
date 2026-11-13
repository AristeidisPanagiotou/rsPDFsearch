//! OCR fallback for scanned / text-sparse PDF pages (ocr_spec.md).
//!
//! Trigger: a page whose text layer is shorter than [`MIN_TEXT_CHARS_PER_PAGE`]
//! is treated as image-only and routed through the OCR pipeline. The heavy
//! machinery ([`TesseractOcr`]) is constructed only while an indexing run is
//! active — the caller owns a scoped session and must drop it before reporting
//! the run done. Search paths never construct it, so OCR state (Tesseract
//! native engines, the pdfium DLL binding) cannot leak into query handling.
//!
//! Per sparse page: pdfium renders the page at [`DEFAULT_OCR_DPI`] (150) into
//! a grayscale buffer, which is fed to Tesseract as a raw 1-byte-per-pixel
//! image. Language routing uses Tesseract's OSD (orientation + script
//! detection) on the first candidate page, falling back to a filename
//! heuristic, then to English. Cleanup follows spec §9; the run stops early
//! at MAX_OCR_CHARS total (spec §3) and samples at most max_pages pages.

use std::path::Path;

use anyhow::Context;
use pdfium_render::prelude::*;
use tesseract_rs::TesseractAPI;

/// Sparse-page threshold (spec §3): a page with fewer characters of text
/// layer is considered image-only.
pub const MIN_TEXT_CHARS_PER_PAGE: usize = 30;
/// Hard per-file cap on OCR'd pages (spec §3).
pub const MAX_OCR_PAGES: usize = 8;
/// Stop OCRing a file once this many characters have accumulated (spec §3).
pub const MAX_OCR_CHARS: usize = 3000;
/// Default render DPI (spec §4).
pub const DEFAULT_OCR_DPI: u32 = 150;
/// A page whose OCR result is shorter than this is treated as empty (spec
/// §12) and contributes no chunks.
const MIN_OCR_PAGE_CHARS: usize = 20;
/// If a first-pass result is shorter than this, retry the page once at a
/// higher DPI (spec §8) before deciding it is empty.
const RETRY_MIN_CHARS: usize = 50;
const RETRY_DPI: u32 = 220;

/// `(1-based page number, cleaned OCR text)` for one page.
pub type OcrPageText = (u32, String);

/// OCR operating mode (`--ocr auto|off|force`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OcrMode {
    /// OCR only sparse pages (default).
    #[default]
    Auto,
    /// Never OCR.
    Off,
    /// OCR every page (even pages with a text layer).
    Force,
}

/// Session configuration for an indexing run.
#[derive(Debug, Clone, Copy)]
pub struct OcrConfig {
    pub mode: OcrMode,
    pub max_pages: usize,
    pub dpi: u32,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            mode: OcrMode::Auto,
            max_pages: MAX_OCR_PAGES,
            dpi: DEFAULT_OCR_DPI,
        }
    }
}

/// Aggregated OCR counters for one indexing run (folded into [`IndexStats`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct OcrStats {
    /// Pages successfully OCR'd (≥ MIN_OCR_PAGE_CHARS after cleanup).
    pub pages: usize,
    /// Total characters kept after cleanup.
    pub chars: usize,
}

/// The minimal OCR interface consumed by the indexer. Mirrors the
/// [`crate::encoder::Embedder`] dependency-injection pattern so tests drive
/// the pipeline with a fake.
pub trait OcrEngine {
    /// OCR the pages of `path` that need it, returning cleaned per-page text.
    ///
    /// `text_pages` lists (1-based page number, extracted text layer) for
    /// pages that yielded any text; `page_count` is the document's total page
    /// count. Implementations must tolerate per-page failures by skipping the
    /// page; a run-level failure may bubble up as an `Err`.
    fn ocr_pages(
        &mut self,
        path: &Path,
        text_pages: &[(u32, String)],
        page_count: u32,
    ) -> anyhow::Result<Vec<OcrPageText>>;

    /// Counter snapshot; the indexer folds this into run stats.
    fn stats(&self) -> OcrStats {
        OcrStats::default()
    }
}

/// Decide which pages OCR applies to, per mode.
pub fn classify_pages(text_pages: &[(u32, String)], page_count: u32, mode: OcrMode) -> Vec<u32> {
    match mode {
        OcrMode::Off => Vec::new(),
        OcrMode::Force => (1..=page_count).collect(),
        OcrMode::Auto => {
            let mut len: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            for (page_no, text) in text_pages {
                len.insert(*page_no, text.chars().count());
            }
            (1..=page_count)
                .filter(|page_no| len.get(page_no).copied().unwrap_or(0) < MIN_TEXT_CHARS_PER_PAGE)
                .collect()
        }
    }
}

/// Deterministic, evenly spaced sampling if `pages` exceeds `max` (spec §3).
pub fn sample_pages(pages: &[u32], max: usize) -> Vec<u32> {
    let n = pages.len();
    if n == 0 || max == 0 {
        return Vec::new();
    }
    if n <= max {
        return pages.to_vec();
    }
    let step = n.div_ceil(max);
    (0..n).step_by(step).take(max).map(|i| pages[i]).collect()
}

/// Is `c` a Greek letter (any Unicode Greek block).
pub fn is_greek_char(c: char) -> bool {
    matches!(c, '\u{0370}'..='\u{03FF}' | '\u{1F00}'..='\u{1FFF}')
}

/// Clean a raw Tesseract result per spec §9: normalize newlines, collapse
/// whitespace runs, drop junk lines (too short or majority non-alphanumeric).
pub fn clean_ocr_text(raw: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for line in raw.split('\n') {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        // Too-short lines (fewer than 6 chars) are OCR noise: stray
        // page numbers, single jagged fragments, etc.
        let n = line.chars().count();
        if n < 6 {
            continue;
        }
        let alnum = line.chars().filter(|c| c.is_alphanumeric()).count();
        if alnum == 0 || n - alnum > alnum {
            continue; // majority punctuation / layout junk
        }
        out.push(line.split_whitespace().collect::<Vec<_>>().join(" "));
    }
    out.join("\n")
}
/// Parse Tesseract OSD output for its `Script:` line ("Greek", "Latin", …).
fn osd_script(text: &str) -> Option<String> {
    for line in text.lines() {
        let line = line.trim();
        // Match "Script:" case-insensitively but return the script name with
        // its original capitalization ("Greek", not "greek"). All slicing is
        // char-based: OSD lines may begin with non-ASCII script text, so byte
        // slicing could panic inside a multi-byte character.
        let prefix: String = line.chars().take(7).collect();
        if prefix.eq_ignore_ascii_case("script:") {
            let script: String = line.chars().skip(7).collect();
            let script = script.trim();
            if !script.is_empty() {
                return Some(script.to_string());
            }
        }
    }
    None
}

/// Normalize a script name to an embedded traineddata language.
fn canonical_lang(name: &str) -> Option<&'static str> {
    match name.to_lowercase().as_str() {
        "ell" | "greek" => Some("ell"),
        "latin" => Some("Latin"),
        "eng" | "english" => Some("eng"),
        _ => None,
    }
}

/// Route the dominant language for a document: OSD script first, then a
/// filename heuristic, then English.
fn route_language(path: &Path, osd: Option<&str>) -> &'static str {
    if let Some(osd) = osd
        && let Some(script) = osd_script(osd)
        && let Some(lang) = canonical_lang(&script)
    {
        return lang;
    }
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if stem.chars().any(is_greek_char) {
        "ell"
    } else {
        "eng"
    }
}

/// Real OCR backend: pdfium rasterization + embedded Tesseract.
///
/// Construction requires `pdfium.dll` next to the executable (or in the
/// working directory); `try_new` fails softly so callers can run without OCR.
pub struct TesseractOcr {
    config: OcrConfig,
    pdfium: Pdfium,
    /// Per-language Tesseract engines, created lazily (one per language used).
    apis: std::collections::HashMap<String, TesseractAPI>,
    /// OSD engine for script routing, created lazily.
    osd_api: Option<TesseractAPI>,
    stats: OcrStats,
}

impl TesseractOcr {
    pub fn try_new(config: OcrConfig) -> anyhow::Result<Self> {
        let pdfium = bind_pdfium()?;
        // Sanity-check the languages routing can pick (see route_language).
        // The upstream tesseract-rs default embeds only eng,tur; the project's
        // .cargo/config.toml sets TESSERACT_EMBED_LANGUAGES=ell,eng,osd.
        // Warn loudly here instead of silently skipping every routed page.
        let avail = tesseract_rs::embedded_languages();
        for need in ["eng", "ell"] {
            if !avail.contains(&need) {
                eprintln!(
                    "warning: OCR language '{need}' is not embedded; scanned pages routed to it will be skipped (rebuild with TESSERACT_EMBED_LANGUAGES=ell,eng,osd)"
                );
            }
        }
        Ok(Self {
            config,
            pdfium,
            apis: std::collections::HashMap::new(),
            osd_api: None,
            stats: OcrStats::default(),
        })
    }
}

pub(crate) fn bind_pdfium() -> anyhow::Result<Pdfium> {
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("pdfium.dll"));
    }
    candidates.push(std::path::PathBuf::from("pdfium.dll"));
    for candidate in &candidates {
        if candidate.exists()
            && let Ok(bindings) = Pdfium::bind_to_library(candidate)
        {
            return Ok(Pdfium::new(bindings));
        }
    }
    anyhow::bail!(
        "pdfium.dll not found (searched: {}) — OCR unavailable; rerun without OCR or place the DLL next to the executable",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn render_gray(doc: &PdfDocument, page_idx: u32, dpi: u32) -> anyhow::Result<(Vec<u8>, u32, u32)> {
    let page = doc
        .pages()
        .get(page_idx as i32)
        .with_context(|| format!("pdfium page {page_idx} out of range"))?;
    let width_pts = page.width().value;
    let height_pts = page.height().value;
    let target_w = ((width_pts * dpi as f32) / 72.0).round() as i32;
    let target_h = ((height_pts * dpi as f32) / 72.0).round() as i32;
    let render = PdfRenderConfig::new()
        .set_target_width(target_w)
        .set_maximum_height(target_h);
    let bitmap = page
        .render_with_config(&render)
        .with_context(|| format!("rendering page {} at {dpi} dpi", page_idx + 1))?;
    let img = bitmap
        .as_image()
        .with_context(|| "converting rendered page to image")?;
    let gray = img.to_luma8();
    let (w, h) = gray.dimensions();
    let buf = gray.into_raw();
    Ok((buf, w, h))
}

fn ocr_page_gray(
    doc: &PdfDocument,
    page_idx: u32,
    lang: &str,
    dpi: u32,
    apis: &mut std::collections::HashMap<String, TesseractAPI>,
) -> anyhow::Result<String> {
    let (buf, w, h) = render_gray(doc, page_idx, dpi)?;
    let api = api_for(apis, lang)?;
    api.set_image(&buf, w as i32, h as i32, 1, w as i32)
        .with_context(|| "feeding page to Tesseract")?;
    api.get_utf8_text()
        .with_context(|| "Tesseract recognition failed")
}

fn detect_script(
    doc: &PdfDocument,
    page_idx: u32,
    dpi: u32,
    osd_api: &mut Option<TesseractAPI>,
) -> Option<String> {
    let (buf, w, h) = render_gray(doc, page_idx, dpi).ok()?;
    if osd_api.is_none() {
        let api = TesseractAPI::new();
        api.init_embedded("osd").ok()?;
        *osd_api = Some(api);
    }
    let api = osd_api.as_mut()?;
    api.set_image(&buf, w as i32, h as i32, 1, w as i32).ok()?;
    let text = api.get_utf8_text().ok()?;
    osd_script(&text)
}

fn api_for<'a>(
    apis: &'a mut std::collections::HashMap<String, TesseractAPI>,
    lang: &str,
) -> anyhow::Result<&'a mut TesseractAPI> {
    let key = lang.to_string();
    if !apis.contains_key(&key) {
        if !tesseract_rs::embedded_languages().contains(&lang) {
            anyhow::bail!("language {lang} not embedded in this build");
        }
        let api = TesseractAPI::new();
        api.init_embedded(lang)
            .with_context(|| format!("initializing Tesseract language {lang}"))?;
        apis.insert(key.clone(), api);
    }
    Ok(apis.get_mut(&key).expect("just inserted"))
}

impl OcrEngine for TesseractOcr {
    fn ocr_pages(
        &mut self,
        path: &Path,
        text_pages: &[(u32, String)],
        page_count: u32,
    ) -> anyhow::Result<Vec<OcrPageText>> {
        let Self {
            pdfium,
            apis,
            osd_api,
            stats,
            config,
        } = self;

        let targets = sample_pages(
            &classify_pages(text_pages, page_count, config.mode),
            config.max_pages,
        );
        if targets.is_empty() {
            return Ok(Vec::new());
        }

        let doc = pdfium
            .load_pdf_from_file(path, None)
            .with_context(|| format!("loading {} for OCR", path.display()))?;

        // Route the dominant script via OSD on the first candidate page.
        let osd = detect_script(&doc, targets[0] - 1, config.dpi, osd_api);
        let lang = route_language(path, osd.as_deref());

        let mut out: Vec<OcrPageText> = Vec::new();
        let mut total: usize = 0;
        for page_no in targets {
            if total >= MAX_OCR_CHARS {
                break;
            }
            let idx = page_no - 1;
            let mut text = match ocr_page_gray(&doc, idx, lang, config.dpi, apis) {
                Ok(t) => t,
                Err(_) => continue, // skip unreadable page, keep going
            };
            if text.chars().count() < RETRY_MIN_CHARS
                && config.dpi < RETRY_DPI
                && let Ok(t2) = ocr_page_gray(&doc, idx, lang, RETRY_DPI, apis)
            {
                text = t2;
            }
            let cleaned = clean_ocr_text(&text);
            if cleaned.chars().count() < MIN_OCR_PAGE_CHARS {
                continue; // nothing useful (spec §12)
            }
            let n = cleaned.chars().count();
            total += n;
            stats.pages += 1;
            stats.chars += n;
            out.push((page_no, cleaned));
        }
        Ok(out)
    }

    fn stats(&self) -> OcrStats {
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_classifies_sparse_pages() {
        let text = vec![
            (1u32, "x".repeat(40)),
            (2, "short".to_string()),
            (4, "y".repeat(100)),
        ];
        let sparse = classify_pages(&text, 5, OcrMode::Auto);
        assert_eq!(sparse, vec![2, 3, 5]); // page 2 too short; 3,5 have no text
    }

    #[test]
    fn force_classifies_all_pages() {
        let text = vec![(1u32, "x".repeat(100))];
        let force = classify_pages(&text, 4, OcrMode::Force);
        assert_eq!(force, vec![1, 2, 3, 4]);
        assert!(classify_pages(&text, 4, OcrMode::Off).is_empty());
    }

    #[test]
    fn sampling_is_even_and_bounded() {
        let pages: Vec<u32> = (1..=40).collect();
        let sampled = sample_pages(&pages, 8);
        assert_eq!(sampled.len(), 8);
        assert_eq!(sampled[0], 1);
        assert!(
            sampled.windows(2).all(|w| w[1] > w[0]),
            "sample must be ascending and unique"
        );
        // Under the cap, all pages are returned.
        assert_eq!(sample_pages(&pages[..3], 8), vec![1, 2, 3]);
        assert!(sample_pages(&pages, 0).is_empty());
    }

    #[test]
    fn osd_script_survives_greek_prefixed_lines() {
        // OSD output lines can start with non-ASCII script text before any
        // "Script:" line; byte-slicing would panic inside a multi-byte char.
        let text = "Ταυτότητα συμπλήρωση\nScript: Greek\nOrientation: 0";
        assert_eq!(osd_script(text).as_deref(), Some("Greek"));
        // No script line at all.
        assert_eq!(osd_script("αβγδεζηθικλ").as_deref(), None);
        // Case-insensitive prefix match, original capitalization preserved.
        assert_eq!(osd_script("script: latin").as_deref(), Some("latin"));
    }

    #[test]
    fn cleanup_drops_junk_and_collapses_whitespace() {
        let raw =
            "  Hello   World  \n!!##$$\n\nShort\na longer line with  spaces  here\n1234567890";
        let cleaned = clean_ocr_text(raw);
        assert_eq!(
            cleaned,
            "Hello World\na longer line with spaces here\n1234567890"
        );
    }

    #[test]
    fn osd_script_parses_script_line() {
        let osd = "Page rotation: 0\nOrientation: 0\nOrientation confidence: 0.66\nScript: Greek\nScript confidence: 4.49";
        assert_eq!(osd_script(osd).as_deref(), Some("Greek"));
        assert!(osd_script("no lines here").is_none());
    }

    #[test]
    fn routing_prefers_osd_then_filename() {
        assert_eq!(
            route_language(Path::new("foo.pdf"), Some("Script: Greek")),
            "ell"
        );
        assert_eq!(
            route_language(Path::new("foo.pdf"), Some("Script: Latin")),
            "Latin"
        );
        assert_eq!(
            route_language(Path::new("foo.pdf"), Some("Script: Cyrillic")),
            "eng"
        );
        assert_eq!(route_language(Path::new("ελληνικά.pdf"), None), "ell");
        assert_eq!(route_language(Path::new("report.pdf"), None), "eng");
    }

    #[test]
    fn canonical_lang_maps_aliases() {
        assert_eq!(canonical_lang("Greek"), Some("ell"));
        assert_eq!(canonical_lang("latin"), Some("Latin"));
        assert_eq!(canonical_lang("English"), Some("eng"));
        assert_eq!(canonical_lang("Cyrillic"), None);
    }

    #[test]
    fn greek_range_covers_all_blocks() {
        assert!(is_greek_char('Ά'));
        assert!(is_greek_char('α'));
        assert!(is_greek_char('ᾶ'));
        assert!(!is_greek_char('A'));
        assert!(!is_greek_char(' '));
    }
}
