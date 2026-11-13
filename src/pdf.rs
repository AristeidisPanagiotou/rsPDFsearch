//! PDF text extraction mirroring the Python reference's `extract_pdf`.
//!
//! Python uses PyMuPDF `page.get_text("blocks")` and keeps only text blocks
//! (`block_type == 0`) whose vertical extent lies inside the page after
//! stripping the top/bottom `HEADER_FOOTER_PCT` strips. Blocks are then joined
//! with blank lines (`"\n\n"`). Here we use pdf_oxide lines and cluster them
//! into blocks by vertical gap, which closely reproduces the same output.

use std::path::Path;

use anyhow::Context;

pub const HEADER_FOOTER_PCT: f32 = 0.07;

#[derive(Debug, Clone)]
pub struct PageText {
    pub page_no: u32,
    pub text: String,
}

/// A text block cluster: text plus its vertical extent.
/// `y0`/`y1` are in PDF user space (y-up): y0 is the visual bottom edge
/// (smaller coordinate), y1 the visual top edge.
#[derive(Debug, Clone)]
struct Block {
    text: String,
    y0: f32,
    y1: f32,
}

/// Cluster lines into blocks. A new block starts when the vertical gap from
/// the previous line's top edge to this line's bottom edge exceeds roughly one
/// line height (i.e. a blank line). Lines are visited top-to-bottom (largest
/// midpoint y first, matching PyMuPDF's y-down reading order).
fn cluster_lines_into_blocks(lines: Vec<pdf_oxide::layout::TextLine>) -> Vec<Block> {
    let lines: Vec<_> = lines
        .into_iter()
        .filter(|l| !l.text.trim().is_empty())
        .collect();

    // Reading order: top-to-bottom (descending midpoint y in PDF user space),
    // then left-to-right within the same row.
    // pdf_oxide can report NaN/inf bboxes (e.g. malformed content streams).
    // Build an explicit total-order key (monotonic f32 -> i32 map + original
    // index tiebreak) so `sort_by` can never observe a comparator that
    // violates a total order (Rust panics otherwise).
    fn ord_f32(v: f32) -> i32 {
        if v.is_nan() {
            return i32::MIN;
        }
        let b = v.to_bits();
        if v.is_sign_negative() {
            -(b as i32)
        } else {
            b as i32
        }
    }
    let mid_y = |l: &pdf_oxide::layout::TextLine| -> f32 {
        l.bbox.top().min(l.bbox.bottom())
            + (l.bbox.top().max(l.bbox.bottom()) - l.bbox.top().min(l.bbox.bottom())) / 2.0
    };
    let mut keyed: Vec<(i32, i32, usize, pdf_oxide::layout::TextLine)> = lines
        .into_iter()
        .enumerate()
        .map(|(ix, l)| {
            let ym = mid_y(&l);
            let xm = l.bbox.left();
            (ord_f32(ym), ord_f32(xm), ix, l)
        })
        .collect();
    // Top-to-bottom (descending midpoint y), then left-to-right (ascending x).
    keyed.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let lines: Vec<pdf_oxide::layout::TextLine> = keyed.into_iter().map(|t| t.3).collect();

    let mut blocks: Vec<Block> = Vec::new();
    for line in lines {
        let y0 = line.bbox.top().min(line.bbox.bottom());
        let y1 = line.bbox.top().max(line.bbox.bottom());
        let h = (y1 - y0).max(1.0);
        let text = line.text.trim().to_string();
        if text.is_empty() {
            continue;
        }
        if let Some(last) = blocks.last_mut() {
            let gap = y0 - last.y1;
            // A gap larger than one line height starts a new block.
            if gap > h * 1.5 {
                blocks.push(Block { text, y0, y1 });
            } else {
                last.text.push(' ');
                last.text.push_str(&text);
                last.y0 = last.y0.min(y0);
                last.y1 = last.y1.max(y1);
            }
        } else {
            blocks.push(Block { text, y0, y1 });
        }
    }
    blocks
}

/// Extract native text via pdfium for the given pages, opening the document
/// once. Used by the indexer's mini-chunk fallback tier: when pdf_oxide
/// produced no usable chunks, this recovers text that pdf_oxide's glyph
/// mapping cannot (missing ToUnicode, unembedded subset fonts, exotic CMaps)
/// before OCR is considered. Returns only pages with non-empty trimmed text.
pub(crate) fn pdfium_pages_text(
    path: &Path,
    page_nos: impl IntoIterator<Item = u32>,
) -> Vec<(u32, String)> {
    let Ok(pdfium) = crate::ocr::bind_pdfium() else {
        return Vec::new();
    };
    let Ok(doc) = pdfium.load_pdf_from_file(path, None) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for page_no in page_nos {
        let Ok(page) = doc.pages().get(page_no as i32) else {
            continue;
        };
        let Ok(text) = page.text() else {
            continue;
        };
        let text = text.to_string();
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            out.push((page_no, trimmed.to_string()));
        }
    }
    out
}

/// Extract per-page text exactly like the Python `extract_pdf`. Returns the
/// extracted pages plus the document's total page count (needed by the OCR
/// fallback to know which pages are image-only).
pub fn extract_pdf(path: &Path) -> anyhow::Result<(Vec<PageText>, u32)> {
    let doc = pdf_oxide::PdfDocument::open(path)
        .with_context(|| format!("opening PDF {}", path.display()))?;
    let page_count = doc.page_count().with_context(|| "reading page count")?;

    let mut out = Vec::new();
    for idx in 0..page_count {
        // Page height from the media box; fall back to a sane default.
        let ph = match doc.get_page_media_box(idx) {
            Ok((_, y0, _, y1)) => (y1 - y0).abs().max(1.0),
            Err(_) => 792.0,
        };

        let raw_lines = doc.extract_text_lines(idx).unwrap_or_default();
        if raw_lines.is_empty() {
            // Layout-aware line extraction found nothing. Before declaring the
            // page unreadable (which would route it to the expensive OCR
            // fallback), try the plain-text pipeline: it is more tolerant of
            // PDFs whose fonts/streams defeat line clustering (subset fonts,
            // unusual encodings, single-line layouts).
            // pdf_oxide is the primary extractor; pdfium text extraction is
            // deliberately *not* consulted here — the indexer may use it in
            // the mini-chunk fallback pass instead.
            if let Ok(t) = doc.extract_text(idx) {
                let t = t.trim().to_string();
                if !t.is_empty() {
                    out.push(PageText {
                        page_no: idx as u32 + 1,
                        text: t,
                    });
                }
            }
            continue;
        }

        // Header/footer strip at the *line* level (B3 note above): dense
        // full-page documents (contracts, admission forms) cluster into a
        // single block spanning both strips, so filtering band lines first
        // preserves the body while still dropping running headers/footers.
        let body_top = ph * (1.0 - HEADER_FOOTER_PCT);
        let body_bottom = ph * HEADER_FOOTER_PCT;
        let total = raw_lines.len();
        let mut lines: Vec<_> = raw_lines
            .iter()
            .filter(|l| {
                // Drop lines whose bbox touches either band: the same rule the
                // block-level strip used, applied per line so dense full-page
                // bodies whose merged block spans both bands still survive.
                let y0 = l.bbox.top().min(l.bbox.bottom());
                let y1 = l.bbox.top().max(l.bbox.bottom());
                y0 >= body_bottom && y1 <= body_top
            })
            .cloned()
            .collect();
        // Safety net: if the strip would remove nearly every line (rotated /
        // non-standard mediabox coordinates), keep them all rather than
        // emitting an empty page that falls through to OCR.
        if total > 0 && (total - lines.len()) * 100 > total * 95 {
            lines = raw_lines;
        }
        let blocks = cluster_lines_into_blocks(lines);

        let mut parts: Vec<String> = Vec::new();
        for b in &blocks {
            // b.y0 = visual bottom edge, b.y1 = visual top edge (PDF y-up).
            if b.y1 > ph * (1.0 - HEADER_FOOTER_PCT) {
                continue; // header strip
            }
            if b.y0 < ph * HEADER_FOOTER_PCT {
                continue; // footer strip
            }
            if !b.text.is_empty() {
                parts.push(b.text.clone());
            }
        }

        if !parts.is_empty() {
            out.push(PageText {
                page_no: idx as u32 + 1,
                text: parts.join("\n\n"),
            });
        }
    }
    Ok((out, page_count as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "diagnostic: dump extraction stats for the acceptance corpus"]
    fn debug_extract_corpus() {
        let dir = std::path::Path::new(
            r"C:\Users\Aris_\Downloads\cline-demo\Projects\rsPDFsearch\target\accept_corpus",
        );
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if !p.to_string_lossy().to_lowercase().ends_with(".pdf") {
                continue;
            }
            match extract_pdf(&p) {
                Ok((pages, _page_count)) => eprintln!(
                    "{} => {} pages, total chars {}",
                    p.display(),
                    pages.len(),
                    pages.iter().map(|x| x.text.chars().count()).sum::<usize>()
                ),
                Err(e) => eprintln!("ERR {}: {e:#}", p.display()),
            }
        }
    }

    #[test]
    fn dense_full_page_bureau_pdfs_survive_header_footer_strip() {
        // Regression: these two Bureau PDFs (dense full-page text: contract,
        // admission form) previously clustered into a single block spanning
        // both header/footer strips, so every page was dropped and the files
        // fell through to OCR despite having a normal text layer.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/Bureau");
        for name in ["PANAGIOTOU_contrat_doctoral.pdf", "DOSSIER-DADMISSION.pdf"] {
            let p = dir.join(name);
            if !p.exists() {
                continue; // corpus not present in this checkout
            }
            let (pages, _) = extract_pdf(&p)
                .unwrap_or_else(|e| panic!("extract_pdf({}) failed: {e:#}", p.display()));
            assert!(!pages.is_empty(), "{name}: expected native text pages");
            let chars: usize = pages.iter().map(|pt| pt.text.chars().count()).sum();
            assert!(
                chars > 2000,
                "{name}: expected substantial text, got {chars} chars"
            );
        }
    }

    #[test]
    fn pdfium_mchunk_fallback_recovers_bureau_text() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/Bureau");
        if crate::ocr::bind_pdfium().is_err() {
            eprintln!("pdfium.dll unavailable; skipping pdfium recovery test");
            return;
        }
        for name in ["PANAGIOTOU_contrat_doctoral.pdf", "DOSSIER-DADMISSION.pdf"] {
            let p = dir.join(name);
            if !p.exists() {
                continue;
            }
            let recovered = pdfium_pages_text(&p, 1..=10);
            let chars: usize = recovered.iter().map(|(_, t)| t.chars().count()).sum();
            assert!(chars > 2000, "{name}: pdfium recovery too small: {chars}");
        }
    }
}
