//! Temporary diagnostic probe: per-page pdf_oxide vs pdfium extraction stats.
//!
//! Usage: `cargo run --example pdf_text_probe -- <file.pdf> [more.pdf ...]`
//!
//! For each PDF it prints, per page:
//!   - pdf_oxide `extract_text_lines` count / char count, and `extract_text` char count,
//!   - the blocks our clustering would produce (vertical extent as % of page height)
//!     and how many would survive the header/footer strip (mirrors `src/pdf.rs`),
//!   - pdf_oxide structured extraction warnings (font/CMap/structure fallbacks),
//!   - pdfium text char count (when pdfium.dll can be bound).

use pdf_oxide::PdfDocument;
use pdfium_render::prelude::*;

const HEADER_FOOTER_PCT: f32 = 0.07;

#[derive(Debug)]
struct Block {
    text: String,
    y0: f32,
    y1: f32,
    span_pct: f32,
}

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

fn mid_y(l: &pdf_oxide::layout::TextLine) -> f32 {
    l.bbox.top().min(l.bbox.bottom())
        + (l.bbox.top().max(l.bbox.bottom()) - l.bbox.top().min(l.bbox.bottom())) / 2.0
}

/// Mirrors `cluster_lines_into_blocks` in `src/pdf.rs`.
fn cluster(lines: Vec<pdf_oxide::layout::TextLine>) -> Vec<Block> {
    let lines: Vec<_> = lines
        .into_iter()
        .filter(|l| !l.text.trim().is_empty())
        .collect();
    let mut keyed: Vec<(i32, i32, usize, pdf_oxide::layout::TextLine)> = lines
        .into_iter()
        .enumerate()
        .map(|(ix, l)| {
            let ym = mid_y(&l);
            let xm = l.bbox.left();
            (ord_f32(ym), ord_f32(xm), ix, l)
        })
        .collect();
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
            if gap > h * 1.5 {
                blocks.push(Block {
                    text,
                    y0,
                    y1,
                    span_pct: 0.0,
                });
            } else {
                last.text.push(' ');
                last.text.push_str(&text);
                last.y0 = last.y0.min(y0);
                last.y1 = last.y1.max(y1);
            }
        } else {
            blocks.push(Block {
                text,
                y0,
                y1,
                span_pct: 0.0,
            });
        }
    }
    blocks
}

fn bind_pdfium() -> Option<Pdfium> {
    let mut candidates: Vec<std::path::PathBuf> = vec![
        std::path::PathBuf::from("dist/pdfium.dll"),
        std::path::PathBuf::from("target/debug/pdfium.dll"),
        std::path::PathBuf::from("pdfium.dll"),
    ];
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("pdfium.dll"));
    }
    for candidate in &candidates {
        if candidate.exists()
            && let Ok(bindings) = Pdfium::bind_to_library(candidate)
        {
            return Some(Pdfium::new(bindings));
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: pdf_text_probe <file.pdf> [more.pdf ...]");
        std::process::exit(2);
    }
    let pdfium = bind_pdfium();
    match &pdfium {
        Some(_) => println!("pdfium: bound"),
        None => println!("pdfium: NOT bound (no pdfium.dll found)"),
    }

    for path in &args {
        let doc = match PdfDocument::open(path) {
            Ok(d) => d,
            Err(e) => {
                println!("OPEN ERR {}: {e:#}", path);
                continue;
            }
        };
        let page_count = doc.page_count().unwrap_or(0);
        println!("\n== {} pages={}", path, page_count);

        let mut total_kept_chars = 0usize;
        for idx in 0..page_count {
            let ph = match doc.get_page_media_box(idx) {
                Ok((_, y0, _, y1)) => (y1 - y0).abs().max(1.0),
                Err(_) => 792.0,
            };
            let lines = match doc.extract_text_lines(idx) {
                Ok(l) => l,
                Err(e) => {
                    println!("  p{} extract_text_lines ERR: {e:#}", idx + 1);
                    Vec::new()
                }
            };
            // Mirror the production fix: line-level header/footer strip (bbox
            // edges, same rule as the old block strip) with the >95% safety
            // net, before clustering.
            let total = lines.len();
            let body_top = ph * (1.0 - HEADER_FOOTER_PCT);
            let body_bottom = ph * HEADER_FOOTER_PCT;
            let filtered: Vec<_> = lines
                .iter()
                .filter(|l| {
                    let y0 = l.bbox.top().min(l.bbox.bottom());
                    let y1 = l.bbox.top().max(l.bbox.bottom());
                    y0 >= body_bottom && y1 <= body_top
                })
                .cloned()
                .collect();
            let lines = if total > 0 && (total - filtered.len()) * 100 > total * 95 {
                lines
            } else {
                filtered
            };
            let line_chars: usize = lines.iter().map(|l| l.text.chars().count()).sum();
            let plain = doc.extract_text(idx).unwrap_or_default();
            let mut blocks = cluster(lines);
            for b in &mut blocks {
                b.span_pct = 100.0 * (b.y1 - b.y0) / ph;
            }
            let kept: Vec<&Block> = blocks
                .iter()
                .filter(|b| {
                    !(b.y1 > ph * (1.0 - HEADER_FOOTER_PCT) || b.y0 < ph * HEADER_FOOTER_PCT)
                })
                .collect();
            let kept_chars: usize = kept.iter().map(|b| b.text.chars().count()).sum();
            total_kept_chars += kept_chars;
            let block_desc: Vec<String> = blocks
                .iter()
                .map(|b| {
                    format!(
                        "y[{:.0}..{:.0}] {:.0}%={}",
                        b.y0,
                        b.y1,
                        b.span_pct,
                        b.text.chars().count()
                    )
                })
                .collect();
            println!(
                "  p{} ph={:.0} lines={} lineChars={} plainChars={} blocks={} keptBlocks={} keptChars={} blocks={:?}",
                idx + 1,
                ph,
                line_chars,
                line_chars,
                plain.trim().chars().count(),
                blocks.len(),
                kept.len(),
                kept_chars,
                block_desc,
            );
        }
        println!("  TOTAL kept chars after strip: {total_kept_chars}");

        let warns = doc.structured_warnings();
        println!("  pdf_oxide structured warnings: {}", warns.len());
        for w in warns.iter().take(20) {
            println!("    - {w:?}");
        }

        if let Some(pdfium) = &pdfium {
            match pdfium.load_pdf_from_file(path, None) {
                Ok(doc2) => {
                    for i in 0..doc2.pages().len() {
                        match doc2.pages().get(i) {
                            Ok(page) => match page.text() {
                                Ok(t) => {
                                    println!(
                                        "  pdfium p{} chars={}",
                                        i + 1,
                                        t.to_string().chars().count()
                                    )
                                }
                                Err(e) => println!("  pdfium p{} text ERR: {e:#}", i + 1),
                            },
                            Err(e) => println!("  pdfium p{} page ERR: {e:#}", i + 1),
                        }
                    }
                }
                Err(e) => println!("  pdfium load ERR: {e:#}"),
            }
        }
    }
}
