# spec_ocr.md — Lightweight Approximate Multilingual OCR for pdfsearch-rs

**Purpose:** add an OCR fallback to the Rust indexing pipeline for image-only or text-sparse PDFs, covering Greek and European languages, without writing intermediate files and without attempting exact transcription. OCR is used only to recover enough semantic signal for bge-m3 retrieval, not to reproduce the document.

**Design principle:** approximate OCR is a **retrieval aid**, not a document-conversion feature. Target 70–90% word-level accuracy, not 99%. bge-m3 is tolerant of OCR noise; the pipeline should be too.

---

## 1. Scope and non-goals

### In scope
- PDFs with **no text layer** (scanned documents, image-only exports).
- PDFs with **mixed pages** where some pages have text and others are images.
- Languages using **Greek script** and **Latin script** (English, French, German, Spanish, Italian, Portuguese, Dutch, Nordic languages, etc.).
- In-memory rasterization and OCR; **no temporary image files**.
- Per-page trigger and per-file page cap.

### Non-goals
- Exact transcription, layout preservation, table extraction, handwriting recognition.
- OCR of pages that already have a usable text layer.
- OCR of every page of a 500-page scanned book. Sampling is deliberate.
- Cyrillic, Arabic, CJK, or other scripts outside Greek + Latin.
- Cloud OCR. Everything local and offline.

---

## 2. Why approximate OCR is sufficient

Semantic retrieval does not need correctly spelled words. It needs enough lexical and topical signal for bge-m3 to place the document near the right query.

Two facts make approximation acceptable:

1. **Character-level OCR errors are tolerable for embeddings.** A page containing `πληροφορική` recognised as `πληροφορικη` (missing tonos) still embeds near the correct concept. The same holds for `information` recognised as `infomation`. The embedding model normalises much of this noise.
2. **The retriever only needs to surface the file, not extract the sentence.** A top-5 file hit requires that *some* chunk in the PDF is semantically close to the query. One or two correctly recognised topic sentences per sampled page are enough.

The design therefore optimises for **coverage of the document's topic**, not per-character fidelity.

---

## 3. Trigger logic: when to OCR

OCR is triggered **per page**, not per document.

```
for each page in PDF:
    text = extract_text_layer(page)
    if len(text) >= MIN_TEXT_CHARS_PER_PAGE:   // 30 chars
        use text layer
    else:
        mark page as candidate for OCR
```

`MIN_TEXT_CHARS_PER_PAGE = 30`. A page with fewer than 30 extracted characters is treated as image-only. This covers scanned pages and image-based cover pages, while avoiding OCR of digital pages that contain a few stray characters.

A document is considered “image-only” if **more than 50% of its sampled pages** are candidates.

### Per-file page cap
Do not OCR an unbounded number of pages. Use `MAX_OCR_PAGES = 8`.

If the PDF has ≤ 8 candidate pages, OCR all of them. If it has more, sample across the document (see §6). This caps worst-case OCR cost per file at roughly 3–8 seconds on CPU, depending on engine and DPI.

### Early stop
Stop OCR for a file once accumulated OCR text reaches `MAX_OCR_CHARS = 3000`. This is enough semantic content for retrieval and prevents large scanned documents from dominating indexing time.

---

## 4. In-memory pipeline: no intermediate files

Every stage operates on RAM buffers. The only persistent write is the final SQLite insert.

```
PDF page
  │
  ▼
pdfium-render: PdfBitmap (RAM, BGRA/RGBA)
  │  convert to 8-bit grayscale (luma8)
  ▼
DynamicImage (RAM)
  │  encode to TIFF bytes in memory
  ▼
Vec<u8> (RAM)
  │  Tesseract set_image_from_mem
  ▼
UTF-8 OCR text (RAM)
  │  cleanup → chunk → bge-m3 → SQLite
```

### Rasterization
`pdfium-render` renders a page directly to a `PdfBitmap`; `as_image()` returns an `image::DynamicImage` without writing to disk. The bitmap is lazy and rendered on first access.

Do **not** call `save_with_format(...)` in the OCR path. The example in the crate docs writes JPEGs only because it is a file-export example; the OCR path must stay in memory.

### Handoff to Tesseract
`leptess::LepTess::set_image_from_mem` accepts an in-memory image buffer. Encode the grayscale `DynamicImage` to TIFF into a `Vec<u8>` using the `image` crate:

```rust
let mut buf = Vec::new();
gray_image.write_to(&mut Cursor::new(&mut buf), ImageFormat::Tiff)?;
api.set_image_from_mem(&buf)?;
```

No temp file is created. The TIFF is an in-memory byte buffer only.

If using `tesseract-rs` instead of `leptess`, verify whether its high-level API accepts a raw pixel buffer or an encoded image; if it only accepts encoded bytes, use the same in-memory TIFF encoding. Do **not** fall back to writing a temporary file.

---

## 5. Engine and model selection

### Primary recommendation: Tesseract via `tesseract-rs`

Use **Tesseract** with `tessdata_fast` and **script/language models**, not the full `tessdata` set.

Why:
- Greek language data is small: `ell.traineddata` is ~1.4 MB; the Greek script model is ~1.18 MB.
- `tesseract-rs` supports **embedded tessdata** for single-binary deployment, with `TESSERACT_EMBED_LANGUAGES` controlling which languages are compiled in.
- Tesseract supports **script models** that cover an entire script family; the Latin script model supports Italian, French, Spanish, and other Latin-script languages without loading each language separately.
- Tesseract is mature, local, and does not require a GPU.

Configuration:
- `OEM_LSTM_ONLY` (LSTM engine only; faster and more accurate on modern text than legacy engine).
- `PSM_AUTO` or `PSM_SINGLE_BLOCK` depending on page layout. For approximate OCR, `PSM_AUTO` is fine.
- `tessdata_fast`, not `tessdata_best`. The fast models are materially faster and adequate for retrieval.

### Alternative: PaddleOCR via `ocr-rs` (if Greek accuracy is insufficient)

`ocr-rs` is a Rust OCR crate backed by PaddleOCR models and the MNN inference framework. It supports Greek via the PP-OCRv5 `el_PP-OCRv5_mobile_rec` model, which recognises **Greek, English, and numbers** and is **7.5 MB**.

PaddleOCR’s PP-OCRv6 unified model covers English plus 46 Latin-script languages, but **Greek falls back to PP-OCRv5** script-specific models. So a two-model routing setup is required: Greek model for Greek pages, PP-OCRv6 small/medium for Latin pages.

Use this only if Tesseract’s Greek results on your corpus are not good enough. It adds a larger runtime dependency and more model management than embedded Tesseract.

### Rejected: `ocrs`

`ocrs` is pure Rust and attractive for portability, but it **currently recognises only the Latin alphabet** and explicitly lists Greek as unsupported/planned. It cannot satisfy the Greek requirement.

---

## 6. Language routing

Do not load all languages at once. Tesseract explicitly warns that loading additional languages reduces speed and accuracy and increases hallucination risk. Route to **one or two models per page**.

### Routing logic

1. **Detect script on the first non-blank candidate page.**
   Use Tesseract’s OSD (`osd.traineddata`) for orientation and script detection. OSD returns a script label such as `Latin` or `Greek`.

2. **Choose model:**
   - Script == `Greek` → use `ell` (modern Greek) or `Greek` script model (polytonic/ancient Greek).
   - Script == `Latin` → use `Latin` script model, or `eng` if the Latin script model is unavailable.
   - OSD fails → fall back to filename heuristic: if the path contains Greek Unicode characters, use `ell`; otherwise use `eng`.

3. **Mixed Greek + English pages:**
   The Greek `ell` model recognises Greek and English letters, but English accuracy is lower than a dedicated English model. For approximate retrieval, using `ell` alone on mixed pages is acceptable. If a page is clearly English-dominant, route to `eng`. Do **not** load `ell+eng` together for every page; the speed and hallucination cost is not worth it for semantic retrieval.

4. **European Latin languages:**
   Use the `Latin` script model. It covers French, German, Spanish, Italian, Portuguese, and other Latin-script languages without per-language routing. If the script model is unavailable, `eng` is an acceptable approximate fallback for retrieval, because Latin characters are mostly shared and OCR errors are tolerable.

### Routing table

| Detected script / context | Model | Notes |
|---|---|---|
| Greek (modern) | `ell` | ~1.4 MB fast data |
| Greek (polytonic/ancient) | `Greek` script | ~1.18 MB |
| Latin / European | `Latin` script or `eng` | One model covers 46+ languages |
| Unknown, filename Greek | `ell` | Heuristic fallback |
| Unknown, filename non-Greek | `eng` | Safe default |

---

## 7. Page sampling strategy

For image-only PDFs with more than 8 candidate pages, sample **8 pages** that maximise topical coverage:

1. Page 1 — title, abstract, cover.
2. Page 2 — abstract, TOC, or introduction.
3. Page 3 — introduction / first content page.
4. Last page — references, conclusion, or back matter.
5. Four evenly spaced pages between page 4 and the penultimate page — methods, results, figures.

If the document has fewer than 8 pages, OCR all of them.

Skip pages whose ink coverage is < 1% (nearly blank). Compute ink coverage cheaply from the grayscale bitmap by counting pixels below a threshold (e.g., < 240). This avoids wasting OCR time on blank scanned backs.

This sampling is intentionally approximate. It is not suitable for exact extraction, but it captures the title, topic, methods, and conclusion — the semantic core of the document.

---

## 8. Rasterization settings

| Setting | Value | Rationale |
|---|---|---|
| DPI | **150** | Good speed/accuracy trade for approximate OCR. 150 DPI kept 6 pt English above 99% recognition in one test; below 150 DPI accuracy drops sharply. |
| Color | **8-bit grayscale** | Tesseract expects grayscale; RGB adds conversion cost with no retrieval benefit. |
| Deskew | **off** | Speed; approximate retrieval tolerates skew. |
| Denoise | **off** | Speed; OCR noise is tolerable. |
| Binarization | **none** (pass grayscale to Tesseract) | Tesseract’s internal thresholding is adequate; external binarization adds cost and can hurt Greek accents. |
| Adaptive retry | If OCR returns < 50 characters, retry the page once at **220 DPI** | Catches small-print pages without paying the cost on every page. |

Do not render at 300 DPI for every page. Tesseract at 300 DPI is roughly **1.1 s/page** on CPU for OCR alone, plus render time. At 150 DPI, expect roughly **0.3–0.6 s/page** for OCR on clean scans, depending on CPU and page complexity. The 8-page cap keeps per-file OCR time in the **3–8 second** range.

---

## 9. OCR text cleanup

Minimal cleanup only. Do not attempt spell correction; it can distort Greek and proper nouns.

```
- Normalise line endings to \n.
- Collapse runs of whitespace to a single space within each line.
- Drop lines shorter than 3 characters.
- Drop lines where more than 50% of characters are non-alphanumeric
  (keeping Greek/Latin letters, digits, and basic punctuation).
- Preserve case and accents; do not lowercase or strip diacritics.
```

Why preserve accents: Greek tonos and European diacritics carry semantic information; bge-m3’s tokenizer handles them, and stripping them can merge distinct words.

Why drop garbage lines: OCR often emits isolated punctuation or noise from page borders. These contribute nothing to retrieval and add embedding noise.

---

## 10. Chunking and indexing integration

OCR text enters the **same chunking and embedding path** as text-layer PDFs.

- One chunk per sampled OCR page, split further if a page exceeds `CHUNK_CHARS = 1000`.
- Maximum **16 chunks per OCR’d PDF** (8 pages × up to 2 chunks). This is small relative to a normal digital PDF and keeps index growth modest.
- Use the same `CHUNK_OVERLAP = 100` and `MIN_CHUNK_CHARS = 80` as the existing pipeline.
- Do **not** deduplicate OCR chunks against text-layer chunks by hash; OCR text will not match exactly, and dedupe would silently drop valid content.
- Store the **page number** of the sampled page in the existing `page` column, so search results still show a page reference.

### Optional schema addition (recommended but not required)

Add a nullable column to `chunks`:

```sql
ALTER TABLE chunks ADD COLUMN ocr INTEGER DEFAULT 0;
```

Set `ocr = 1` for OCR-derived chunks. This is additive and does not break the Python pipeline: Python’s INSERT statements specify columns explicitly, so the new column takes its default. It enables diagnostics (“how many OCR chunks are in the index?”) and lets the reranker or UI mark OCR-derived results.

### FTS5 integration

If FTS5 is used (per the reranking spec), OCR text should be inserted into `chunks_fts` alongside the text-layer chunks. This allows exact Greek or English term matching on OCR content, which complements dense retrieval. The same insert/delete triggers apply.

---

## 11. Performance budget

| Stage | Cost per page | Notes |
|---|---|---|
| PDFium render at 150 DPI grayscale | ~20–50 ms | Page complexity dependent |
| Grayscale conversion + in-memory TIFF | ~5–15 ms | `image` crate |
| Tesseract OCR (fast, 150 DPI) | ~300–600 ms | Clean scans; Greek/Latin |
| Cleanup + chunking | < 5 ms | |
| Embedding (bge-m3 int8) | ~10–30 ms per chunk | Batched with text-layer chunks |

**Per OCR’d PDF (8 pages):** roughly **3–8 seconds** end-to-end. This is acceptable for a one-time indexing pass and is bounded regardless of PDF length.

**Index size impact:** 8–16 chunks × 4 KB per vector ≈ **32–64 KB per OCR’d PDF**, plus text. Even 1,000 scanned PDFs add only ~30–60 MB. Disk is not the constraint; time is.

### CLI controls

```
pdfsearch-rs index <root> [--ocr auto|off|force] [--ocr-max-pages 8] [--ocr-dpi 150]
```

- `--ocr auto` (default): OCR only pages with < 30 extracted characters.
- `--ocr off`: disable OCR entirely.
- `--ocr force`: OCR every sampled page, even if a text layer exists (for testing).
- `--ocr-max-pages`: page cap per file.
- `--ocr-dpi`: override render DPI.

---

## 12. Failure handling

| Failure | Behaviour |
|---|---|
| PDF encrypted / cannot render | Skip OCR; keep text-layer result if any; mark file as processed. |
| Page render fails | Skip that page; continue to next sampled page. |
| OCR returns < 20 characters | Treat page as empty; do not create a chunk. |
| OCR model fails to load | Log warning; continue indexing without OCR. Do not abort the run. |
| All sampled pages empty | Index the file with zero chunks (same as current empty-text path). |
| OSD fails | Fall back to filename heuristic or `eng`; do not block OCR. |

A single OCR failure must never abort a full indexing run.

---

## 13. Acceptance criteria

### A. Trigger correctness
1. Index a digital PDF with a full text layer. **Pass:** OCR is not invoked for its pages.
2. Index a scanned image-only PDF. **Pass:** OCR is invoked for sampled pages and chunks are created.
3. Index a mixed PDF (some text pages, some scanned pages). **Pass:** OCR runs only on the text-sparse pages.

### B. No intermediate files
1. Monitor `%TEMP%` (or the OS temp directory) during an OCR-enabled indexing run.
2. **Pass:** no new image files, TIFFs, or OCR temp files appear.
3. **Pass:** the process creates only `file_index.db` and its WAL/SHM files.

### C. Language coverage
1. Scanned Greek page with modern Greek text. **Pass:** OCR produces readable Greek text; a Greek query retrieves the file in the top 5.
2. Scanned English page. **Pass:** retrievable by an English query.
3. Scanned French or German page. **Pass:** retrievable by an English or native-language query; exact spelling is not required.

### D. Retrieval improvement
1. Build a test set of 10 image-only PDFs with known topics.
2. Run indexing with `--ocr off`; record top-5 hit rate for 10 queries.
3. Run indexing with `--ocr auto`; record top-5 hit rate.
4. **Pass:** OCR improves top-5 hit rate by at least 2 of 10 queries on image-only PDFs, and does not reduce hit rate on digital PDFs.

### E. Performance bound
1. Measure wall-clock time per image-only PDF with `--ocr-max-pages 8` at 150 DPI.
2. **Pass:** p95 ≤ 8 seconds per file on CPU. p50 ≤ 5 seconds.

### F. Robustness
1. Run on a folder containing at least one encrypted PDF and one corrupt PDF.
2. **Pass:** the run completes; corrupt/encrypted files are logged and skipped; no panic.

---

## 14. Crate and model manifest

### Rust crates

| Concern | Crate | Notes |
|---|---|---|
| PDF rasterization | `pdfium-render` 0.8.x | Requires `pdfium.dll` alongside the binary; renders to memory bitmap |
| Tesseract binding | `tesseract-rs` 0.4 with `embed-tessdata` | Set `TESSERACT_EMBED_LANGUAGES=ell,eng`; add `Latin.traineddata` manually if used |
| Image conversion | `image` 0.25 | Grayscale conversion, in-memory TIFF encoding |
| Script detection | Tesseract OSD (`osd.traineddata`) | Built into Tesseract; no extra crate |
| Optional PaddleOCR alternative | `ocr-rs` 2.x | MNN backend; Greek via `el_PP-OCRv5_mobile_rec` |

### Model files

| File | Size | Purpose |
|---|---|---|
| `ell.traineddata` (fast) | ~1.4 MB | Modern Greek + English letters |
| `Greek.traineddata` (script) | ~1.18 MB | Polytonic/ancient Greek script |
| `Latin.traineddata` (script) | a few MB | 46+ European Latin-script languages |
| `eng.traineddata` (fast) | ~4 MB | Fallback Latin/English |
| `osd.traineddata` | small | Orientation and script detection |
| `el_PP-OCRv5_mobile_rec` (optional) | 7.5 MB | PaddleOCR Greek model, 89.28% accuracy |

---

## 15. Open risks and decision points

1. **Tesseract Greek accuracy on low-quality scans.** If Greek OCR quality is insufficient on your corpus, switch to PaddleOCR `ocr-rs` with `el_PP-OCRv5_mobile_rec` (7.5 MB, 89.28% reported accuracy). Keep Tesseract as the default until measurement says otherwise.
2. **OSD reliability on sparse pages.** OSD may fail on pages with very little text. The filename heuristic and `eng` fallback cover this.
3. **Mixed-script pages.** A page containing both Greek and English may OCR better with `ell` alone (which includes English letters) than with `ell+eng` (which slows and hallucinates). Measure on your corpus.
4. **Tesseract thread safety.** `TessApi` is not `Send`; use one instance per thread or a pool if OCR is parallelised. The default sequential indexer needs only one instance.
5. **PDFium DLL deployment.** `pdfium-render` binds at runtime; ship `pdfium.dll` next to the executable or document the system requirement.

---

## 16. Summary of the decision

- **OCR only text-sparse pages**, not every page.
- **Cap at 8 pages per PDF**, sampled for topical coverage.
- **Render at 150 DPI grayscale**, in memory; never write temp images.
- **Use Tesseract `tessdata_fast`** with script/language routing: `ell` for Greek, `Latin`/`eng` for European languages.
- **Clean minimally, chunk normally**, embed with the existing bge-m3 pipeline.
- **Accept 70–90% word accuracy**; retrieval needs semantic signal, not transcription.
- **Measure top-5 improvement on image-only PDFs** before enabling OCR by default on large corpora.