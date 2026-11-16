# PDF Search (rsPDFsearch)

Local, private semantic PDF search for Windows. Everything runs on your
machine: bge-m3 int8 embeddings, exact kNN over sqlite-vec, BM25 via SQLite
FTS5, Reciprocal Rank Fusion (RRF), and an optional multilingual cross-encoder
reranking stage (Jina v2 int8).

## Features

- **CLI**: `index`, `search` (dense / hybrid / +rerank modes).
- **Hotkey popup** (`pdfsearch-hotkey.exe` + `pdfsearch.exe`): global hotkey
  opens a search popup on top of anything; results stream in as you type.
- **Hybrid retrieval**: dense + lexical fused with RRF (k=60).
- **Reranking**: Jina multilingual cross-encoder reorders the top candidate
  files with real [0,1] scores; loads asynchronously, so the first query falls
  back to fused-only while the model warms.
- **FTS5 mirroring**: chunks mirrored into `chunks_fts`; reindexing prunes
  deleted files' rows.

## Requirements

| Item | Notes |
|---|---|
| Windows 10/11 | only supported platform |
| Cargo (Rust 2024) | `cargo build --release` |
| MinGW runtime DLLs | bundled next to the executable (`libstdc++-6.dll`, `libwinpthread-1.dll`, `libgcc_s_seh-1.dll`) |
| Models | `models/bge-m3-int8/` (MIT) and `models/jina-reranker-v2-int8/` (CC-BY-NC-4.0 — non-commercial research/internal use only) |
| OCR engine | Tesseract 5 + Leptonica are compiled in-tree by `tesseract-rs` (`build-tesseract`, `embed-tessdata`); no external install |
| pdfium.dll | win-x64 `pdfium.dll` beside the executable — copied automatically by `build.rs`/`refresh_dist.ps1` (see OCR runtime notes below) |

Model download (Jina v2 int8, ~267 MB):

```
models/jina-reranker-v2-int8/
├── onnx/model_int8.onnx
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

Source: `jinaai/jina-reranker-v2-base-multilingual`.

## Build

```
cargo build --release
powershell -ExecutionPolicy Bypass -File refresh_dist.ps1   # rebuild release + publish dist/
powershell -ExecutionPolicy Bypass -File verify_portable.ps1 # prove dist/ runs outside the repo
```

### MinGW (GNU toolchain) build notes

`tesseract-rs` 0.4.0 and the vendored Leptonica build assumed MSVC
naming; the copies in the local Cargo registry are patched for MinGW:

- `tesseract-rs-0.4.0/build.rs` now detects `TARGET` for `msvc` and
  otherwise uses GNU archive names (`lib{name}.a`). `possible_lib_names`
  includes both `.lib` and `.a` spellings with alternate-copy fallbacks,
  and MinGW links `libstdc++` and `winpthread` explicitly.
- Leptonica `src/CMakeLists.txt` only applies the version-suffixed DLL
  name when `BUILD_SHARED_LIBS` is on — with that off it was producing a
  static archive misnamed `libleptonica-1.87.0.dll`.
- Run `cargo clean -p tesseract-rs` after touching these files so the
  `build.rs` recompiles from the patched source.
- The MinGW toolchain (`mingw64\bin`) must be on PATH at **build** time.
  At run time the GCC runtime DLLs (`libstdc++-6.dll`, `libwinpthread-1.dll`,
  `libgcc_s_seh-1.dll`) are bundled next to the executable by `build.rs` /
  `refresh_dist.ps1` — no PATH dependency remains.

### OCR runtime notes

The OCR pipeline rasterizes pages with `pdfium-render` 0.9.5, which
loads `pdfium.dll` from the executable's directory. Use a recent
win-x64 build (e.g. from `bblanchon/pdfium-binaries` releases). Old
builds (including NordVPN-bundled `pdfium.dll`) are missing exports the
crate binds (`FPDF_Bstr_*`, `FPDF_StructElement_Attr_*`, Skia
functions, …) and fail with `GetProcAddress` error 127 (procedure not
found). Run `cargo run --example pdfium_bind_probe` to verify a DLL
binds correctly. After placing the DLL, the minimum smoke test is:

OCR is a **per-file fallback**: Tesseract runs only for PDFs whose native
text layer yields zero indexable chunks (scanned/image-only documents).
Textual PDFs are never OCR'd, so no document produces both native and OCR
copies of the same content. `--ocr off` disables OCR entirely; `--ocr
force` still OCRs every page of such fallback files (`--ocr-max-pages`
caps how many pages are processed per file).

```powershell
$env:PDFSEARCH_DB = "$env:TEMP\pdfsearch-smoke"
.\target\debug\pdfsearch.exe index testdata\rerank_corpus --limit 1 --ocr force --ocr-max-pages 3
```

Binaries land in `target/release/` (`pdfsearch.exe`, `pdfsearch-hotkey.exe`);
`build.rs` copies the ONNX Runtime DLLs, `pdfium.dll`, and the MinGW GCC runtime
DLLs (`libstdc++-6.dll`, `libwinpthread-1.dll`, `libgcc_s_seh-1.dll`) beside
them, so the release folder is self-contained too.

`dist/` is the relocatable bundle: binaries, all runtime DLLs, and `models/`
(bge-m3-int8 + jina-reranker-v2-int8). Copy the folder anywhere and run
`pdfsearch.exe` — paths resolve relative to the executable, and the SQLite
database is created next to it on first run.

## Usage

```
pdfsearch.exe index <root> [--limit N]        # index all PDFs under <root>
pdfsearch.exe search "<query>" [--top K]
               [--mode {dense|hybrid}] [--rerank]
pdfsearch.exe                                 # run the popup UI
```

Examples:

```
pdfsearch.exe index C:\Users\me\Documents\papers
pdfsearch.exe search "photovoltaic array sizing" --top 5
pdfsearch.exe search "Πώς λειτουργεί ένα ευρετήριο;" --rerank
```

`--rerank` requires `--mode hybrid` (the default) — reranking consumes the
RRF candidate list.

Filenames are indexed as standalone **expansion-expanded filename chunks** (original
spelling, accent-folded copy, separator-normalized tokens, and Greek→Latin
transliteration variants), so semantic search can match by filename too — e.g.
querying `taytoteta` ranks `Ταυτότητα…pdf` first. These chunks participate in
dense + lexical retrieval and reranking as ordinary candidates; the filename
fallback tier still surfaces chunkless/scanned files whose names match.

Short or cross-lingual queries (`ID`, `identité`) share no token with the right
document, so before reranking the worker performs a **semantic query expansion**:
every distinct corpus token (including the expanded-filename variants) is embedded
once with the same bge-m3 model, and the tokens closest to the query embedding are
appended to the reranker's input (spec §5.4 step 2.5). The embedder itself selects
the bridge, so no lookup table or language list is needed — e.g. `ID` expands
toward the identity card's transliteration variants and `Ταυτότητα…pdf` ranks
first. Expansion is skipped when the best-fused candidate already shares tokens
with the query, so it never degrades ordinary lexical matches.

## Environment variables

| Variable | Purpose |
|---|---|
| `PDFSEARCH_MODEL_DIR` | bge-m3-int8 model folder (default `models/bge-m3-int8`) |
| `PDFSEARCH_RERANK_MODEL_DIR` | Jina reranker folder (default `models/jina-reranker-v2-int8`) |
| `PDFSEARCH_DB` | SQLite database path (default `file_index.db` next to the executable) |
| `PDFSEARCH_SHOW_ON_START` | `1` = open the popup visible on startup |
| `PDFSEARCH_BACKEND` | force a GPU backend: `dx12` \| `warp` \| `gl` (auto-detected when unset) |
| `ORT_DYLIB_PATH` | optional override for `onnxruntime.dll` |

## GPU backends & the instant-close popup

The popup is an eframe window rendered with wgpu (D3D12) or glow (OpenGL).
It has no console, so if the GPU backend fails to initialize the process exits
silently — the popup appears to "flash and close". Everything that happens is
now recorded in `pdfsearch.log` next to the executable, and the watcher
pre-probes the machine before each spawn.

Diagnosis (run on the affected PC, in the `dist` folder):

```
pdfsearch.exe --probe          # what backends does this machine have?
pdfsearch.exe --probe --verbose # adds per-step HRESULTs
```

Backend selection order (when `PDFSEARCH_BACKEND` is unset):

1. D3D12 hardware (wgpu) — normal PCs/GPUs
2. D3D12 WARP software rasterizer (wgpu fallback adapter) — VMs, RDP,
   machines without a GPU driver
3. OpenGL via glow — legacy driver stacks

The hotkey watcher runs the same detection before spawning the monolith and
passes its pick via `PDFSEARCH_BACKEND`; both are logged at monolith start.
To force a backend yourself (e.g. on a Remote Desktop/VM session that fails
DX12), set:

```
set PDFSEARCH_BACKEND=gl        # or: warp
pdfsearch-hotkey.exe
```

If `--probe` shows `dx12 hardware: false` but `dx12 warp: true`, the machine
has no DX12-capable GPU driver (typical over RDP); `warp` or `gl` will work.
If all three report false, the UI cannot initialize on that machine without
installing a GPU driver (or enabling the Microsoft Basic Display/WARP
features).

## Tests & acceptance

```
cargo test                    # 72 unit tests pass (fast, no models needed)
cargo test -- --ignored       # 8 ignored real-model tests (bge + Jina)
powershell -File e2e_rerank.ps1   # Phase-5 acceptance harness (stages A–F)
powershell -File e2e_hotkey.ps1   # hotkey/popup regression
```

See `docs/PHASE5_REPORT.md` for the acceptance results, latency measurements,
and known limitations.

## License

Code is dual-licensed under [MIT](LICENSE-MIT) OR
[Apache-2.0](LICENSE-APACHE), at your option.

Bundled models carry their own licenses and are **not** covered by the code license:

- `bge-m3-int8` — MIT
- `jina-reranker-v2-int8` — CC-BY-NC-4.0 (non-commercial; research/internal use only)

Third-party components (e.g. `third_party/sqlite-vec`, Tesseract/Leptonica,
ONNX Runtime, pdfium) retain their respective licenses.
