# PDF Search (rsPDFsearch)

Local, private semantic PDF search for Windows. Everything runs on your
machine: bge-m3 int8 embeddings, exact kNN over sqlite-vec, BM25 via SQLite
FTS5, Reciprocal Rank Fusion (RRF), and an optional multilingual cross-encoder
reranking stage (Jina v2 int8).

## Features

- **CLI**: `index`, `search` (dense / hybrid / +rerank modes).
- **Hotkey popup** (one `pdfsearch.exe`): the process stays resident as a tiny
  watcher. `Ctrl+Alt+P` loads the monolith and opens the popup on top of
  anything; closing it (including after opening a result) unloads the monolith
  while the watcher stays alert for the next press. `Ctrl+Alt+Shift+P` exits.
- **Hybrid retrieval**: dense + lexical fused with RRF (k=60).
- **Reranking**: Jina multilingual cross-encoder reorders the top candidate
  files with real [0,1] scores; loads asynchronously, so the first query falls
  back to fused-only while the model warms.
- **FTS5 mirroring**: chunks mirrored into `chunks_fts`; reindexing prunes
  deleted files' rows.

## One process, two phases

`pdfsearch.exe` is a single executable with two phases:

1. **Watcher (resident).** A direct launch installs only the low-level keyboard
   hook. No model, database, or window is loaded, so the process stays small.
2. **Session (on demand).** `Ctrl+Alt+P` spawns an in-process engine worker,
   loads the embedding model and reranker, and opens the popup. Closing the
   popup ends the session: Esc, the window's X button, another `Ctrl+Alt+P`, or
   opening a result all stop the worker, join it, and release the model
   weights. The watcher and the cpui event loop remain alive, so the next
   `Ctrl+Alt+P` starts a fresh session in the same process.

`Ctrl+Alt+Shift+P` ends any session and exits the process. `pdfsearch.log`
records each `session started: monolith loaded` and `session ended: monolith
unloaded (watcher resident)` line, so the lifecycle is inspectable.

## Requirements

| Item | Notes |
|---|---|
| Windows 10/11 | only supported platform |
| Cargo (Rust 2024) | `cargo build --release` |
| MinGW runtime DLLs | bundled next to the executable (`libstdc++-6.dll`, `libwinpthread-1.dll`, `libgcc_s_seh-1.dll`) |
| Models | `models/bge-m3-int8/` (MIT) and `models/jina-reranker-v2-int8/` (CC-BY-NC-4.0 — non-commercial research/internal use only) |
| OCR engine | Tesseract 5 + Leptonica are compiled in-tree by `tesseract-rs` (`build-tesseract`, `embed-tessdata`); no external install |
| pdfium.dll | win-x64 `pdfium.dll` beside the executable — copied automatically by `build.rs`/`tools/refresh_dist.ps1` (see OCR runtime notes below) |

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
powershell -ExecutionPolicy Bypass -File tools\refresh_dist.ps1   # rebuild release + publish dist/
powershell -ExecutionPolicy Bypass -File tools\verify_portable.ps1 # prove dist/ runs outside the repo
```

Helper scripts live in `tools/`; see `roadmap.md` for each tool's purpose and
prerequisites.

## CPU-only UI (no graphics assumptions)

The popup is rendered by [cpui](https://github.com/DEEIX-AI/cpui), an
immediate-mode native UI framework that rasterizes on the CPU. The app never
loads `d3d12.dll`, `dxgi.dll`, `opengl32.dll` or a vendor GL ICD: no
WDDM driver, WARP fallback, GPU feature level or backend env var is needed.
It works the same on a normal PC, in a VM, over RDP, and on machines whose
graphics stack is broken or absent. Native windows, file dialogs, clipboard
and accessibility still come from the OS.

Every start writes a short host probe + module + kernel-driver census into
`pdfsearch.log` (lines prefixed `probe:`, `module:`, `driver:`) for
Defender/SmartScreen troubleshooting.

## Security & distribution (Defender / SmartScreen / Smart App Control)

Unsigned exes with no version metadata trigger "unknown publisher" prompts
(SmartScreen) and are blocked outright by Smart App Control on clean Windows 11
installs. To distribute without friction:

1. `powershell -ExecutionPolicy Bypass -File tools\target_diag.ps1` — run
   *on the machine that shows the warning*; it collects CodeIntegrity /
   SmartScreen events, GPU driver identity, and signature status into
   `tools\target_diag_output.txt`.
2. Buy a code-signing certificate from a CA in the Microsoft Trusted Root
   Program (OV is the minimal tier; EV builds reputation faster). Self-signed
   certificates do **not** satisfy SmartScreen/Smart App Control.
3. Sign every PE in `dist/`:
   `powershell -ExecutionPolicy Bypass -File tools\sign_dist.ps1 -PfxPath cert.pfx -PfxPassword (Read-Host -AsSecureString)`
   (without a cert, the script prints current status in verify-only mode).
4. Distribute as a .zip (browser download adds Mark-of-the-Web; the signature
   overrides MOTW, so the warning disappears).

Version resources (CompanyName/FileDescription/ProductName/FileVersion) are
embedded into both exes at build time via `build.rs` + `windres`; verify with
`Get-Item dist\pdfsearch.exe | % VersionInfo`.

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
  `tools/refresh_dist.ps1` — no PATH dependency remains.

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

In `chunk N ocr M` progress lines, `M` is the number of OCR-derived **chunks**,
not the number of Tesseract passes. A two-page scan normally costs one script
detection pass plus one recognition pass per page; several chunks can come from
one page. Indexing prints a `working <path>` line before each file, so a slow
OCR or embedding pass no longer leaves the previous file on screen.

```powershell
$env:PDFSEARCH_DB = "$env:TEMP\pdfsearch-smoke"
.\target\debug\pdfsearch.exe index testdata\rerank_corpus --limit 1 --ocr force --ocr-max-pages 3
```

The single binary lands in `target/release/` as `pdfsearch.exe`;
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
pdfsearch.exe                                 # stay resident as hotkey watcher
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
first. Expansion runs on **every** search, including lexical queries. A previous
token-overlap shortcut skipped it when the leading fused candidate shared a
token with the query, but that leader could change between runs on equal-score
ties — producing non-reproducible rankings for the same query. All pipeline
steps are now online for every search.

## Environment variables

| Variable | Purpose |
|---|---|
| `PDFSEARCH_MODEL_DIR` | bge-m3-int8 model folder (default `models/bge-m3-int8`) |
| `PDFSEARCH_RERANK_MODEL_DIR` | Jina reranker folder (default `models/jina-reranker-v2-int8`) |
| `PDFSEARCH_DB` | SQLite database path (default `file_index.db` next to the executable) |
| `PDFSEARCH_SHOW_ON_START` | `1` = start one popup session immediately (for e2e/visual checks) |
| `ORT_DYLIB_PATH` | optional override for `onnxruntime.dll` |

## Diagnosing a popup that will not start

The popup has no console, but every start appends host facts and native
failures to `pdfsearch.log` next to the executable. On an affected PC, in the
`dist` folder:

```
pdfsearch.exe --probe    # CPU renderer, RAM, no GPU probing — always safe
```

A popup that still closes instantly is no longer a graphics-backend problem:
check `pdfsearch.log` for model errors (`PDFSEARCH_MODEL_DIR`) and use
`tools\target_diag.ps1` for Defender/SmartScreen events.

## Tests & acceptance

```
cargo test                    # unit tests pass (fast, no models needed)
cargo test -- --ignored       # 8 ignored real-model tests (bge + Jina)
powershell -File tools\e2e_rerank.ps1   # Phase-5 acceptance harness (stages A–F)
powershell -File tools\e2e_hotkey.ps1   # hotkey/popup regression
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
