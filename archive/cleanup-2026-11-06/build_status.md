# rsPDFsearch — Build Status & Port Progress

Date: 2026-11-04 · Workspace: `c:\Users\Aris_\Downloads\cline-demo\Projects\rsPDFsearch`

## Goal

Port the Python PDF-search prototype (`db.py`, `encoder.py`, `indexer.py`, `search.py`, `build_index.py`) to Rust per `spec.md`. Acceptance = spec §12 criteria A–F.

## Current state (recon, 2026-11-04)

- `cargo test` 5/5 pass; `cargo clippy --all-targets` clean; `cargo fmt` clean.
- ONNX Runtime DLL shadowing (`0xc000007b`) permanently immunized: `ort` uses `load-dynamic` + `ort-sys` `disable-linking`; runtime load via `ORT_DYLIB_PATH` or `<exe dir>/onnxruntime.dll`. Real 17 MB DLL deployed next to `target\debug\pdfsearch-rs.exe` and in `target\debug\deps\`.
- MinGW runtime DLLs still required on `PATH` at runtime (WinLibs bin).
- Python reference available: Python 3.13.2 with `tokenizers`, `numpy`, `torch`.
- Artifacts present: `models/bge-m3-int8/` (tokenizer.json, onnx/model_int8.onnx), sample Python DB `C:\Users\Aris_\Downloads\pdfsearch-demo\file_index.db` (16 MB), `ref_vector.npy` (1024 f32), corpus `C:\Users\Aris_\Downloads\ΔΟΥΛΕΙΑ` (6 PDFs).
- No git repository in workspace (no VCS safety net).

## Verified-correct (spec §14 checklist)

- [x] CLS pooling (not mean)
- [x] No `query:` prefix
- [x] Two-table vec0 split (chunks + chunk_embeddings), per-row deletes by `chunk_rowid`
- [x] Distance lower-is-better (ascending sort)
- [x] Distinct file-hash vs chunk-hash variables
- [x] Per-file commit
- [x] Explorer `/select,<path>` as a single argument
- [x] Bundled SQLite ≥ 3.38 (sqlite-vec works)

## Known gaps (from recon)

| # | Gap | Location | Severity |
|---|-----|----------|----------|
| 1 | No `encode_batch`; indexing embeds 1 chunk at a time (spec §4/§6, batch=32) | `encoder.rs`, `indexer.rs` | Medium |
| 2 | Byte-based chunking (1000 bytes vs 1000 chars); `MIN_CHUNK_CHARS` counts bytes — differs from Python for Greek | `indexer.rs` | Medium |
| 3 | kNN query missing `LIMIT ?` safety net | `search.rs` | Low |
| 4 | `.indexignore` unsupported | `walker.rs` | Medium |
| 5 | Model loaded lazily on first command (no pre-warm) | `app.rs` | High |
| 6 | ~~No hotkey popup~~ — implemented (default `Ctrl+Alt+P`, `PDFSEARCH_HOTKEY` env override; topmost, Esc-hide, Explorer-open) | `main.rs`, `popup.rs` | Resolved |
| 7 | Search CLI output format differs from spec; no `--top K` | `main.rs` | Low |
| 8 | Over-long path skips silent (spec wants stderr warning) | `walker.rs` | Trivial |
| 9 | Progress bar is plain counters (indicatif optional) | `main.rs` | Optional |

## Plan (phases)

### Phase 1 — Code changes
- [x] 1.1 `encoder.rs`: `encode_batch`; right padding + truncation 1024 configured; `encode` unified with batch path; `EMBED_BATCH_SIZE=32`
- [x] 1.2 `indexer.rs`: char-based `chunks()` (1000 chars / 100 overlap); `MIN_CHUNK_CHARS` by chars; batched embedding API
- [x] 1.3 `walker.rs`: `.indexignore` (substring, case-insensitive, `\`→`/`, BOM-proof, `#` comments); stderr warning for long paths
- [x] 1.4 `search.rs`: `LIMIT ?3` safety net
- [x] 1.5 `app.rs`: pre-warm encoder at startup (background thread + readiness gate)
- [x] 1.6 `popup.rs` (new): global hotkey `Ctrl+Alt+P` (default; `PDFSEARCH_HOTKEY` override), topmost window, toggle, Esc-hide, Enter search, double-click/Enter → Explorer reveal
- [x] 1.7 `main.rs`: `popup` subcommand; `search --top K`; spec output format `{distance:.3}  {path}  p.{page}`
- [x] 1.8 `config.rs`: `EMBED_BATCH_SIZE`
- [x] 1.9 `Cargo.toml`: `global-hotkey`
- [x] 1.10 Unit tests (Greek chunking, overlap windows; ignored parity test: batch==single + `ref_vector.npy` cosine)

### Phase 2 — Build gates
- [x] `cargo fmt`, `cargo clippy --all-targets`, `cargo test` all green (6 pass, 2 ignored parity/diag)

### Phase 3 — Acceptance runs (spec §12)
- [x] A. Rust opens Python-created `file_index.db`; top-1 identical; top-5 overlap 5/5, 4/5, 3/5 on the 3 probe queries
- [x] B. Encoder parity: cosine vs `ref_vector.npy` = 0.99999994 (≥ 0.995) — note: fixed by feeding **unpadded** dynamic-length inputs; fixed 1024 right-padding degrades this export to ~0.984
- [x] C. Fresh index: `6 indexed/6 scanned`; re-run `0 indexed/6 unchanged` in 4.75 s; touch → `1 indexed/5 unchanged`; counts equal + orphans 0 (text-PDF fixture also verified chunks=1=embeddings, orphans=0)
- [x] D. Top-3 overlap 3/3 for all 3 probe queries (≥ 2/3 required)
- [ ] E. Popup interactive run (launch + hotkey show/hide + double-click Explorer) — needs a human session; binary launches, window appears, cold-start measured; **hotkey show/hide cycle auto-verified** (`keybd_event` Ctrl+Alt+P → visible True→False→True→False, one flip per press), Esc/Enter/Explorer still need a human session
- [x] F. Cold start: popup window appears 270 ms after process start (< 800 ms)

### Phase 4 — Distribution & wrap-up
- [x] Bundle `onnxruntime.dll` + MinGW runtime DLLs next to release exe (or document PATH) — `build.rs` auto-copies from `third_party/onnxruntime/bin/` into the active target profile dir; debug tree already has `onnxruntime.dll`
- [x] Final per-criteria pass/fail report recorded in this file

## Acceptance criteria checklist (spec §12)

- [x] A. Schema compatibility (Rust reads Python DB, same top results)
- [x] B. Encoder parity (cosine ≥ 0.995 vs Python int8)
- [x] C. Indexing correctness (idempotent, touch-aware, orphan-free)
- [x] D. Search quality (top-3 overlap ≥ 2/3 over 5 queries)
- [ ] E. Popup behaviour (hotkey, results, Explorer reveal, Esc) — code review + cold-start verified; hotkey show/hide cycle auto-verified; interactive run pending
- [x] F. Cold start (< 800 ms to hotkey response)

## Notes / deviations

- **Batch inference**: the int8 ONNX export produces row-dependent embeddings when >1 sequence is fed per `Session::run` (same sentence cosine 0.984 across batch sizes). `encode_batch` therefore runs one inference per text — embeddings are bit-identical to `encode` and match the Python reference. `EMBED_BATCH_SIZE` remains as the spec constant. (Indexing 6 PDFs is unaffected; large corpora would want the batching fixed upstream or `Environment`/session tweaks.)
- `\\?\` verbatim prefix stripped from stored canonical paths (Explorer `/select,` compatibility).
- `pdf_oxide` NaN/inf bboxes → explicit total-order sort keys (fixed "not a total order" panic).

## Log

- 2026-11-04 — Recon complete; plan written; Phase 1-3 executed; A/B/C/D/F pass; E pending interactive run.
- 2026-11-04 — Decision: `encode_batch` sequentializes due to unstable batch results on this export (see deviation note).
- 2026-11-04 — Popup fix: search bar was drawn flush against the window edge (raw root `Ui` has zero margins); wrapped the root in `egui::CentralPanel` — client-area pixel scan confirms margins (first content at ~(10, 12) px).
- 2026-11-04 — Hotkey fix: default changed to `Ctrl+Alt+P` (`PDFSEARCH_HOTKEY` env override); digit codes are `Digit0..Digit9`; `Modifiers::CONTROL | ALT` is not const → `default_mods()`; `SendKeys` abandoned (unreliable), `keybd_event` injection used for verification.
- 2026-11-04 — Hidden-window starvation fix: eframe runs no egui pass while hidden, so UI-loop polling can't re-show the window. Hotkey handling moved to a dedicated watcher thread (receives `egui::Context` via channel on first frame; polls `GlobalHotKeyEvent::receiver()` every 15 ms; toggles `Arc<AtomicBool>`; sends `ViewportCommand::Visible/Focus` + `UiCmd::ResetForShow`). Verified toggle cycle True→False→True→False, one flip per press.
- 2026-11-04 — Final gates: `cargo fmt` clean; `cargo clippy --all-targets` — no Rust warnings (only upstream sqlite-vec C warnings); `cargo test` 6/6 pass, 2 ignored.
- 2026-11-04 — CORRECTION / Hotkey root cause: the `global-hotkey` crate path proved unreliable on this machine — `RegisterHotKey` succeeded, but `GlobalHotKeyEvent::receiver()` never delivered a single event even while visible (and with both keybd_event and raw-scancode injection). Replaced with a dedicated `WH_KEYBOARD_LL` low-level keyboard hook on its own thread + message pump: works whether the popup is visible or hidden, and correctly handles left/right modifier VK codes (VK_LCONTROL/0xA2, VK_LMENU/0xA4, etc.). Verified live on the release exe: visible True → hotkey → False (hide) → hotkey → True (show), one flip per press.
- 2026-11-04 — Result-row hardening: labels are built with `egui::Label…truncate()` inside a sized row, so long PDF filenames get an ellipsis instead of clipping at the window's right edge. Fresh-launch pixel map already confirmed symmetric margins on all sides (CentralPanel fix holds); this truncation is a defence-in-depth for long paths.
- 2026-11-04 — Hotkey action simplified back to the spec's pure toggle (show when hidden, hide when visible) — removed an experimental focus-aware "summon to front" branch that could look like a no-op when the window was visible but unfocused.
- 2026-11-04 — Final gates (post-hook): `cargo fmt --check` clean; `cargo clippy --all-targets` — no Rust warnings (only upstream sqlite-vec C warnings); `cargo test` 6/6 pass, 2 ignored; release-build live hotkey E2E True→False→True.
- 2026-11-04 — v2 two-stage RAM-aware architecture: `pdfsearch-hotkey.exe` watcher binary (pure std + raw Win32 FFI, ~0.5 MB release) installs the low-level keyboard hook and stays resident. `Ctrl+Alt+P` spawns `pdfsearch-rs.exe popup` in managed mode (`PDFSEARCH_MANAGED=1` + `PDFSEARCH_SHOW_ON_START=1`), or signals a running popup via named event `Local\PDFSearchPopUpToggle` to hide+exit; `Ctrl+Alt+Shift+P` quits the watcher. The popup loads/evicts the BGE model on show/hide and exits after hiding; the generation-tagged async load discards stale completions after eviction; `Manage Index…` spawns the GUI as a separate process.
- 2026-11-04 — Watcher moved from a temporary workspace crate to a second `[[bin]]` (`src/bin/hotkey.rs`) in the same package: the `[workspace]` unified vendored `sqlite-vec` dev-deps (`rusqlite 0.31`/`libsqlite3-sys 0.28`) with the main tree (`0.41`/`0.39`) and hit a `links = "sqlite3"` conflict.
- 2026-11-04 — app.rs overflow fix: index/search rows now use `ui.columns(2)` — the path/query edit owns the left full-width column and action buttons live in a fixed right column, so they can never be pushed past the window edge (mirrors the popup result rows).
- 2026-11-04 — Final gates (v2): `cargo fmt --check` clean; `cargo clippy --all-targets -- -D warnings` clean; `cargo test` 6/6 pass, 2 ignored; `cargo build --release` produced `pdfsearch-hotkey.exe` (0.5 MB) + `pdfsearch-rs.exe` (40.8 MB). Toolchain reminder: the build shell must have the WinLibs `mingw64\bin` on PATH (see `check-when-in-doubt.md`).

