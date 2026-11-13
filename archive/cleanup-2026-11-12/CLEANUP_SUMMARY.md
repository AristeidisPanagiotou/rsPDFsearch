# Repo Cleanup Summary — 2026-11-12

**Status:** ✅ Complete (safe-mode whole-repo sweep)

## Actions taken

| # | Item | Detail | Space |
|---|------|--------|-------|
| 1 | Deleted `target/debug/` | Regenerable build cache (incremental debug artifacts); release profile untouched so validation stayed fast | **26,236 MB** |
| 2 | Removed unused `global-hotkey` dependency | Watcher moved to raw Win32 low-level hook (`src/bin/hotkey.rs`); crate referenced nowhere in code; removed from `Cargo.toml` with rationale comment | — |
| 3 | Fixed README test-count drift | "29 unit tests" → "72 unit tests pass + 8 ignored real-model tests" | — |
| 4 | Annotated spec.md §9 | Implemented hotkey/UI approach differs from spec text; added superseded note | — |
| 5 | Created this report + `archive/cleanup-2026-11-12/` | — | — |

## Verified-keep (not junk)

- `target/release/` (6,502 MB) — used by `dist/` bundle + e2e harness; full `cargo clean` would reclaim it, at the cost of a rebuild.
- `dist/` bundle (incl. `file_index.db`, `onnxruntime.dll`, `pdfium.dll`) — distributable artifact.
- `examples/*` probes — all tooling (`pdfium_bind_probe` referenced by README; `index_ram_probe` RAM measurement; rest diagnostics).
- `ref_vector.npy` — consumed by ignored encoder-parity test.
- `archive/cleanup-2026-11-06/` — evidence from prior cleanup (build_status.md, legacy python, sample DB).
- `egui-wgpu` dep — intentionally pinned with `default-features = false` to keep AccessKit out (WER crash); not removable.
- Mod `models/`, `testdata/`, `third_party/` — runtime content.

## Validation

| Gate | Result |
|------|--------|
| `cargo fmt --check` | ✅ |
| `cargo clippy --release --all-targets -- -D warnings` | ✅ |
| `cargo test --release --lib` | 72/72 pass, 8 ignored (validation appended) |

## Recommendations

- To reclaim the remaining 6.5 GB build cache at any time: `cargo clean` (rebuild needed before next release).
- No git repo exists in this workspace — consider `git init` so future cleanups have rollback coverage.
- Optional follow-up (unchanged): Windows RSS measurement in `examples/index_ram_probe.rs` for cross-platform compatibility.
