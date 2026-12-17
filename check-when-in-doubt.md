# Check-when-in-doubt — toolchain paths & build gotchas

This file records the exact tool locations and failure modes for building **rsPDFsearch**
on this machine (`win32`, `x86_64-pc-windows-gnu`). When a build suddenly stops working,
start here before changing code.

## The short version

Everything *was* working because the interactive terminal (VS Code / normal shell) inherits
the **user PATH**. The non-interactive tool shell used for automations does **not** include
user PATH entries, so it cannot find `cargo`, `rustc`, or the real MinGW `gcc`. The fix is
always to prepend the paths below to `$env:Path` in the shell you are building from.

## Tool locations (do not rely on PATH)

| Tool | Location |
| --- | --- |
| `cargo.exe`, `rustc.exe`, `rustup.exe`, `rustfmt`, `clippy-driver` | `C:\Users\Aris_\.cargo\bin` |
| Rust GNU toolchain (active default) | `C:\Users\Aris_\.rustup\toolchains\stable-x86_64-pc-windows-gnu` |
| Rust MSVC toolchain (installed, not default) | `C:\Users\Aris_\.rustup\toolchains\stable-x86_64-pc-windows-msvc` |
| MinGW-w64 gcc (WinLibs, full compiler) | `C:\Users\Aris_\AppData\Local\Programs\WinLibs\mingw64\bin` |
| rustup's bundled `gcc.exe` (linker wrapper only, **not a compiler**) | `C:\Users\Aris_\.rustup\toolchains\stable-x86_64-pc-windows-gnu\lib\rustlib\x86_64-pc-windows-gnu\bin\self-contained\x86_64-w64-mingw32-gcc.exe` |

> The rustup `rust-mingw` component only ships a *linking* driver named `gcc.exe`.
> It has **no `cc1`**, so it cannot compile C. If `cc` finds it (because WinLibs is
> missing from PATH), builds of the vendored `sqlite-vec` / `libsqlite3-sys` C sources
> fail with `fatal error: cannot execute 'cc1': No such file or directory`.

## Command pattern that always works

```powershell
$env:Path = "C:\Users\Aris_\AppData\Local\Programs\WinLibs\mingw64\bin;" + $env:Path
$env:Path = "C:\Users\Aris_\.cargo\bin;" + $env:Path

cargo fmt --all -- --check
cargo check --bins
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

- Do **not** hard-code `CC` to the rustup self-contained `gcc.exe`; let `cc` find the
  WinLibs compiler via PATH.
- `cargo fmt --all` will also try to format vendored `third_party/...` crates; use
  `cargo fmt -- --check` (no `--all`) if you want to avoid touching vendor code.

## Known build failure signatures

| Symptom | Cause | Fix |
| --- | --- | --- |
| `'cargo' is not recognized` | `C:\Users\Aris_\.cargo\bin` not on PATH | prepend `.cargo\bin` |
| `Compiler family detection failed ... failed to find tool "gcc.exe"` | WinLibs bin not on PATH | prepend `...\WinLibs\mingw64\bin` |
| `cannot execute 'cc1': No such file or directory` | `cc` found rustup's stub gcc | same as above |
| `error: expected identifier, found reserved keyword 'gen'` | Rust 2024 reserves `gen` | rename to `generation` (see `src/popup.rs`) |
| `links to the native library 'sqlite3' ... conflicts` | workspace pulled vendored dev-deps | keep the project a **single package** with one binary; the watcher is the `src/watcher.rs` module, not a separate crate or `[[bin]]` |

## Why the workspace was reverted

A temporary `[workspace]` (members `.` + `watcher`) caused Cargo to unify the vendored
`sqlite-vec` **dev-dependencies** (`rusqlite 0.31` → `libsqlite3-sys 0.28`) with the main
app's `rusqlite 0.41` → `libsqlite3-sys 0.39`, producing a `links = "sqlite3"` conflict.
The watcher is now a module (`src/watcher.rs`) inside the one binary, which keeps one
Cargo.lock and one dependency graph.

## Runtime DLLs (since 2026-11-12)

`build.rs` now copies ONNX Runtime (`third_party/onnxruntime/bin/`), `pdfium.dll`
(`third_party/pdfium/`), and the MinGW GCC runtime DLLs (`libstdc++-6.dll`,
`libwinpthread-1.dll`, `libgcc_s_seh-1.dll` from
`third_party/mingw-runtime/`) next to every built executable — no manual
placement and no PATH requirement at runtime. `libstdc++-6.dll` itself links
`libgcc_s_seh-1.dll`, so all three travel together. Refresh the bundle with
`refresh_dist.ps1`; `verify_portable.ps1` checks relocation-safety.

## Related environment notes

- User PATH already includes: `C:\Users\Aris_\AppData\Local\Programs\WinLibs\mingw64\bin`
  and `C:\ProgramData\chocolatey\bin`.
- Chocolatey needs admin for installs (`C:\ProgramData\chocolatey` is not writable from a
  non-elevated shell).
- winget user-scope packages land in `C:\Users\Aris_\AppData\Local\Programs` and
  `C:\Users\Aris_\AppData\Local\Microsoft\WinGet\Packages`.
