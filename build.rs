//! Copies vendored shared libraries next to the executables being built so they
//! resolve at runtime without PATH reliance or manual placement:
//!   - ONNX Runtime DLLs -> `config::find_ort_dylib()` (<exe dir>/onnxruntime.dll)
//!   - pdfium.dll -> `ocr::bind_pdfium()` (<exe dir>/pdfium.dll)
//!   - MinGW GCC runtime DLLs (libstdc++-6/libwinpthread-1/libgcc_s_seh-1)
//!     -> loaded by the Windows loader beside the exe.
//!
//! Sources of truth: `third_party/*/` subfolders.

use std::fs;
use std::path::{Path, PathBuf};

/// (filename, repo source dir under the manifest root).
const DLLS: &[(&str, &str)] = &[
    ("onnxruntime.dll", "third_party/onnxruntime/bin"),
    (
        "onnxruntime_providers_shared.dll",
        "third_party/onnxruntime/bin",
    ),
    ("pdfium.dll", "third_party/pdfium"),
    ("libstdc++-6.dll", "third_party/mingw-runtime"),
    ("libwinpthread-1.dll", "third_party/mingw-runtime"),
    ("libgcc_s_seh-1.dll", "third_party/mingw-runtime"),
];

/// Resolve the target profile directory from `OUT_DIR`
/// (`<target>/<profile>/build/<pkg>-<hash>/out` -> `<target>/<profile>`).
fn target_profile_dir() -> PathBuf {
    let out = std::env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    let mut p = PathBuf::from(out);
    while let Some(name) = p.file_name().and_then(|n| n.to_str()) {
        if name == "build" {
            let profile = p.parent().expect("profile dir sits above build/");
            return profile.to_path_buf();
        }
        if !p.pop() {
            break;
        }
    }
    // Fallback: manifest/target/$PROFILE.
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "debug".into());
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(profile)
}

/// Minimal VERSIONINFO resource (no icon asset exists yet). Compiled with the
/// MinGW `windres` tool (already required for this GNU toolchain) into an
/// object linked into every bin. This gives both executables CompanyName /
/// FileDescription / ProductName / FileVersion / OriginalFilename, which is a
/// prerequisite for clean code signing and helps SmartScreen/Smart App Control
/// render them as "known" apps.
const VERSION_RC: &str = r#"
1 VERSIONINFO
FILEVERSION 0,1,0,0
PRODUCTVERSION 0,1,0,0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904b0"
        BEGIN
            VALUE "CompanyName", "Aris Panagiotou"
            VALUE "FileDescription", "PDF Search - local semantic search over PDFs"
            VALUE "FileVersion", "0.1.0"
            VALUE "InternalName", "pdfsearch"
            VALUE "LegalCopyright", "MIT OR Apache-2.0"
            VALUE "OriginalFilename", "pdfsearch.exe"
            VALUE "ProductName", "rsPDFsearch"
            VALUE "ProductVersion", "0.1.0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
"#;

#[cfg(all(windows, target_env = "gnu"))]
fn embed_version_info() {
    use std::process::Command;
    // Set PDFSEARCH_SKIP_VERSIONRES=1 to build without version metadata (e.g.
    // when windres is unavailable); we still warn instead of failing so a
    // toolchain quirk never breaks the build silently.
    if std::env::var("PDFSEARCH_SKIP_VERSIONRES").is_ok() {
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    let rc_path = Path::new(&out_dir).join("versioninfo.rc");
    let obj_path = Path::new(&out_dir).join("versioninfo.o");
    if let Err(e) = fs::write(&rc_path, VERSION_RC) {
        println!("cargo:warning=version resource: failed to write rc: {e}");
        return;
    }
    let windres = std::env::var("WINDRES").unwrap_or_else(|_| "windres".into());
    let status = Command::new(&windres)
        .arg("-i")
        .arg(&rc_path)
        .arg("-o")
        .arg(&obj_path)
        .arg("-O")
        .arg("coff")
        .status();
    match status {
        Ok(s) if s.success() => {
            println!("cargo:rustc-link-arg-bins={}", obj_path.display());
        }
        other => {
            println!(
                "cargo:warning=version resource: windres failed ({other:?}); \
                 binaries will ship without version metadata (install MinGW \
                 windres or set WINDRES env var)"
            );
        }
    }
}

#[cfg(all(windows, target_env = "msvc"))]
fn embed_version_info() {
    use std::process::Command;
    if std::env::var("PDFSEARCH_SKIP_VERSIONRES").is_ok() {
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("cargo sets OUT_DIR");
    let rc_path = Path::new(&out_dir).join("versioninfo.rc");
    let res_path = Path::new(&out_dir).join("versioninfo.res");
    if let Err(e) = fs::write(&rc_path, VERSION_RC) {
        println!("cargo:warning=version resource: failed to write rc: {e}");
        return;
    }
    let status = Command::new("rc.exe")
        .arg("/nologo")
        .arg("/fo")
        .arg(&res_path)
        .arg(&rc_path)
        .status();
    match status {
        Ok(s) if s.success() => {
            println!("cargo:rustc-link-arg-bins={}", res_path.display());
        }
        other => {
            println!(
                "cargo:warning=version resource: rc.exe failed ({other:?}); \
                 binaries will ship without version metadata"
            );
        }
    }
}

#[cfg(not(windows))]
fn embed_version_info() {}

fn main() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dst_dir = target_profile_dir();
    for (dll, subdir) in DLLS {
        let src = manifest.join(subdir).join(dll);
        println!("cargo:rerun-if-changed={}", src.display());
        if !src.is_file() {
            println!("cargo:warning=missing vendored DLL: {}", src.display());
            continue;
        }
        let dst = dst_dir.join(dll);
        if let Err(e) = fs::copy(&src, &dst) {
            println!(
                "cargo:warning=failed to copy {} -> {}: {e}",
                src.display(),
                dst.display()
            );
        }
    }
    embed_version_info();
}
