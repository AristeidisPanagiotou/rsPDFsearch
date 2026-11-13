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
}
