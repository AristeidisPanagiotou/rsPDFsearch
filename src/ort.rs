//! Process-wide ONNX Runtime environment. ORT allows only one environment per
//! process, so both the bge-m3 encoder and the Jina reranker must share the
//! same one (created lazily on first use).

use std::sync::OnceLock;

use anyhow::anyhow;
use ort::environment::Environment;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

/// Return the single process-wide ORT environment, initializing it once on
/// first use.
pub fn acquire() -> anyhow::Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let lib = crate::config::find_ort_dylib().ok_or_else(|| {
        anyhow!("onnxruntime.dll not found (set ORT_DYLIB_PATH or place it next to the executable)")
    })?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);
    let pool = ort::environment::GlobalThreadPoolOptions::default()
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("setting intra-op threads: {e}"))?;
    let env = ort::init_from(&lib)
        .map_err(|e| anyhow!("loading onnxruntime from {}: {e}", lib.display()))?
        // CPU thread pool for ONNX intra-op parallelism (both models). Keep it
        // modest: 4 threads give most of the speedup without starving the app.
        .with_global_thread_pool(pool)
        .build()
        .map_err(|e| anyhow!("initializing onnxruntime: {e}"))?;
    Ok(ORT_ENV.get_or_init(move || env))
}

/// Point `ORT_DYLIB_PATH` at the ONNX Runtime DLL for tests. Test binaries run
/// from `target/<profile>/deps/`, where the build script's copy lives one
/// directory up (`target/<profile>/onnxruntime.dll`). Tests that load models
/// must call this first so they don't depend on which other test set the env
/// var earlier in the same process.
pub fn ensure_test_ort_dylib() {
    if std::env::var("ORT_DYLIB_PATH").is_ok_and(|p| !p.is_empty()) {
        return;
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|p| p.to_path_buf()));
    let mut found = None;
    if let Some(dir) = &exe_dir {
        let here = dir.join("onnxruntime.dll");
        if here.is_file() {
            found = Some(here);
        } else if let Some(parent) = dir.parent() {
            let up = parent.join("onnxruntime.dll");
            if up.is_file() {
                found = Some(up);
            }
        }
    }
    if let Some(lib) = found {
        // SAFETY: test setup runs single-threaded before any model thread reads
        // this variable.
        unsafe { std::env::set_var("ORT_DYLIB_PATH", lib) };
    }
}
