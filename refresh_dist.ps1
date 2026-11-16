# refresh_dist.ps1 — rebuild release and publish a fully self-contained dist/ bundle.
# =============================================================================
# The bundle includes: both executables, ONNX Runtime DLLs, pdfium.dll, the
# MinGW GCC runtime DLLs, and both model folders — nothing is resolved via PATH
# or the repo tree at runtime.
#
# Usage: powershell -ExecutionPolicy Bypass -File refresh_dist.ps1

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

# --- toolchain --------------------------------------------------------------
$env:Path = "C:\Users\Aris_\AppData\Local\Programs\WinLibs\mingw64\bin;" + $env:Path
$env:Path = "C:\Users\Aris_\.cargo\bin;" + $env:Path

# --- rebuild release --------------------------------------------------------
Write-Host "=== cargo build --release ===" -ForegroundColor Cyan
# PS 5.1: native stderr becomes a terminating NativeCommandError under
# $ErrorActionPreference='Stop' (even with 2>&1). Let cmd merge streams so
# cargo's warnings are plain text; the exit code below still gates on failure.
& cmd /c "cargo build --release 2>&1"
if ($LASTEXITCODE -ne 0) { throw "release build failed" }

$rel = Join-Path $here "target\release"
$dist = Join-Path $here "dist"

# --- reset dist/ ------------------------------------------------------------
Write-Host "=== resetting dist/ ===" -ForegroundColor Cyan
if (Test-Path $dist) {
    Get-ChildItem $dist -Force | Remove-Item -Recurse -Force
} else {
    New-Item -ItemType Directory -Path $dist | Out-Null
}

# --- binaries + runtime DLLs ------------------------------------------------
$binaries = @(
    "pdfsearch.exe",
    "pdfsearch-hotkey.exe",
    "onnxruntime.dll",
    "onnxruntime_providers_shared.dll",
    "pdfium.dll",
    "libstdc++-6.dll",
    "libwinpthread-1.dll",
    "libgcc_s_seh-1.dll"
)
foreach ($f in $binaries) {
    $src = Join-Path $rel $f
    if (-not (Test-Path $src)) { throw "missing release artifact: $src" }
    Copy-Item -LiteralPath $src -Destination $dist
    Write-Host "  copied $f"
}

# --- models -----------------------------------------------------------------
$models = @(
    @{ name = "bge-m3-int8";            sub = "models\bge-m3-int8";                files = @("config.json", "tokenizer.json", "onnx\model_int8.onnx") },
    @{ name = "jina-reranker-v2-int8"; sub = "models\jina-reranker-v2-int8"; files = @("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "onnx\model_int8.onnx") }
)
foreach ($m in $models) {
    $src = Join-Path $here $m.sub
    if (-not (Test-Path $src)) { throw "model source missing: $src" }
    foreach ($f in $m.files) {
        if (-not (Test-Path (Join-Path $src $f))) { throw "$($m.name): missing $f" }
    }
    $dst = Join-Path $dist $m.sub
    New-Item -ItemType Directory -Path $dst -Force | Out-Null
    # Copy contents (not the folder itself) so $dst holds the model root.
    Copy-Item -Path (Join-Path $src '*') -Destination $dst -Recurse -Force
    # Drop HuggingFace cache if the copy dragged it along.
    $cache = Join-Path $dst ".cache"
    if (Test-Path $cache) { Remove-Item -Recurse -Force $cache }
    Write-Host "  copied $($m.name)"
}

# --- summary ----------------------------------------------------------------
$size = (Get-ChildItem $dist -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("=== dist ready: {0:N1} MB ===" -f $size) -ForegroundColor Green
Write-Host "Run .\verify_portable.ps1 to prove the bundle runs outside the repo tree."
