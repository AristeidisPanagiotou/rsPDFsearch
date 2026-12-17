# verify_portable.ps1 — prove dist/ is fully self-contained (relocation-safe).
# =============================================================================
# Strategy: stage the bundle in a temp "relocated" folder whose contents are a
# mix of real copies (small files) and directory junctions (models — avoids
# duplicating ~870 MB while preserving identical directory-layout semantics).
# Then run from that staged folder with every PDFSEARCH_*/ORT_DYLIB_PATH
# override cleared and APPDATA redirected, and assert:
#   1. model + ORT resolve via the exe-dir probe (index a tiny dir), and
#   2. the SQLite DB is created next to the exe (not in cwd), and
#   3. the single executable starts resident as the hotkey watcher.
#
# Usage: powershell -ExecutionPolicy Bypass -File tools\verify_portable.ps1

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $PSScriptRoot
Set-Location $here

$dist = Join-Path $here "dist"
if (-not (Test-Path (Join-Path $dist "pdfsearch.exe"))) { throw "dist/pdfsearch.exe missing -- run tools\refresh_dist.ps1 first" }
foreach ($need in @("models\bge-m3-int8\onnx\model_int8.onnx", "models\jina-reranker-v2-int8\onnx\model_int8.onnx", "onnxruntime.dll", "onnxruntime_providers_shared.dll", "pdfium.dll", "libstdc++-6.dll", "libwinpthread-1.dll", "libgcc_s_seh-1.dll")) {
    if (-not (Test-Path (Join-Path $dist $need))) { throw "dist missing component: $need" }
}

$work = Join-Path $env:TEMP ("rspdf_portable_" + $PID)
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Path $work | Out-Null
$stage = Join-Path $work "bundle"
New-Item -ItemType Directory -Path $stage | Out-Null

$oldAppData = $env:APPDATA
try {
    # --- stage the relocated bundle ----------------------------------------
    foreach ($item in Get-ChildItem $dist -Force) {
        if ($item.PSIsContainer) {
            # Directories (models/...) -> junction, same layout semantics as a copy.
            New-Item -ItemType Junction -Path (Join-Path $stage $item.Name) -Target $item.FullName | Out-Null
        } else {
            Copy-Item -LiteralPath $item.FullName -Destination $stage
        }
    }

    # --- neutral environment ------------------------------------------------
    Remove-Item Env:PDFSEARCH_DB -ErrorAction SilentlyContinue
    Remove-Item Env:PDFSEARCH_MODEL_DIR -ErrorAction SilentlyContinue
    Remove-Item Env:PDFSEARCH_RERANK_MODEL_DIR -ErrorAction SilentlyContinue
    Remove-Item Env:PDFSEARCH_SHOW_ON_START -ErrorAction SilentlyContinue
    Remove-Item Env:ORT_DYLIB_PATH -ErrorAction SilentlyContinue
    $appdata = Join-Path $work "appdata"
    New-Item -ItemType Directory -Path $appdata | Out-Null
    $env:APPDATA = $appdata

    $exe = Join-Path $stage "pdfsearch.exe"

    # --- 1. index a tiny dir: model + ORT resolve via exe-dir probe ---------
    $seed = Join-Path $work "seed"
    New-Item -ItemType Directory -Path $seed | Out-Null
    Set-Content -Path (Join-Path $seed "empty.txt") -Value "placeholder"
    Write-Host "=== portable run: index from staged bundle (cwd=$work) ===" -ForegroundColor Cyan
    $out = & $exe index $seed 2>&1
    if ($LASTEXITCODE -ne 0) { throw "portable index failed:`n$out" }
    Write-Host "INDEX_OK (model + ORT resolved from exe dir)"

    # --- 2. DB must be created next to the staged exe (not in cwd) ---------
    $dbCreated = Test-Path (Join-Path $stage "file_index.db")
    Write-Host "DB_NEXT_TO_EXE=$dbCreated"
    if (-not $dbCreated) { throw "DB was not created next to the exe" }

    # --- 3. search against the local DB (end-to-end on the portable layout) --
    $res = & $exe search "nothing" --top 3 2>&1
    if ($LASTEXITCODE -ne 0) { throw "portable search failed:`n$res" }
    Write-Host "SEARCH_OK"

    # --- 4. single exe starts resident as the watcher ------------------------
    $w = Start-Process -FilePath $exe -WorkingDirectory $work -PassThru
    Start-Sleep -Seconds 2
    Write-Host "WATCHER_RESIDENT=$(-not $w.HasExited)"
    if ($w.HasExited) { throw "watcher exited instead of staying resident" }
    Stop-Process -Id $w.Id -Force -ErrorAction SilentlyContinue

    Write-Host "PORTABLE VERIFICATION PASSED" -ForegroundColor Green
}
finally {
    $env:APPDATA = $oldAppData
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
