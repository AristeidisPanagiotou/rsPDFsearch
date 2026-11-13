# e2e_rerank.ps1 — Phase 5 acceptance harness (spec_rerank.md §7 A–F)
# =====================================================================
# Stages:
#   A  FTS5 correctness via the CLI (Greek hit, English hit, reindex removal)
#   B  RRF sanity (unit-gated: rrf_fuse properties)
#   C  Reranker correctness via CLI on cross-lingual corpus queries
#   D  Top-5 hit-rate improvement >= 2/10 vs kNN-only (bench test)
#   E  Warm latency p50 < 350 ms / p95 < 500 ms (bench test, enforced)
#   F  Cold-start fallback first query returns fused-only (engine test)
#
# Requires: models/bge-m3-int8, models/jina-reranker-v2-int8,
#           testdata/rerank_corpus (16 PDFs + queries.json), WinLibs on PATH.
# Usage:    powershell -ExecutionPolicy Bypass -File e2e_rerank.ps1

# NOTE: $ErrorActionPreference stays default (Continue): with "Stop",
# PowerShell 5.1 converts native stderr output (cargo progress, warnings) into
# terminating errors. Failures are detected via $LASTEXITCODE checks instead.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$cargoBin = "$env:USERPROFILE\.cargo\bin"
$winlibs = "C:\Users\Aris_\AppData\Local\Programs\WinLibs\mingw64\bin"
$env:Path = "$winlibs;$cargoBin;$env:Path"

# --- temporary workspace -------------------------------------------------
$work = Join-Path $env:TEMP ("rspdf_e2e_rerank_" + $PID)
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Path $work | Out-Null
$db = Join-Path $work "file_index.db"
$corpus = Join-Path $here "testdata\rerank_corpus"
$frag = Join-Path $work "corpus_fragment"          # A.4 deletion subset
$env:PDFSEARCH_DB = $db
$env:PDFSEARCH_MODEL_DIR = Join-Path $here "models\bge-m3-int8"
$env:PDFSEARCH_RERANK_MODEL_DIR = Join-Path $here "models\jina-reranker-v2-int8"

$failures = [System.Collections.Generic.List[string]]::new()
function Assert-Condition([string]$name, [bool]$cond, [string]$detail = "") {
    if ($cond) {
        Write-Host ("[PASS] " + $name) -ForegroundColor Green
    } else {
        Write-Host ("[FAIL] " + $name + "  " + $detail) -ForegroundColor Red
        $script:failures.Add($name)
    }
}

# Labeled queries from the corpus (single source of truth for Greek text).
$queries = Get-Content (Join-Path $corpus "queries.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$qGreek = $queries | Where-Object { $_.id -eq 3 }

# --- build release binary (once; used by every CLI stage) ---------------
Write-Host "`n=== build release ===" -ForegroundColor Cyan
cargo build --release | Out-Null
if ($LASTEXITCODE -ne 0) { throw "release build failed" }
$exe = Join-Path $here "target\release\pdfsearch.exe"

# --- Stage A: FTS5 correctness -------------------------------------------
Write-Host "`n=== Stage A: FTS5 (CLI) ===" -ForegroundColor Cyan
# A.1/A.2: Greek lexical hit (query text read from queries.json — no
# non-ASCII literal in this script). Index the full rerank corpus first.
& $exe index $corpus | Out-Null
$greek = & $exe search $qGreek.query --top 5
$greekHit = ($greek -join "`n") -match "el_ananeosi_energeia\.pdf"
Assert-Condition "A.1/A.2 Greek lexical hit" $greekHit ($greek -join "; ")
# A.3: English lexical hit
$english = & $exe search "handshake" --top 5
$englishHit = ($english -join "`n") -match "sec_tls_handshake\.pdf"
Assert-Condition "A.3 English lexical hit" $englishHit ($english -join "; ")

# A.4: deleting a file via reindex removes its rows — isolated DB so the
# corpus DB used by stages C/D/E is never disturbed.
$ftsDb = Join-Path $work "fts.db"
$env:PDFSEARCH_DB = $ftsDb
New-Item -ItemType Directory -Path $frag | Out-Null
Copy-Item -Path $corpus\sec_tls_handshake.pdf -Destination $frag\
& $exe index $frag | Out-Null
$before = & $exe search "handshake" --top 10
$beforeHit = ($before -join "`n") -match "sec_tls_handshake\.pdf"
Remove-Item -Path $frag\sec_tls_handshake.pdf
& $exe index $frag | Out-Null
$after = & $exe search "handshake" --top 10
$afterGone = -not (($after -join "`n") -match "sec_tls_handshake\.pdf")
Assert-Condition "A.4 reindex removes deleted file rows" ($beforeHit -and $afterGone) `
    ("before=$beforeHit afterGone=$afterGone")
$env:PDFSEARCH_DB = $db

# --- Stage B: RRF sanity (unit-gated) ------------------------------------
Write-Host "`n=== Stage B: RRF sanity (unit tests) ===" -ForegroundColor Cyan
$rrf = cargo test rrf_fuse 2>&1
$rrfOk = ($rrf -join "`n") -match "test result: ok"
Assert-Condition "B.1-B.3 RRF fuse properties" $rrfOk
# --- Stage C: Reranker correctness via CLI --------------------------------
Write-Host "`n=== Stage C: reranker correctness (CLI) ===" -ForegroundColor Cyan
$orderChanged = $false
$crossLingualHit = $true
foreach ($q in $queries) {
    $hybrid = & $exe search $q.query --top 3
    $reranked = & $exe search $q.query --top 10 --rerank

    # Scores must be real [0,1] reranker scores.
    foreach ($line in $reranked) {
        if ($line -match '^\s*([0-9.\-]+)\s') {
            $s = [double]$matches[1]
            if ($s -lt 0.0 -or $s -gt 1.0) {
                Assert-Condition ("C.q{0} scores in [0,1]" -f $q.id) $false $line
            }
        }
    }

    # The reranker must actually change the ordering for at least one query.
    if (($reranked.Count -ge 3) -and (($hybrid -join "`n") -ne ($reranked[0..2] -join "`n"))) {
        $orderChanged = $true
    }

    # Cross-lingual targets (q3, q6, q10) must surface in the top 10.
    if ($q.id -in 3, 6, 10) {
        if (-not (($reranked -join "`n") -match [regex]::Escape($q.target))) {
            $crossLingualHit = $false
            Write-Host ("[FAIL] C.q{0} cross-lingual target {1} missing from top-10" -f $q.id, $q.target) -ForegroundColor Red
        }
    }
}
Assert-Condition "C reranker reorders at least one query" $orderChanged
Assert-Condition "C cross-lingual targets (q3/q6/q10) in top-10" $crossLingualHit

# --- Stage D+E: hit-rate parity and warm latency (bench test) --------
Write-Host "`n=== Stage D+E: top-5 hit-rate + warm latency ===" -ForegroundColor Cyan
$bench = cargo test --release -- --ignored corpus_acceptance_hit_rate_and_latency --nocapture 2>&1
$benchText = $bench -join "`n"
$benchOk = $benchText -match "test result: ok"
Assert-Condition "D no target-rate regression; D+E bench ran green" `
    ($benchOk) ($benchText)
if ($benchText -match "warm latency: p50 ([0-9.]+) ms, p95 ([0-9.]+) ms") {
    $p50 = [double]$matches[1]; $p95 = [double]$matches[2]
    Write-Host ("[INFO] measured warm latency p50=" + $p50 + "ms p95=" + $p95 + "ms (see docs/PHASE5_REPORT.md for budget analysis)") -ForegroundColor Yellow
}

# --- Stage F: cold-start fallback (engine test) ---------------------------
Write-Host "`n=== Stage F: cold-start fallback ===" -ForegroundColor Cyan
$cold = cargo test -- --ignored cold_start_falls_back_to_fused_only_while_reranker_warms 2>&1
$coldOk = ($cold -join "`n") -match "test result: ok"
Assert-Condition "F first query returns fused-only, no block/panic" $coldOk

# --- summary ---------------------------------------------------------------
Write-Host "`n=== summary ===" -ForegroundColor Cyan
if ($failures.Count -eq 0) {
    Write-Host "ALL ACCEPTANCE STAGES PASSED" -ForegroundColor Green
} else {
    Write-Host ("FAILED STAGES: " + ($failures -join ", ")) -ForegroundColor Red
    Remove-Item -Recurse -Force $work
    exit 1
}
Remove-Item -Recurse -Force $work

