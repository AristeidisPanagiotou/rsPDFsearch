# E2E verification for the 2-process monolith refactor.
# The keyboard hook itself cannot be exercised here (SendInput is blocked in
# this environment), so we post the exact same WM_APP_* messages the hook
# would post to the watcher's message queue (0x8001 = toggle, 0x8002 = quit).
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\Aris_\Downloads\cline-demo\Projects\rsPDFsearch'
Set-Location $root

# --- 0. prep: clean slate ------------------------------------------------
Get-Process -Name pdfsearch, pdfsearch-hotkey -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 800
$env:PDFSEARCH_MODEL_DIR = "$root\models\bge-m3-int8"
$env:PDFSEARCH_RERANK_MODEL_DIR = "$root\models\jina-reranker-v2-int8"
# Build a fresh scratch index at runtime so the dist bundle stays clean.
$scratchDb = Join-Path $env:TEMP ("rspdf_hotkey_db_" + $PID + ".db")
$env:PDFSEARCH_DB = $scratchDb
# The indexer writes progress lines to stderr, which PowerShell 5.1 turns
# into terminating errors under $ErrorActionPreference='Stop' (same caveat
# as e2e_rerank.ps1), so relax it just for the seed call.
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& "$root\target\release\pdfsearch.exe" index "$root\testdata\rerank_corpus" | Out-Null
$ErrorActionPreference = $prevEAP
Remove-Item -LiteralPath "$root\dist\pdfsearch.log" -ErrorAction SilentlyContinue

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class PT {
    [DllImport("user32.dll", SetLastError=true)]
    public static extern bool PostThreadMessageW(uint idThread, uint Msg, UIntPtr wParam, IntPtr lParam);
}
"@
function Send-AppMessage([int]$procId, [uint32]$msg) {
    $proc = Get-Process -Id $procId -ErrorAction Stop
    foreach ($t in $proc.Threads) {
        if ([PT]::PostThreadMessageW([uint32]$t.Id, $msg, [UIntPtr]::Zero, [IntPtr]::Zero)) { return $true }
    }
    return $false
}

# --- 1. start watcher -------------------------------------------------------
$w = Start-Process -FilePath "$root\dist\pdfsearch-hotkey.exe" -WorkingDirectory $root -PassThru
Start-Sleep -Seconds 2
Write-Host "WATCHER_RESIDENT=$(-not $w.HasExited) (pid $($w.Id))"

# --- 2. toggle -> spawn monolith popup --------------------------------------
Write-Host "TOGGLE_POSTED=$(Send-AppMessage $w.Id 0x8001)"
Start-Sleep -Seconds 5
$mono = Get-Process -Name pdfsearch -ErrorAction SilentlyContinue
Write-Host "MONOLITH_SPAWNED=$([bool]$mono) pid=$($mono.Id)"
$log = "$root\dist\pdfsearch.log"
$hasHeader = (Test-Path $log) -and ((Get-Content $log | Select-String 'session started').Count -ge 1)
Write-Host "LOG_HEADER_AFTER_SPAWN=$hasHeader"

# --- 3. toggle again: hides, process stays resident ---------------------------
$before = (Get-Process -Name pdfsearch -ErrorAction SilentlyContinue).Id
Write-Host "TOGGLE2_POSTED=$(Send-AppMessage $w.Id 0x8001)"
Start-Sleep -Seconds 3
$after = (Get-Process -Name pdfsearch -ErrorAction SilentlyContinue).Id
Write-Host "TOGGLE_HIDE_KEPT_RESIDENT=$($before -and ($before -eq $after))"

# --- 3b. monolith self-closes (file-open) -> watcher survives, re-spawns -----
# Fix: choosing a file CLOSES the monolith (previously it hid). We cannot click
# the GUI in this station (SendInput blocked), so we emulate the self-close by
# terminating the monolith and verify the watcher stays resident and re-spawns
# the monolith on the next toggle. The exact file-open route is pinned by the
# unit test open_selected_closes_popup in src/popup.rs.
Stop-Process -Name pdfsearch -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
$selfClosed = -not [bool](Get-Process -Name pdfsearch -ErrorAction SilentlyContinue)
Write-Host "MONOLITH_SELF_CLOSED=$selfClosed"
Write-Host "WATCHER_SURVIVED_MONOLITH_EXIT=$(-not $w.HasExited)"
Write-Host "TOGGLE_REPOSTED=$(Send-AppMessage $w.Id 0x8001)"
Start-Sleep -Seconds 5
$mono2 = Get-Process -Name pdfsearch -ErrorAction SilentlyContinue
Write-Host "TOGGLE_RE_SPAWNS_MONOLITH=$([bool]$mono2)"

# --- 4. quit -> both processes exit ------------------------------------------
Write-Host "QUIT_POSTED=$(Send-AppMessage $w.Id 0x8002)"
Start-Sleep -Seconds 5
$monoLeft = [bool](Get-Process -Name pdfsearch -ErrorAction SilentlyContinue)
$wRef = Get-Process -Id $w.Id -ErrorAction SilentlyContinue
Write-Host "QUIT_MONOLITH_GONE=$(-not $monoLeft)"
Write-Host "QUIT_WATCHER_GONE=$(-not $wRef)"

# --- 5. second session: log must truncate (single header) ----------------------
$w2 = Start-Process -FilePath "$root\dist\pdfsearch-hotkey.exe" -WorkingDirectory $root -PassThru
Start-Sleep -Seconds 2
Write-Host "TOGGLE_S2_POSTED=$(Send-AppMessage $w2.Id 0x8001)"
Start-Sleep -Seconds 5
$headers = (Get-Content $log | Select-String 'session started').Count
Write-Host "LOG_HEADERS_AFTER_SECOND_SESSION=$headers (expect 1)"
Write-Host "QUIT_S2_POSTED=$(Send-AppMessage $w2.Id 0x8002)"
Start-Sleep -Seconds 5

Write-Host "=== final log ==="
Get-Content $log
Write-Host "=== processes left ==="
Get-Process -Name pdfsearch, pdfsearch-hotkey -ErrorAction SilentlyContinue | Select-Object ProcessName, Id | Format-Table -AutoSize | Out-String -Width 80
