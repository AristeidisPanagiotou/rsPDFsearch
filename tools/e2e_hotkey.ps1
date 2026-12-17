# E2E verification for the single-process watcher/session lifecycle.
# SendInput is blocked on this station, so we post the same WM_APP_* messages
# the keyboard hook posts to the watcher thread. The thread id is read from
# pdfsearch.log, which the watcher writes when it becomes resident.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# --- 0. prep: clean slate ------------------------------------------------
Get-Process -Name pdfsearch -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 800
$env:PDFSEARCH_MODEL_DIR = "$root\models\bge-m3-int8"
$env:PDFSEARCH_RERANK_MODEL_DIR = "$root\models\jina-reranker-v2-int8"
Remove-Item Env:PDFSEARCH_SHOW_ON_START -ErrorAction SilentlyContinue
$scratchDb = Join-Path $env:TEMP ("rspdf_hotkey_db_" + $PID + ".db")
$env:PDFSEARCH_DB = $scratchDb
# The indexer writes progress lines to stderr, which PowerShell 5.1 turns
# into terminating errors under $ErrorActionPreference='Stop'.
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& "$root\target\release\pdfsearch.exe" index "$root\testdata\rerank_corpus" | Out-Null
$ErrorActionPreference = $prevEAP
$log = "$root\dist\pdfsearch.log"
Remove-Item -LiteralPath $log -ErrorAction SilentlyContinue

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class PT {
    [DllImport("user32.dll", SetLastError=true)]
    public static extern bool PostThreadMessageW(uint idThread, uint Msg, UIntPtr wParam, IntPtr lParam);
}
"@
function Send-AppMessage([uint32]$threadId, [uint32]$msg) {
    return [PT]::PostThreadMessageW($threadId, $msg, [UIntPtr]::Zero, [IntPtr]::Zero)
}
function Get-WatcherThread {
    for ($i = 0; $i -lt 40; $i++) {
        if (Test-Path $log) {
            $line = Get-Content $log | Select-String 'watcher: resident \(thread (\d+)\)' | Select-Object -Last 1
            if ($line) { return [uint32]$line.Matches[0].Groups[1].Value }
        }
        Start-Sleep -Milliseconds 250
    }
    throw "watcher thread id not found in $log"
}
function Count-LogLine([string]$pattern) {
    if (-not (Test-Path $log)) { return 0 }
    return (Get-Content $log | Select-String $pattern).Count
}

# --- 1. start the single exe as watcher -----------------------------------
$proc = Start-Process -FilePath "$root\dist\pdfsearch.exe" -WorkingDirectory $root -PassThru
Start-Sleep -Seconds 2
Write-Host "WATCHER_RESIDENT=$(-not $proc.HasExited) (pid $($proc.Id))"
$tid = Get-WatcherThread
Start-Sleep -Milliseconds 300
Write-Host "WATCHER_THREAD=$tid"
Write-Host "NO_SESSION_ON_START=$((Count-LogLine 'session started: monolith loaded') -eq 0)"

# --- 2. hotkey toggle -> load monolith, open popup -------------------------
Write-Host "TOGGLE_POSTED=$(Send-AppMessage $tid 0x8001)"
Start-Sleep -Seconds 6
Write-Host "SESSION_STARTED=$((Count-LogLine 'session started: monolith loaded') -eq 1)"
Write-Host "SAME_PROCESS=$(-not $proc.HasExited)"

# --- 3. hotkey toggle again -> unload monolith, watcher stays resident ------
Write-Host "TOGGLE2_POSTED=$(Send-AppMessage $tid 0x8001)"
Start-Sleep -Seconds 3
Write-Host "SESSION_ENDED=$((Count-LogLine 'session ended: monolith unloaded') -eq 1)"
Write-Host "WATCHER_SURVIVED_SESSION_END=$(-not $proc.HasExited)"

# --- 4. next hotkey -> fresh session, same process --------------------------
Write-Host "TOGGLE3_POSTED=$(Send-AppMessage $tid 0x8001)"
Start-Sleep -Seconds 6
Write-Host "SESSION_RELOADED=$((Count-LogLine 'session started: monolith loaded') -eq 2)"
Write-Host "STILL_SAME_PROCESS=$(-not $proc.HasExited)"

# --- 5. quit chord -> process exits ----------------------------------------
Write-Host "QUIT_POSTED=$(Send-AppMessage $tid 0x8002)"
Start-Sleep -Seconds 4
$proc.Refresh()
Write-Host "QUIT_PROCESS_GONE=$($proc.HasExited)"

# --- 6. second launch: log truncates to a single session header -------------
$proc2 = Start-Process -FilePath "$root\dist\pdfsearch.exe" -WorkingDirectory $root -PassThru
Start-Sleep -Seconds 2
$tid2 = Get-WatcherThread
Write-Host "TOGGLE_S2_POSTED=$(Send-AppMessage $tid2 0x8001)"
Start-Sleep -Seconds 6
Write-Host "LOG_HEADERS_AFTER_SECOND_SESSION=$(Count-LogLine 'session started: monolith loaded') (expect 1)"
Write-Host "QUIT_S2_POSTED=$(Send-AppMessage $tid2 0x8002)"
Start-Sleep -Seconds 4

Write-Host "=== processes left ==="
Get-Process -Name pdfsearch -ErrorAction SilentlyContinue | Select-Object ProcessName, Id | Format-Table -AutoSize | Out-String -Width 80
