# target_diag.ps1 — collect Windows Defender / SmartScreen / driver evidence on
# the target Windows 11 PC into a single text file for triage.
# =============================================================================
# Run this ON THE MACHINE where the popup is blocked or where the "unsigned
# driver" toast appears:
#   powershell -ExecutionPolicy Bypass -File tools\target_diag.ps1
#
# Outputs target_diag_output.txt next to this script. It captures:
#   - OS/GPU driver identity (Win32_VideoController)
#   - Smart App Control state (registry hint)
#   - Defender AV status (Get-MpComputerStatus)
#   - CodeIntegrity events (blocked drivers / unsigned images: 3033/3077 …)
#   - SmartScreen operational events
#   - Authenticode signature + Mark-of-the-Web status of our exes
#   - WER crash events (for hover-crash correlation)
# =============================================================================

param(
    [string]$OutFile = (Join-Path $PSScriptRoot "target_diag_output.txt")
)

$ErrorActionPreference = 'Continue'
$lines = [System.Collections.Generic.List[string]]::new()
function Add-Line([string]$t) { $lines.Add($t) }

Add-Line "=== target_diag $(Get-Date -Format o) ==="
Add-Line ""
Add-Line "--- OS ---"
Add-Line ((Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber | Out-String).Trim())
Add-Line ""
Add-Line "--- Video controllers (GPU drivers) ---"
Get-CimInstance Win32_VideoController | ForEach-Object {
    Add-Line ("{0} | ver={1} | date={2} | pnp={3}" -f $_.Name, $_.DriverVersion, $_.DriverDate, $_.PNPDeviceID)
}
Add-Line ""
Add-Line "--- Smart App Control (registry hint; no key = off/unavailable) ---"
$sac = Get-ItemProperty -Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\SAC' -ErrorAction SilentlyContinue
if ($sac) { Add-Line ($sac | Out-String | ForEach-Object { $_.Trim() }) } else { Add-Line "no SAC registry key found" }
Add-Line ""
Add-Line "--- Defender AV status ---"
try {
    Get-MpComputerStatus | Select-Object AMRunningMode, AntivirusEnabled, RealTimeProtectionEnabled, IsTamperProtected |
        Format-List | Out-String | ForEach-Object { $t = $_.Trim(); if ($t) { Add-Line $t } }
} catch {
    Add-Line "Get-MpComputerStatus unavailable: $_"
}
Add-Line ""
Add-Line "--- CodeIntegrity events (blocked drivers / unsigned images) ---"
try {
    $ci = Get-WinEvent -FilterHashtable @{ LogName = 'Microsoft-Windows-CodeIntegrity/Operational' } -MaxEvents 40 -ErrorAction Stop
    if ($ci) {
        $ci | ForEach-Object { Add-Line ("[{0}] id={1} {2}" -f $_.TimeCreated, $_.Id, ($_.Message -replace '\s+', ' ')) }
    } else {
        Add-Line "no CodeIntegrity events found (channel empty)"
    }
} catch {
    Add-Line "CodeIntegrity channel unavailable: $($_.Exception.Message)"
}
Add-Line ""
Add-Line "--- SmartScreen operational events ---"
try {
    $ss = Get-WinEvent -FilterHashtable @{ LogName = 'Microsoft-Windows-SmartScreen-Operational' } -MaxEvents 40 -ErrorAction Stop
    if ($ss) {
        $ss | ForEach-Object { Add-Line ("[{0}] id={1} {2}" -f $_.TimeCreated, $_.Id, ($_.Message -replace '\s+', ' ')) }
    } else {
        Add-Line "no SmartScreen operational events found"
    }
} catch {
    Add-Line "SmartScreen channel unavailable: $($_.Exception.Message)"
}
Add-Line ""
Add-Line "--- Signature / MOTW of bundle EXEs (best effort) ---"
foreach ($p in @('pdfsearch.exe')) {
    $full = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "..\dist\$p"
    if (-not (Test-Path $full)) {
        $full = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "..\dist"
        $full = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) $p
    }
    if (Test-Path $full) {
        $sig = Get-AuthenticodeSignature $full
        $signer = if ($sig.SignerCertificate) { $sig.SignerCertificate.Subject } else { '(none)' }
        Add-Line ("{0}: status={1} signer={2}" -f $p, $sig.Status, $signer)
        Add-Line ("  MOTW: " + (Test-Path ($full + ':Zone.Identifier')))
    } else {
        Add-Line "$p not found next to this script (copy it into the dist/ folder for checks)"
    }
}
Add-Line ""
Add-Line "--- WER / application crashes (last 20) ---"
$wer = Get-WinEvent -FilterHashtable @{ LogName = 'Application'; ProviderName = 'Windows Error Reporting' } -MaxEvents 20 -ErrorAction SilentlyContinue
if ($wer) {
    $wer | ForEach-Object { Add-Line ("[{0}] {1}" -f $_.TimeCreated, ($_.Message -replace '\s+', ' ')) }
} else {
    Add-Line "no WER events found"
}

$lines | Set-Content -Path $OutFile -Encoding UTF8
Write-Host "Wrote $OutFile" -ForegroundColor Green
Get-Content $OutFile
