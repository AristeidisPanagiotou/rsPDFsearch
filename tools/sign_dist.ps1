# sign_dist.ps1 — sign every PE in dist/ with signtool (RFC 3161 timestamp).
# =============================================================================
# Usage (with a certificate):
#   powershell -ExecutionPolicy Bypass -File tools\sign_dist.ps1 `
#       -PfxPath C:\certs\pdfsearch.pfx -PfxPassword (Read-Host -AsSecureString)
#   powershell -ExecutionPolicy Bypass -File tools\sign_dist.ps1 `
#       -CertSubject "My Company Certificate"        # from the My store
#
# Without a certificate it runs in verify-only mode and prints the current
# Authenticode status of every PE in dist/ (useful before purchasing a cert).
# Requires the Windows SDK's signtool.exe; paths are auto-detected.
# =============================================================================

param(
    [string]$PfxPath,
    [securestring]$PfxPassword,
    [string]$CertSubject,
    [string]$TimestampUrl = "http://timestamp.digicert.com",
    [string]$Dist = (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "..\dist")
)

$ErrorActionPreference = 'Stop'
$dist = [System.IO.Path]::GetFullPath($Dist)
if (-not (Test-Path $dist)) { throw "dist directory not found: $dist" }

# --- locate signtool.exe ----------------------------------------------------
function Find-SignTool {
    $candidates = @()
    $kits = 'C:\Program Files (x86)\Windows Kits\10\bin', 'C:\Program Files\Windows Kits\10\bin'
    foreach ($k in $kits) {
        if (Test-Path $k) {
            $candidates += Get-ChildItem $k -Recurse -Filter signtool.exe -ErrorAction SilentlyContinue
        }
    }
    # Pick the newest SDK. The path is ...\bin\<sdkver>\<arch>\signtool.exe,
    # so extract the first 4-part version from the path; fall back to 0.0.0.0.
    $sorted = $candidates | ForEach-Object {
        $v = '0.0.0.0'
        if ($_.FullName -match '\d+\.\d+\.\d+\.\d+') { $v = $Matches[0] }
        [pscustomobject]@{ Path = $_.FullName; Ver = [version]$v }
    } | Sort-Object Ver -Descending
    if ($sorted) { $sorted[0].Path } else { $null }
}
$signtool = Find-SignTool
if (-not $signtool) { throw "signtool.exe not found (install Windows SDK or set PATH)" }

$pems = Get-ChildItem $dist -Recurse -File | Where-Object { $_.Extension -in '.exe', '.dll' }
if ($pems.Count -eq 0) { throw "no .exe/.dll files found under $dist" }

$sign = $false
if ($PfxPath) {
    if (-not (Test-Path $PfxPath)) { throw "PFX not found: $PfxPath" }
    $sign = $true
} elseif ($CertSubject) {
    $sign = $true
}

if ($sign) {
    Write-Host "=== signing $($pems.Count) PEs ===" -ForegroundColor Cyan
    foreach ($pe in $pems) {
        $args = @('sign', '/fd', 'SHA256', '/tr', $TimestampUrl, '/td', 'SHA256')
        if ($PfxPath) {
            $args += '/f', $PfxPath
            if ($PfxPassword) {
                $plain = [System.Net.NetworkCredential]::new('', $PfxPassword).Password
                $args += '/p', $plain
            }
        } else {
            $args += '/n', $CertSubject
        }
        $args += $pe.FullName
        & $signtool $args
        if ($LASTEXITCODE -ne 0) { throw "signtool failed on $($pe.Name)" }
        Write-Host "  signed $($pe.Name)"
    }
}

Write-Host "`n=== verification ($($pems.Count) PEs) ===" -ForegroundColor Cyan
$allValid = $true
foreach ($pe in $pems) {
    $sig = Get-AuthenticodeSignature -LiteralPath $pe.FullName
    $status = $sig.Status.ToString()
    $signer = if ($sig.SignerCertificate) { $sig.SignerCertificate.Subject } else { '(none)' }
    Write-Host ("  {0,-32} {1,-12} {2}" -f $pe.Name, $status, $signer)
    if ($status -ne 'Valid') { $allValid = $false }
}
if (-not $allValid) {
    Write-Warning "At least one PE is not validly signed (status != Valid)."
}
