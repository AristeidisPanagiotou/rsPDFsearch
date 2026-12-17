# Hover-reproduction driver: posts WM_MOUSEMOVE messages into the popup
# window to simulate mouse hover, then reports whether the process survived.
# The app must already be running visibly (see hover_repro.cmd).

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class Win32Hover {
  [DllImport("user32.dll", SetLastError=true)]
  public static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);
}
"@

$proc = Get-Process pdfsearch -ErrorAction SilentlyContinue |
    Where-Object { $_.MainWindowTitle -eq 'PDF Search' } |
    Select-Object -First 1
if ($null -eq $proc) {
    Write-Output "NO_WINDOW"
    exit 1
}
$h = $proc.MainWindowHandle
Write-Output "HWND=$h"
Write-Output "TITLE=$($proc.MainWindowTitle)"

# Sweep several points across the window interior (client coordinates).
# Each (x, y) is packed into lParam as (y << 16) | x.
foreach ($y in 30, 70, 110, 150, 190) {
    foreach ($x in 60, 140, 220, 300, 380) {
        $lp = ($y -shl 16) -bor $x
        [Win32Hover]::PostMessage($h, 0x0200, [IntPtr]::Zero, [IntPtr]$lp) | Out-Null
        Start-Sleep -Milliseconds 40
    }
}

Start-Sleep -Seconds 2

$alive = [bool](Get-Process pdfsearch -ErrorAction SilentlyContinue)
Write-Output "ALIVE=$alive"
if (-not $alive) { exit 3 }
exit 0
