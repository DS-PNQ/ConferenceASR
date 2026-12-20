# Launch conflive.exe with args, wait, screenshot its window to a PNG, close it.
# Usage: powershell -File shot.ps1 <out.png> [wait seconds] [app args...]
param([string]$Out, [int]$Wait = 6, [Parameter(ValueFromRemainingArguments = $true)][string[]]$AppArgs)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class W {
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  public delegate bool EnumProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc f, IntPtr l);
  public struct RECT { public int L, T, R, B; }
  // largest visible top-level window of a process
  public static IntPtr Largest(uint pid) {
    IntPtr best = IntPtr.Zero; long area = 0;
    EnumWindows((h, l) => { uint p; GetWindowThreadProcessId(h, out p);
      if (p == pid && IsWindowVisible(h)) { RECT r; GetWindowRect(h, out r); long a = (long)(r.R - r.L) * (r.B - r.T); if (a > area) { area = a; best = h; } }
      return true; }, IntPtr.Zero);
    return best;
  }
}
"@
[W]::SetProcessDPIAware() | Out-Null
$exe = if ($env:CONFLIVE_EXE) { $env:CONFLIVE_EXE } else { Join-Path $PSScriptRoot "target\debug\conflive.exe" }
$p = if ($AppArgs) { Start-Process $exe -ArgumentList $AppArgs -PassThru } else { Start-Process $exe -PassThru }
Start-Sleep $Wait
$h = [W]::Largest([uint32]$p.Id)
if ($h -eq 0) { Write-Output "no window"; Stop-Process -Id $p.Id -Force; exit 1 }
# Never take focus: keys typed elsewhere meanwhile would reach the app's shortcuts (page keys,
# Space = record) and the shot would show some other page.
[W]::ShowWindow($h, 4) | Out-Null   # SW_SHOWNOACTIVATE: shown (it can start minimised), not focused
[W]::SetWindowPos($h, [IntPtr](-1), 0, 0, 0, 0, 0x53) | Out-Null   # HWND_TOPMOST, no move/size/activate, show
Start-Sleep -Milliseconds 1500
$r = New-Object W+RECT
[W]::GetWindowRect($h, [ref]$r) | Out-Null
$w = $r.R - $r.L; $ht = $r.B - $r.T
$bmp = New-Object System.Drawing.Bitmap $w, $ht
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($r.L, $r.T, 0, 0, $bmp.Size)
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
# close normally first so the app stops a backend it started
$p.CloseMainWindow() | Out-Null
if (-not $p.WaitForExit(15000)) { Stop-Process -Id $p.Id -Force }
Write-Output "saved $Out ($w x $ht) title=$($p.MainWindowTitle)"
