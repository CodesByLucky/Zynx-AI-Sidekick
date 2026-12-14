<#
.SYNOPSIS
    Builds Zynx.exe, the double-click launcher, in the project folder.

.DESCRIPTION
    Compiles launcher\Zynx.cs with the C# compiler that ships with Windows (no download, nothing is installed).
    Zynx.exe is about 10 KB: it starts .venv\Scripts\pythonw.exe main.py from its own folder, the same command
    autostart.py uses. It never starts by itself: nothing here touches Task Scheduler or the Startup folder.

    -Desktop   also puts a "Zynx" shortcut (with the mascot icon) on your Desktop. Run it again after the folder
               is renamed or moved; the shortcut is the only thing that remembers the folder.
    -ShortcutOnly  only (re)makes the Desktop shortcut from the exe that is already built.
    -Remove    deletes Zynx.exe and the Desktop shortcut.

.EXAMPLE
    .\scripts\build_launcher.ps1 -Desktop
#>
[CmdletBinding()]
param(
    [switch]$Desktop,
    [switch]$ShortcutOnly,
    [switch]$Remove
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$exe = Join-Path $root "Zynx.exe"
$lnk = Join-Path ([Environment]::GetFolderPath("Desktop")) "Zynx.lnk"

if ($Remove) {
    foreach ($f in $exe, $lnk) {
        if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force; Write-Host "Removed $f" }
    }
    exit 0
}

if ($ShortcutOnly) {
    if (-not (Test-Path -LiteralPath $exe)) { throw "Zynx.exe is not built yet: run this script without -ShortcutOnly." }
    $Desktop = $true
} else {
    $csc = Join-Path $env:windir "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    if (-not (Test-Path -LiteralPath $csc)) { $csc = Join-Path $env:windir "Microsoft.NET\Framework\v4.0.30319\csc.exe" }
    if (-not (Test-Path -LiteralPath $csc)) { throw "The C# compiler (csc.exe) was not found under $env:windir\Microsoft.NET." }

    $version = "0.0.0"
    $m = Select-String -Path (Join-Path $root "version.py") -Pattern '__version__\s*=\s*"([^"]+)"'
    if ($m) { $version = $m.Matches[0].Groups[1].Value }
    $info = Join-Path $env:TEMP "zynx_launcher_assemblyinfo.cs"
    @"
using System.Reflection;
[assembly: AssemblyTitle("Zynx launcher")]
[assembly: AssemblyProduct("Zynx")]
[assembly: AssemblyDescription("Starts Zynx from its folder")]
[assembly: AssemblyVersion("$version.0")]
[assembly: AssemblyFileVersion("$version.0")]
"@ | Set-Content -LiteralPath $info -Encoding ASCII

    $tmp = "$exe.new"
    & $csc /nologo /target:winexe /optimize+ "/out:$tmp" "/win32icon:$(Join-Path $root 'assets\zynx.ico')" `
        /reference:System.Windows.Forms.dll /reference:System.dll `
        (Join-Path $root "launcher\Zynx.cs") $info
    Remove-Item -LiteralPath $info -Force -ErrorAction SilentlyContinue
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $tmp)) { throw "The compiler failed (exit $LASTEXITCODE)." }
    Move-Item -LiteralPath $tmp -Destination $exe -Force
    Write-Host ("Built {0} ({1:N1} KB, version {2})" -f $exe, ((Get-Item -LiteralPath $exe).Length / 1KB), $version)
}

if ($Desktop) {
    $sh = New-Object -ComObject WScript.Shell
    $s = $sh.CreateShortcut($lnk)
    $s.TargetPath = $exe
    $s.WorkingDirectory = $root
    $s.IconLocation = "$exe,0"
    $s.Description = "Zynx, your free sidekick"
    $s.Save()
    Write-Host "Desktop shortcut: $lnk"
}
