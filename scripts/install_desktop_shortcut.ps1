<#
.SYNOPSIS
    Creates a DashSim.lnk application shortcut with custom icon inside the repo
    and optionally on the user's Windows Desktop & Start Menu.
#>
param(
    [switch]$AlsoDesktopAndStartMenu
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonW = "C:\Users\Imad Ahmed\AppData\Local\Python\pythoncore-3.14-64\pythonw.exe"
if (-not (Test-Path $PythonW)) {
    $PythonW = (Get-Command pythonw.exe -ErrorAction SilentlyContinue).Source
}
$AppScript = Join-Path $RepoRoot "desktop\dashsim_app.pyw"
$IconPath = Join-Path $RepoRoot "desktop\dashsim.ico"

$Wsh = New-Object -ComObject WScript.Shell

function New-DashSimShortcut([string]$ShortcutPath) {
    $sc = $Wsh.CreateShortcut($ShortcutPath)
    $sc.TargetPath = $PythonW
    $sc.Arguments = "`"$AppScript`""
    $sc.WorkingDirectory = $RepoRoot
    $sc.Description = "DashSim — 4-Camera 3D Simulator & Indian ADAS Studio"
    if (Test-Path $IconPath) {
        $sc.IconLocation = $IconPath
    }
    $sc.Save()
    Write-Host "Created shortcut: $ShortcutPath" -ForegroundColor Green
}

New-DashSimShortcut (Join-Path $RepoRoot "DashSim.lnk")

if ($AlsoDesktopAndStartMenu) {
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $StartMenu = Join-Path ([Environment]::GetFolderPath("Programs")) "DashSim.lnk"
    New-DashSimShortcut (Join-Path $Desktop "DashSim.lnk")
    New-DashSimShortcut $StartMenu
}
