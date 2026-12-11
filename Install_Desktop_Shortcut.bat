@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_desktop_shortcut.ps1" -AlsoDesktopAndStartMenu
echo.
echo DashSim Desktop and Start Menu shortcuts created! You can now launch DashSim from your Desktop.
pause
