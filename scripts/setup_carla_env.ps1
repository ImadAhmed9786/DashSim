<#
.SYNOPSIS
    Prepares a dedicated Python 3.10 + CUDA + CARLA 0.9.15 runtime for DashSim on RTX 4050 (6 GB VRAM).
.DESCRIPTION
    CARLA 0.9.15 official PythonAPI wheels target Python 3.7 - 3.10 on Windows.
    This script creates a dedicated `.venv-carla` environment (if Python 3.10 is installed),
    installs PyTorch CUDA 12.1, Ultralytics YOLOv8, Stable-Baselines3, and links CARLA 0.9.15's .whl.
#>

param(
    [string]$CarlaRoot = "D:\CARLA_0.9.15",
    [string]$Python310 = "py -3.10"
)

Write-Host "=== DashSim RTX 4050 + CARLA 0.9.15 Environment Setup ===" -ForegroundColor Cyan
Write-Host "Checking NVIDIA GPU..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if (-not (Test-Path ".venv-carla")) {
    Write-Host "Creating .venv-carla using $Python310..." -ForegroundColor Yellow
    Invoke-Expression "$Python310 -m venv .venv-carla"
}

$Pip = ".\.venv-carla\Scripts\pip.exe"
if (Test-Path $Pip) {
    & $Pip install --upgrade pip
    & $Pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    & $Pip install ultralytics transformers stable-baselines3 numpy pandas scipy opencv-python uvicorn starlette python-multipart websockets
    
    $CarlaWheel = Get-ChildItem -Path "$CarlaRoot\PythonAPI\carla\dist" -Filter "carla-0.9.15*win_amd64.whl" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($CarlaWheel) {
        Write-Host "Installing CARLA 0.9.15 wheel: $($CarlaWheel.FullName)" -ForegroundColor Green
        & $Pip install $CarlaWheel.FullName
    } else {
        Write-Host "CARLA 0.9.15 wheel not found under $CarlaRoot\PythonAPI\carla\dist." -ForegroundColor Yellow
        Write-Host "Download CARLA_0.9.15.zip from https://github.com/carla-simulator/carla/releases/tag/0.9.15 and extract to $CarlaRoot."
    }
}

Write-Host ""
Write-Host "Recommended RTX 4050 (6 GB VRAM) CARLA launch command:" -ForegroundColor Cyan
Write-Host "$CarlaRoot\CarlaUE4.exe -quality-level=Low -ResX=1920 -ResY=1080 -carla-rpc-port=2000"
