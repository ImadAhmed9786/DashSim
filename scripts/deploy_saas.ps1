<#
.SYNOPSIS
  Deploys DashSim SaaS separating public static frontend bundle from private backend + proprietary model weights.
#>
param(
    [string]$ApiKey = "",
    [string]$OutPublicBundle = ".\deploy\public_frontend"
)

$ErrorActionPreference = "Stop"

Write-Host "1. Building public frontend static bundle (zero model weights included)..."
Push-Location frontend
npm run build
Pop-Location

New-Item -ItemType Directory -Force -Path $OutPublicBundle | Out-Null
Copy-Item -Recurse -Force "frontend\dist\*" $OutPublicBundle

if ($ApiKey) {
    $env:DASHSIM_API_KEY = $ApiKey
    Write-Host "2. API Key authentication ENABLED for backend inference & export endpoints."
} else {
    Write-Host "2. Warning: DASHSIM_API_KEY not set (local studio mode)."
}

Write-Host "3. Starting private inference backend on 127.0.0.1:8000 (models/ remains isolated on server)..."
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
