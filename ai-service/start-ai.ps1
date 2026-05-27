# Start AI engine using project venv (bypasses broken "python" Store alias)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$venvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPy)) {
  Write-Host '[ERROR] Run setup-ai.bat first.' -ForegroundColor Red
  exit 1
}

Write-Host "Starting AI engine at http://localhost:8000"
& $venvPy (Join-Path $PSScriptRoot 'app.py')
