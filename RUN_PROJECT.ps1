# PowerShell 1-Click Runner for Project 04
Set-Location -Path $PSScriptRoot

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " PROJECT 04: AUTOMATED 1-CLICK POWERSHELL RUNNER" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

$pythonExe = if (Test-Path ".\venv\Scripts\python.exe") { ".\venv\Scripts\python.exe" } else { "python" }

Write-Host "Executing with: $pythonExe" -ForegroundColor Yellow
& $pythonExe run_all.py

Write-Host "`nAll operations complete." -ForegroundColor Green
