# Start LipScribe on this computer (Windows) and open http://localhost:8800. Ctrl+C stops it.
#   powershell -ExecutionPolicy Bypass -File local\run.ps1
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path ".venv-local\Scripts\python.exe")) {
    Write-Host "Run the setup first: powershell -ExecutionPolicy Bypass -File local\setup.ps1"; exit 1
}
& .venv-local\Scripts\python.exe local\run.py @args
exit $LASTEXITCODE
