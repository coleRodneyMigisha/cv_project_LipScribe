# One-time setup for the LipScribe local run on Windows (docs/LOCAL_RUN.md). Safe to re-run.
# From the repository folder, in PowerShell:
#   powershell -ExecutionPolicy Bypass -File local\setup.ps1
# Installs uv (a Python manager) if needed, makes a Python 3.12 environment in .venv-local, installs the
# pinned CPU packages, then downloads and checks the model files. Lite only: the Full (Any speech) setup
# needs kenlm, which does not build on Windows without Visual Studio's C++ tools.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "== Installing uv (Python manager, https://docs.astral.sh/uv/)"
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
Write-Host "== Python 3.12 environment (.venv-local)"
if (-not (Test-Path ".venv-local\Scripts\python.exe")) { uv venv --python 3.12 .venv-local; if ($LASTEXITCODE) { exit 1 } }
Write-Host "== Packages (Lite)"
uv pip install --python .venv-local --extra-index-url https://download.pytorch.org/whl/cpu -r local\requirements-lite.txt
if ($LASTEXITCODE) { Write-Host "Package installation failed; see the messages above."; exit 1 }
Write-Host "== Model files"
& .venv-local\Scripts\python.exe local\fetch_assets.py
if ($LASTEXITCODE) { exit 1 }
Write-Host ""
Write-Host "Setup finished. Start LipScribe with:  powershell -ExecutionPolicy Bypass -File local\run.ps1"
