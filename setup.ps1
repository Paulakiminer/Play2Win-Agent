param([switch]$SkipDependencies)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
if (-not $pythonLauncher) {
    throw 'Python 3.13 is required. Install it from python.org with the Python Launcher enabled, then run this script again.'
}
& py -3.13 --version
if ($LASTEXITCODE -ne 0) {
    throw 'Python 3.13 was not found. Install Python 3.13 and rerun setup.ps1.'
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & py -3.13 -m venv (Join-Path $PSScriptRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
}
if (-not $SkipDependencies) {
    & $python -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'Could not update pip.' }
    & $python -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Review the pip error above and retry setup.ps1.' }
}

& $python -c 'from play2win.main_config import load_config; load_config(); print("Configuration and runtime folders are ready.")'
if ($LASTEXITCODE -ne 0) { throw 'App configuration bootstrap failed.' }

foreach ($tool in @('adb', 'scrcpy')) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Warning "$tool is not on PATH. Install Android Platform Tools ($tool) and scrcpy, then add both folders to PATH. The Python dashboard can open, but phone control/capture cannot work until these are installed."
    }
}
Write-Host ''
Write-Host 'Setup complete. Launch with .\Start-Play2Win.bat'
