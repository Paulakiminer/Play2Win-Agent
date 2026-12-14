param([switch]$SkipDependencies)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Install-AndroidTools {
    $toolsRoot = Join-Path $PSScriptRoot 'tools'
    $adb = Join-Path $toolsRoot 'platform-tools\adb.exe'
    $scrcpy = Join-Path $toolsRoot 'scrcpy\scrcpy.exe'
    New-Item -ItemType Directory -Force -Path $toolsRoot | Out-Null
    $tempBase = [System.IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\'
    $work = [System.IO.Path]::GetFullPath((Join-Path $tempBase ('Play2Win-tools-' + [guid]::NewGuid().ToString('N'))))
    if (-not $work.StartsWith($tempBase, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Refusing to create a setup work folder outside the Windows temporary directory.'
    }
    New-Item -ItemType Directory -Force -Path $work | Out-Null
    try {
        if (-not (Test-Path -LiteralPath $scrcpy)) {
            $archive = Join-Path $work 'scrcpy-win64-v5.0.1.zip'
            $url = 'https://github.com/Genymobile/scrcpy/releases/download/v5.0.1/scrcpy-win64-v5.0.1.zip'
            Write-Host 'Downloading official scrcpy v5.0.1 for Windows x64...'
            Invoke-WebRequest -Uri $url -OutFile $archive
            $expected = 'b12a2c4ee8be317422451fc7dcf8ee20a71b5ea7ef9ad73ddd825a25316227a5'
            $actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actual -ne $expected) { throw "scrcpy archive SHA-256 mismatch (got $actual). The download was rejected." }
            $extract = Join-Path $work 'scrcpy-extract'
            Expand-Archive -LiteralPath $archive -DestinationPath $extract
            $exe = Get-ChildItem -LiteralPath $extract -Filter 'scrcpy.exe' -File -Recurse | Select-Object -First 1
            if (-not $exe) { throw 'Official scrcpy archive did not contain scrcpy.exe.' }
            $scrcpyDir = Split-Path -Parent $exe.FullName
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $scrcpy) | Out-Null
            Copy-Item -Path (Join-Path $scrcpyDir '*') -Destination (Split-Path -Parent $scrcpy) -Recurse -Force
        }

        $adbReady = Test-Path -LiteralPath $adb
        if (-not $adbReady) {
            $adbCommand = Get-Command adb -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($adbCommand) {
                $adbOutput = & $adbCommand.Source version 2>&1
                $adbReady = $LASTEXITCODE -eq 0 -and ($adbOutput -join "`n") -match 'Android Debug Bridge version'
                if ($adbReady) { Write-Host 'Using the working adb installation found on PATH.' }
                else { Write-Warning 'The adb command found on PATH failed its version check.' }
            }
            if (-not $adbReady) {
                Write-Host 'The Android Platform-Tools package contains adb and fastboot.'
                Write-Host 'Google requires each user to accept its Android SDK license before use; it is not redistributed in this repository.'
                $accepted = Read-Host 'Type YES to download the package directly from Google and accept its terms'
                if ($accepted -cne 'YES') { throw 'ADB setup was not authorized. Accept the Android SDK terms or install Platform-Tools yourself, then rerun setup.ps1.' }
                $archive = Join-Path $work 'platform-tools-latest-windows.zip'
                Invoke-WebRequest -Uri 'https://dl.google.com/android/repository/platform-tools-latest-windows.zip' -OutFile $archive
                $extract = Join-Path $work 'platform-tools-extract'
                Expand-Archive -LiteralPath $archive -DestinationPath $extract
                $source = Join-Path $extract 'platform-tools'
                if (-not (Test-Path -LiteralPath (Join-Path $source 'adb.exe'))) { throw 'Google Platform-Tools archive did not contain adb.exe.' }
                Move-Item -LiteralPath $source -Destination (Join-Path $toolsRoot 'platform-tools')
            }
        }
        $adbExecutable = $null
        if (Test-Path -LiteralPath $adb) {
            $adbExecutable = $adb
        } else {
            $adbCommand = Get-Command adb -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($adbCommand) { $adbExecutable = $adbCommand.Source }
        }
        if (-not $adbExecutable) { throw 'adb was not installed or found on PATH.' }
        $adbVersion = & $adbExecutable version 2>&1
        if ($LASTEXITCODE -ne 0 -or ($adbVersion -join "`n") -notmatch 'Android Debug Bridge version') {
            throw 'The adb executable did not pass its version check.'
        }
        if (Test-Path -LiteralPath $scrcpy) { $scrcpyExecutable = $scrcpy }
        else {
            $scrcpyCommand = Get-Command scrcpy -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $scrcpyCommand) { throw 'scrcpy was not installed or found on PATH.' }
            $scrcpyExecutable = $scrcpyCommand.Source
        }
        $scrcpyVersion = & $scrcpyExecutable --version 2>&1
        if ($LASTEXITCODE -ne 0 -or ($scrcpyVersion -join "`n") -notmatch 'scrcpy') {
            throw 'The scrcpy executable did not pass its version check.'
        }
    } finally {
        if ($work.StartsWith($tempBase, [System.StringComparison]::OrdinalIgnoreCase) -and
            (Split-Path -Leaf $work) -like 'Play2Win-tools-*') {
            Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

Install-AndroidTools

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

$configPath = Join-Path $PSScriptRoot 'config.json'
if (-not (Test-Path -LiteralPath $configPath)) {
    $examplePath = Join-Path $PSScriptRoot 'config.example.json'
    if (-not (Test-Path -LiteralPath $examplePath)) { throw 'config.example.json is missing.' }
    Copy-Item -LiteralPath $examplePath -Destination $configPath
    Write-Host 'Created local config.json from config.example.json.'
}
& $python -c "from play2win.config_loader import load_config; load_config(); print('Configuration and runtime folders are ready.')"
if ($LASTEXITCODE -ne 0) { throw 'App configuration bootstrap failed.' }

Write-Host ''
Write-Host 'Setup complete. Phone tools are installed under tools\; launch with .\Start-Play2Win.bat'
