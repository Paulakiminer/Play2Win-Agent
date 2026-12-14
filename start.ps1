$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & (Join-Path $PSScriptRoot 'setup.ps1')
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    $hasScrcpy = (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'tools\scrcpy\scrcpy.exe')) -or
        [bool](Get-Command scrcpy -ErrorAction SilentlyContinue)
    $hasAdb = (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'tools\platform-tools\adb.exe')) -or
        [bool](Get-Command adb -ErrorAction SilentlyContinue)
    if (-not ($hasScrcpy -and $hasAdb)) {
        & (Join-Path $PSScriptRoot 'setup.ps1') -SkipDependencies
        if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
& $python -m play2win.application --mode dashboard
exit $LASTEXITCODE
