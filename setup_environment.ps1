param([ValidateSet('cpu','cuda')][string]$Device = 'cpu')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONNOUSERSITE = '1'
$candidates = @('.venv\Scripts\python.exe', '.venv\python.exe')
$pythonExe = $null
foreach ($candidate in $candidates) {
    if (Test-Path -LiteralPath $candidate) {
        & $candidate -c "import sys; assert sys.version_info[:2] == (3,10)" 2>$null
        if ($LASTEXITCODE -eq 0) { $pythonExe = $candidate; break }
    }
}
if (-not $pythonExe) {
    py -3.10 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.10, then rerun setup_environment.ps1.' }
    $pythonExe = '.venv\Scripts\python.exe'
}
$wheelIndex = if ($Device -eq 'cuda') { 'https://download.pytorch.org/whl/cu124' } else { 'https://download.pytorch.org/whl/cpu' }
& $pythonExe -s -m pip install torch==2.6.0 torchvision==0.21.0 --index-url $wheelIndex
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& $pythonExe -s -m pip install -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $pythonExe -s -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency failed' }
& $pythonExe -s preflight.py
