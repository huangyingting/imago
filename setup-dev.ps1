[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$venv = Join-Path $root '.venv'
$python = Join-Path $venv 'Scripts\python.exe'

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv is required. Install uv and run this script again.'
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    & uv venv $venv --python 3.12
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not create the root Python 3.12 environment.'
    }
}

$env:VIRTUAL_ENV = $venv
$env:PATH = "$(Join-Path $venv 'Scripts');$env:PATH"

Push-Location (Join-Path $root 'krea2')
try {
    # --active selects the root environment; --inexact preserves monitor
    # packages that are intentionally outside krea2's deployment lock.
    & uv sync --active --inexact --frozen
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not install krea2 development dependencies.'
    }
}
finally {
    Pop-Location
}

& uv pip install --python $python `
    --requirements (Join-Path $root 'krea2-monitor\requirements.txt')
if ($LASTEXITCODE -ne 0) {
    throw 'Could not install krea2-monitor development dependencies.'
}

Write-Host "Development environment ready: $venv"
Write-Host 'Activate it with: .\.venv\Scripts\Activate.ps1'