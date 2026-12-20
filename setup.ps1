<#
.SYNOPSIS
    Idempotent project-internal setup script for NovelToVideo (RTX 4060 8GB).
    Creates isolated venvs under PROJECT_ROOT\envs (comfyui, train, audio), installs
    ComfyUI + audited custom nodes + sd-scripts, and downloads locked models ONLY from ModelScope.
#>
[CmdletBinding()]
param(
    [switch]$InstallDeps,
    [string]$DownloadGroup = "",
    [switch]$VerifyOffline
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'scripts\env_bootstrap.ps1')

Write-Host "[SETUP] PROJECT_ROOT = $env:PROJECT_ROOT"
Write-Host "[SETUP] TEMP         = $env:TEMP"
Write-Host "[SETUP] PIP_CACHE    = $env:PIP_CACHE_DIR"
Write-Host "[SETUP] UV_CACHE     = $env:UV_CACHE_DIR"
Write-Host "[SETUP] HF_OFFLINE   = $env:HF_HUB_OFFLINE"

# Locate read-only Python 3.12 base interpreter
$basePython = $null
foreach ($c in @('C:\Users\yqq\AppData\Local\Programs\Python\Python312\python.exe')) {
    if (Test-Path -LiteralPath $c) { $basePython = $c; break }
}
if (-not $basePython) {
    $py312 = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null)
    if ($LASTEXITCODE -eq 0 -and $py312) { $basePython = $py312.Trim() }
}
if (-not $basePython) {
    throw "Python 3.12 base interpreter not found. Please install Python 3.12 or place portable Python in runtime\python."
}

function Ensure-Venv([string]$Name) {
    $venvDir = Join-Path $env:PROJECT_ROOT "envs\$Name"
    $venvPy = Join-Path $venvDir 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $venvPy)) {
        Write-Host "[SETUP] Creating isolated venv: $venvDir"
        & $basePython -I -m venv $venvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create venv $Name" }
    }
    $env:NTV_NETWORK_POLICY = 'install'
    & $venvPy -c "import sys; sys.path.insert(0, r'$env:PROJECT_ROOT'); from pathlib import Path; from src.env_isolation import write_venv_sitecustomize; p = write_venv_sitecustomize(Path(r'$venvDir')); print('[SETUP] Installed sitecustomize:', p)" | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Failed to install sitecustomize.py in $Name" }
    return $venvPy
}

$comfyPy = Ensure-Venv 'comfyui'
$trainPy = Ensure-Venv 'train'
$audioPy = Ensure-Venv 'audio'

if ($InstallDeps) {
    $env:NTV_NETWORK_POLICY = 'install'
    $uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
    $comfyLock = Join-Path $env:PROJECT_ROOT 'configs\requirements-comfyui.lock.txt'
    $trainLock = Join-Path $env:PROJECT_ROOT 'configs\requirements-train.lock.txt'
    $audioLock = Join-Path $env:PROJECT_ROOT 'configs\requirements-audio.lock.txt'
    if ($uv -and (Test-Path $comfyLock)) {
        Write-Host "[SETUP] Syncing locked requirements via uv into project venvs..."
        & $uv pip install --python $comfyPy -r $comfyLock --extra-index-url https://download.pytorch.org/whl/cu126
        & $uv pip install --python $trainPy -r $trainLock --extra-index-url https://download.pytorch.org/whl/cu126
        & $uv pip install --python $audioPy -r $audioLock --extra-index-url https://download.pytorch.org/whl/cu126
    }
}

if ($DownloadGroup) {
    $env:NTV_NETWORK_POLICY = 'modelscope_download'
    & $comfyPy -u -m src.model_downloader --group $DownloadGroup
    if ($LASTEXITCODE -ne 0) { throw "ModelScope download failed for group $DownloadGroup" }
}

if ($VerifyOffline) {
    $env:NTV_NETWORK_POLICY = 'runtime'
    & (Join-Path $env:PROJECT_ROOT 'verify.ps1') -Stage G0
}

$env:NTV_NETWORK_POLICY = 'runtime'
Write-Host "[SETUP] Completed cleanly."
