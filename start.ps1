<#
.SYNOPSIS
    Starts the NovelToVideo Web UI (127.0.0.1) and manages ComfyUI on demand with strict GPU concurrency=1.
#>
[CmdletBinding()]
param(
    [string]$HostAddr = '127.0.0.1',
    [int]$Port = 17860,
    [switch]$ComfyOnly,
    [int]$ComfyPort = 18188
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'scripts\env_bootstrap.ps1')
$env:NTV_NETWORK_POLICY = 'runtime'

$comfyPy = Join-Path $env:PROJECT_ROOT 'envs\comfyui\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $comfyPy)) {
    throw "Project venv not found at $comfyPy. Run .\setup.ps1 first."
}

if ($ComfyOnly) {
    $comfyMain = Join-Path $env:PROJECT_ROOT 'ComfyUI\main.py'
    $extraYaml = Join-Path $env:PROJECT_ROOT 'configs\comfyui_extra_model_paths.yaml'
    Write-Host "[START] Launching ComfyUI on http://127.0.0.1:$ComfyPort (strictly project-internal)"
    & $comfyPy $comfyMain `
        --listen 127.0.0.1 `
        --port $ComfyPort `
        --models-directory (Join-Path $env:PROJECT_ROOT 'models') `
        --extra-model-paths-config $extraYaml `
        --input-directory (Join-Path $env:PROJECT_ROOT 'temp\comfy_input') `
        --output-directory (Join-Path $env:PROJECT_ROOT 'outputs\comfy_raw') `
        --temp-directory (Join-Path $env:PROJECT_ROOT 'temp\comfy_temp') `
        --user-directory (Join-Path $env:PROJECT_ROOT 'configs\comfy_user') `
        --disable-auto-launch `
        --offline `
        --disable-api-nodes `
        --disable-partner-nodes `
        --max-concurrent-workflows 1
    exit $LASTEXITCODE
}

Write-Host "[START] Launching NovelToVideo Web UI on http://${HostAddr}:${Port}"
& $comfyPy -m src.web_ui --host $HostAddr --port $Port
exit $LASTEXITCODE
