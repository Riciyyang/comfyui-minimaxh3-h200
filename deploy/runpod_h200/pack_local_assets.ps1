<#
.SYNOPSIS
    Package ONLY lightweight local personal assets (character LoRAs, references, novels) into a compact tar.gz
    for fast upload from China to RunPod H200 (excludes 30GB+ base weights which H200 downloads at 10Gbps directly).
#>
[CmdletBinding()]
param(
    [string]$OutputArchive = "F:\Agent项目\ComfyUI\temp\ntv_personal_assets.tar.gz"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$StageDir = Join-Path $ProjectRoot "temp\_pack_h200_stage"

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

# 1. Character assets (manifests, 3-views, profiles, trained LoRAs)
if (Test-Path (Join-Path $ProjectRoot "assets\characters")) {
    New-Item -ItemType Directory -Path (Join-Path $StageDir "assets") -Force | Out-Null
    Copy-Item -Recurse -Force (Join-Path $ProjectRoot "assets\characters") (Join-Path $StageDir "assets\characters")
}

# 2. ComfyUI mirrored character LoRAs
if (Test-Path (Join-Path $ProjectRoot "models\loras\characters")) {
    New-Item -ItemType Directory -Path (Join-Path $StageDir "models\loras") -Force | Out-Null
    Copy-Item -Recurse -Force (Join-Path $ProjectRoot "models\loras\characters") (Join-Path $StageDir "models\loras\characters")
}

# 3. Novels & example scripts if present
foreach ($sub in @("novels", "examples")) {
    $src = Join-Path $ProjectRoot $sub
    if (Test-Path $src) {
        Copy-Item -Recurse -Force $src (Join-Path $StageDir $sub)
    }
}

$OutParent = Split-Path -Parent $OutputArchive
if (-not (Test-Path $OutParent)) { New-Item -ItemType Directory -Path $OutParent -Force | Out-Null }
if (Test-Path $OutputArchive) { Remove-Item -Force $OutputArchive }

Push-Location $StageDir
try {
    & tar -czf $OutputArchive .
    if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
    Remove-Item -Recurse -Force $StageDir
}

$mb = [math]::Round((Get-Item $OutputArchive).Length / 1MB, 2)
Write-Host "[PACK] Done: $OutputArchive ($mb MB)"
Write-Host "[NEXT] Upload to RunPod H200 and extract into /workspace/ntv_project:"
Write-Host "       tar -xzf ntv_personal_assets.tar.gz -C /workspace/ntv_project/"
