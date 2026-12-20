# Project-internal environment bootstrap script.
# Dot-source this before ANY install, download, Python call, or subprocess launch.
# Strictly confines all caches, temp files, configs, and runtimes inside PROJECT_ROOT.

$ErrorActionPreference = 'Stop'

$script:ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$env:PROJECT_ROOT = $script:ProjectRoot

function Ensure-ProjectDir([string]$RelPath) {
    $full = Join-Path $script:ProjectRoot $RelPath
    if (-not (Test-Path -LiteralPath $full)) {
        New-Item -ItemType Directory -Path $full -Force | Out-Null
    }
    return $full
}

# Temp & runtime caches
$env:TEMP                    = Ensure-ProjectDir 'temp'
$env:TMP                     = $env:TEMP
$env:TMPDIR                  = $env:TEMP

$env:PIP_CACHE_DIR           = Ensure-ProjectDir 'cache\pip'
$env:UV_CACHE_DIR            = Ensure-ProjectDir 'cache\uv'
$env:UV_PYTHON_INSTALL_DIR   = Ensure-ProjectDir 'runtime\python'
$env:XDG_CACHE_HOME          = Ensure-ProjectDir 'cache\xdg'
$env:XDG_CONFIG_HOME         = Ensure-ProjectDir 'cache\xdg_config'
$env:XDG_DATA_HOME           = Ensure-ProjectDir 'cache\xdg_data'
$env:MODELSCOPE_CACHE        = Ensure-ProjectDir 'cache\modelscope'
$env:TORCH_HOME              = Ensure-ProjectDir 'cache\torch'
$env:TORCH_EXTENSIONS_DIR    = Ensure-ProjectDir 'cache\torch_extensions'
$env:TORCHINDUCTOR_CACHE_DIR = Ensure-ProjectDir 'cache\torchinductor'
$env:TRITON_CACHE_DIR        = Ensure-ProjectDir 'cache\triton'
$env:CUDA_CACHE_PATH         = Ensure-ProjectDir 'cache\cuda'
$env:PYTHONPYCACHEPREFIX     = Ensure-ProjectDir 'cache\pycache'
$env:MPLCONFIGDIR            = Ensure-ProjectDir 'cache\matplotlib'
$env:OPENCLIP_CACHE_DIR      = Ensure-ProjectDir 'cache\openclip'
$env:NUMBA_CACHE_DIR         = Ensure-ProjectDir 'cache\numba'
$env:YOLO_CONFIG_DIR         = Ensure-ProjectDir 'cache\ultralytics'
$env:ULTRALYTICS_CONFIG_DIR  = $env:YOLO_CONFIG_DIR

# Disable Hugging Face online access and redirect any local metadata path inside project
$env:HF_HOME                 = Ensure-ProjectDir 'cache\hf_disabled'
$env:HUGGINGFACE_HUB_CACHE   = Ensure-ProjectDir 'cache\hf_disabled\hub'
$env:TRANSFORMERS_CACHE      = Ensure-ProjectDir 'cache\hf_disabled\transformers'
$env:DIFFUSERS_CACHE         = Ensure-ProjectDir 'cache\hf_disabled\diffusers'
$env:HF_HUB_OFFLINE          = '1'
$env:TRANSFORMERS_OFFLINE    = '1'
$env:DIFFUSERS_OFFLINE       = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:DO_NOT_TRACK            = '1'

# Isolate user-level Python packages & git configs
$env:PYTHONNOUSERSITE        = '1'
$env:PIP_NO_USER             = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PYTHONUTF8              = '1'
$env:PYTHONIOENCODING        = 'utf-8'
$env:GIT_CONFIG_NOSYSTEM     = '1'
$env:GIT_CONFIG_GLOBAL       = Join-Path $script:ProjectRoot 'configs\gitconfig'

# ComfyUI & project directories
$env:COMFYUI_BASE_DIR        = Ensure-ProjectDir 'ComfyUI'
$env:COMFYUI_MODELS_DIR      = Ensure-ProjectDir 'models'
$env:NTV_NETWORK_POLICY      = if ($env:NTV_NETWORK_POLICY) { $env:NTV_NETWORK_POLICY } else { 'runtime' }

# Ensure project src is importable
$srcPath = Join-Path $script:ProjectRoot 'src'
if (-not $env:PYTHONPATH) {
    $env:PYTHONPATH = $script:ProjectRoot
} elseif ($env:PYTHONPATH -notlike "*$($script:ProjectRoot)*") {
    $env:PYTHONPATH = "$($script:ProjectRoot);$($env:PYTHONPATH)"
}
