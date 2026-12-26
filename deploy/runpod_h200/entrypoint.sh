#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "[NTV-CLOUD] Booting NovelToVideo Multi-GPU MiniMax-H3 Container"
echo "============================================================"

# ------------------------------------------------------------------
# 1. Auto-detect Dual-Volume (Global Volume + 50GB Network Volume)
#    RunPod mount convention:
#      - Network Volume + Global Volume attached -> /workspace (Network) + /workspace-global (Global)
#      - Global Volume ONLY (cross-region GPU)   -> set NTV_GLOBAL_ONLY=1 (Global at /workspace, fast NVMe at /tmp/ntv_project)
#      - Network Volume ONLY                     -> /workspace (all-in-one)
# ------------------------------------------------------------------
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace}"
GLOBAL_ROOT="${GLOBAL_ROOT:-/workspace-global}"

if [ -d "${GLOBAL_ROOT}" ] && [ "$(ls -A "${GLOBAL_ROOT}" 2>/dev/null || true)" != "" -o "${FORCE_DUAL_VOLUME:-1}" = "1" ]; then
    export PROJECT_ROOT="${PROJECT_ROOT:-${WORKSPACE_ROOT}/ntv_project}"
    export NTV_MODELS_DIR="${NTV_MODELS_DIR:-${GLOBAL_ROOT}/models}"
    export NTV_GLOBAL_ASSETS="${GLOBAL_ROOT}/assets"
    export NTV_GLOBAL_BACKUP="${GLOBAL_ROOT}/backup"
    STORAGE_MODE="dual_volume (Global=${GLOBAL_ROOT} + Network=${WORKSPACE_ROOT})"
    mkdir -p "${NTV_MODELS_DIR}" "${NTV_GLOBAL_ASSETS}/characters" "${NTV_GLOBAL_BACKUP}"
elif [ "${NTV_GLOBAL_ONLY:-0}" = "1" ]; then
    # Cross-datacenter mode: Global Volume is mounted at /workspace -> put high-freq temp work on local container NVMe
    export PROJECT_ROOT="${PROJECT_ROOT:-/tmp/ntv_project}"
    export NTV_MODELS_DIR="${NTV_MODELS_DIR:-${WORKSPACE_ROOT}/models}"
    export NTV_GLOBAL_ASSETS="${WORKSPACE_ROOT}/assets"
    export NTV_GLOBAL_BACKUP="${WORKSPACE_ROOT}/backup"
    STORAGE_MODE="global_only (Global=${WORKSPACE_ROOT} + FastNVMe=${PROJECT_ROOT})"
    mkdir -p "${NTV_MODELS_DIR}" "${NTV_GLOBAL_ASSETS}/characters" "${NTV_GLOBAL_BACKUP}"
else
    export PROJECT_ROOT="${PROJECT_ROOT:-${WORKSPACE_ROOT}/ntv_project}"
    export NTV_MODELS_DIR=""
    export NTV_GLOBAL_ASSETS=""
    export NTV_GLOBAL_BACKUP=""
    STORAGE_MODE="single_network_volume (${WORKSPACE_ROOT})"
fi
echo "[NTV-CLOUD] Storage mode : ${STORAGE_MODE}"
echo "[NTV-CLOUD] PROJECT_ROOT : ${PROJECT_ROOT}"
echo "[NTV-CLOUD] MODELS_DIR   : ${NTV_MODELS_DIR:-${PROJECT_ROOT}/models}"

# Persist runtime env vars so interactive Web Terminal / SSH shells inherit NTV_MODELS_DIR automatically
cat > /etc/profile.d/ntv_env.sh <<EOF
export PROJECT_ROOT="${PROJECT_ROOT}"
export NTV_MODELS_DIR="${NTV_MODELS_DIR}"
export NTV_GLOBAL_ASSETS="${NTV_GLOBAL_ASSETS}"
export NTV_GLOBAL_BACKUP="${NTV_GLOBAL_BACKUP}"
EOF
grep -q "/etc/profile.d/ntv_env.sh" /root/.bashrc 2>/dev/null || echo 'source /etc/profile.d/ntv_env.sh' >> /root/.bashrc

# ------------------------------------------------------------------
# 2. Auto-detect GPU VRAM and pick optimal MiniMax-H3 / VRAM tier
#    (User can override any tier explicitly via RunPod Template env vars)
# ------------------------------------------------------------------
GPU_NAME="unknown"
VRAM_MIB=0
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs || echo "unknown")
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | xargs || echo "0")
fi

if [ "${NTV_H3_TIER:-auto}" = "auto" ] || [ -z "${NTV_H3_TIER:-}" ]; then
    if [ "${VRAM_MIB}" -ge 120000 ]; then
        export NTV_H3_TIER="full_bf16"
        AUTO_VRAM_MODE="highvram"
        AUTO_VIDEO_ENGINE="minimax_h3"
    elif [ "${VRAM_MIB}" -ge 70000 ]; then
        export NTV_H3_TIER="full_bf16"
        AUTO_VRAM_MODE="normalvram"
        AUTO_VIDEO_ENGINE="minimax_h3"
    elif [ "${VRAM_MIB}" -ge 30000 ]; then
        export NTV_H3_TIER="pruned_fp8"
        AUTO_VRAM_MODE="normalvram"
        AUTO_VIDEO_ENGINE="minimax_h3_turbo"
    elif [ "${VRAM_MIB}" -ge 20000 ]; then
        export NTV_H3_TIER="pruned_w6a8"
        AUTO_VRAM_MODE="normalvram"
        AUTO_VIDEO_ENGINE="minimax_h3_turbo"
    else
        export NTV_H3_TIER="wan22"
        AUTO_VRAM_MODE="normalvram"
        AUTO_VIDEO_ENGINE="wan22"
    fi
    if [ "${NTV_COMFY_VRAM_MODE:-auto}" = "auto" ] || [ -z "${NTV_COMFY_VRAM_MODE:-}" ]; then
        export NTV_COMFY_VRAM_MODE="${AUTO_VRAM_MODE}"
    fi
    if [ "${NTV_VIDEO_ENGINE:-auto}" = "auto" ] || [ -z "${NTV_VIDEO_ENGINE:-}" ]; then
        export NTV_VIDEO_ENGINE="${AUTO_VIDEO_ENGINE}"
    fi
fi
echo "[NTV-CLOUD] Detected GPU : ${GPU_NAME} (${VRAM_MIB} MiB)"
echo "[NTV-CLOUD] Auto Tier    : tier=${NTV_H3_TIER} | engine=${NTV_VIDEO_ENGINE:-auto} | vram_mode=${NTV_COMFY_VRAM_MODE:-normalvram}"

# ------------------------------------------------------------------
# 3. Initialize persistent directories on PROJECT_ROOT (zero symlinks!)
# ------------------------------------------------------------------
MODELS_TARGET="${NTV_MODELS_DIR:-${PROJECT_ROOT}/models}"
for d in \
    checkpoints diffusion_models unet text_encoders vae \
    loras/characters ipadapter clip_vision controlnet \
    dwpose tts musetalk upscale_models facerestore_models vlm sdxl_tokenizers; do
    mkdir -p "${MODELS_TARGET}/${d}"
    mkdir -p "${PROJECT_ROOT}/models/${d}"
done
for d in assets/characters projects outputs logs temp cache novels runtime/llama_cpp; do
    mkdir -p "${PROJECT_ROOT}/${d}"
done

# ------------------------------------------------------------------
# 4. Sync immutable code from Docker image -> PROJECT_ROOT (never overwrites user data)
# ------------------------------------------------------------------
echo "[NTV-CLOUD] Syncing app code & ComfyUI into ${PROJECT_ROOT}..."
rsync -a --delete /opt/ntv_app/src/ "${PROJECT_ROOT}/src/"
rsync -a --delete /opt/ntv_app/workflows/ "${PROJECT_ROOT}/workflows/"
rsync -a --delete /opt/ntv_app/tests/ "${PROJECT_ROOT}/tests/"
rsync -a --delete /opt/ntv_app/deploy/ "${PROJECT_ROOT}/deploy/"
rsync -a /opt/ntv_app/configs/ "${PROJECT_ROOT}/configs/"
if [ ! -f "${PROJECT_ROOT}/ComfyUI/main.py" ] || [ "${FORCE_SYNC_COMFYUI:-0}" = "1" ]; then
    rsync -a --exclude '/output/' --exclude '/input/' --exclude '/temp/' --exclude '/user/' \
        /opt/ntv_app/ComfyUI/ "${PROJECT_ROOT}/ComfyUI/"
fi

# Restore shared character assets from Global Volume -> local working PROJECT_ROOT (if present)
if [ -n "${NTV_GLOBAL_ASSETS}" ] && [ -d "${NTV_GLOBAL_ASSETS}/characters" ]; then
    echo "[NTV-CLOUD] Syncing character library from ${NTV_GLOBAL_ASSETS}/characters..."
    rsync -a --ignore-existing "${NTV_GLOBAL_ASSETS}/characters/" "${PROJECT_ROOT}/assets/characters/" || true
    # Mirror published character LoRAs into local ComfyUI loras dir too
    find "${PROJECT_ROOT}/assets/characters" -name "*.safetensors" -exec cp -n {} "${PROJECT_ROOT}/models/loras/characters/" \; 2>/dev/null || true
fi

# Generate ComfyUI model path config supporting BOTH Global Volume models and local newly trained LoRAs
if [ -n "${NTV_MODELS_DIR}" ]; then
cat > "${PROJECT_ROOT}/configs/comfyui_extra_model_paths.yaml" <<EOF
ntv_global_models:
    base_path: ${NTV_MODELS_DIR}/
    checkpoints: checkpoints/
    diffusion_models: diffusion_models/
    unet: unet/
    text_encoders: text_encoders/
    clip: text_encoders/
    clip_vision: clip_vision/
    vae: vae/
    loras: loras/
    ipadapter: ipadapter/
    controlnet: controlnet/
    upscale_models: upscale_models/
    facerestore_models: facerestore_models/

ntv_local_workspace:
    base_path: ${PROJECT_ROOT}/models/
    loras: loras/
    checkpoints: checkpoints/
EOF
else
cat > "${PROJECT_ROOT}/configs/comfyui_extra_model_paths.yaml" <<EOF
ntv_network_models:
    base_path: ${PROJECT_ROOT}/models/
    checkpoints: checkpoints/
    diffusion_models: diffusion_models/
    unet: unet/
    text_encoders: text_encoders/
    clip: text_encoders/
    clip_vision: clip_vision/
    vae: vae/
    loras: loras/
    ipadapter: ipadapter/
    controlnet: controlnet/
    upscale_models: upscale_models/
    facerestore_models: facerestore_models/
EOF
fi

# ------------------------------------------------------------------
# 5. Persist secrets (.env_ntv) & bash history across Pod Stop/Terminate
# ------------------------------------------------------------------
ENV_CANDIDATES=("${GLOBAL_ROOT}/.env_ntv" "${WORKSPACE_ROOT}/.env_ntv")
LOADED_ENV=""
for ef in "${ENV_CANDIDATES[@]}"; do
    if [ -f "${ef}" ]; then
        echo "[NTV-CLOUD] Loading persistent environment from ${ef}"
        set -a
        # shellcheck disable=SC1090
        source "${ef}"
        set +a
        LOADED_ENV="${ef}"
        break
    fi
done
if [ -z "${LOADED_ENV}" ]; then
    DEFAULT_ENV="${WORKSPACE_ROOT}/.env_ntv"
    cat > "${DEFAULT_ENV}" <<'EOF'
# Persistent secrets (survives Pod Stop / Terminate on Network or Global Volume)
# DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
# NTV_LLM_PROVIDER=deepseek
# Optional override (leave commented for automatic GPU VRAM detection):
# NTV_VIDEO_ENGINE=minimax_h3
# NTV_H3_TIER=full_bf16
EOF
fi

export HISTFILE="${WORKSPACE_ROOT}/.bash_history"
touch "${HISTFILE}"

# ------------------------------------------------------------------
# 6. Configure SSH + optional auto-download + JupyterLab + Web UI
# ------------------------------------------------------------------
mkdir -p /root/.ssh "${WORKSPACE_ROOT}/.ssh"
chmod 700 /root/.ssh "${WORKSPACE_ROOT}/.ssh"
if [ -n "${PUBLIC_KEY:-}" ]; then
    echo "${PUBLIC_KEY}" > /root/.ssh/authorized_keys
    cp /root/.ssh/authorized_keys "${WORKSPACE_ROOT}/.ssh/authorized_keys"
elif [ -f "${WORKSPACE_ROOT}/.ssh/authorized_keys" ]; then
    cp "${WORKSPACE_ROOT}/.ssh/authorized_keys" /root/.ssh/authorized_keys
fi
chmod 600 /root/.ssh/authorized_keys 2>/dev/null || true
service ssh start || /usr/sbin/sshd || true

if [ "${AUTO_DOWNLOAD_MODELS:-0}" = "1" ]; then
    echo "[NTV-CLOUD] AUTO_DOWNLOAD_MODELS=1 -> Running resumable ModelScope downloader..."
    /opt/venv_comfyui/bin/python "${PROJECT_ROOT}/deploy/runpod_h200/download_h200_models.py" \
        --groups "${H200_MODEL_GROUPS:-auto}" || true
fi

if [ "${ENABLE_JUPYTER:-1}" = "1" ]; then
    JUPYTER_TOKEN_ARG="--IdentityProvider.token=${JUPYTER_PASSWORD:-}"
    nohup /opt/venv_comfyui/bin/jupyter lab \
        --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
        --ServerApp.root_dir="${WORKSPACE_ROOT}" \
        ${JUPYTER_TOKEN_ARG} \
        > "${PROJECT_ROOT}/logs/jupyter.log" 2>&1 &
    echo "[NTV-CLOUD] JupyterLab started on :8888 (root=${WORKSPACE_ROOT})"
fi

cd "${PROJECT_ROOT}"
echo "[NTV-CLOUD] Starting NovelToVideo Web UI on 0.0.0.0:${NTV_WEB_PORT:-17860}..."
exec /opt/venv_comfyui/bin/python -m src.web_ui --host 0.0.0.0 --port "${NTV_WEB_PORT:-17860}"
