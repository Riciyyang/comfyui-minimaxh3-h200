#!/usr/bin/env bash
# One-command archive of finished deliverables & newly trained character LoRAs
# from 50GB Network Volume (/workspace/ntv_project) -> Global Volume (/workspace-global/backup & assets)
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/workspace/ntv_project}"
GLOBAL_ROOT="${GLOBAL_ROOT:-/workspace-global}"

if [ ! -d "${GLOBAL_ROOT}" ]; then
    echo "[SYNC] Global Volume not mounted at ${GLOBAL_ROOT}. Nothing to sync."
    exit 1
fi

mkdir -p "${GLOBAL_ROOT}/assets/characters" "${GLOBAL_ROOT}/backup/deliverables" "${GLOBAL_ROOT}/backup/direct_h3" "${GLOBAL_ROOT}/models/loras/characters"

echo "[SYNC] Backing up character assets & trained LoRAs -> ${GLOBAL_ROOT}..."
rsync -rlv "${PROJECT_ROOT}/assets/characters/" "${GLOBAL_ROOT}/assets/characters/"
rsync -rlv "${PROJECT_ROOT}/models/loras/characters/" "${GLOBAL_ROOT}/models/loras/characters/"

if [ -d "${PROJECT_ROOT}/outputs/direct_h3" ]; then
    echo "[SYNC] Backing up direct MiniMax-H3 clips -> ${GLOBAL_ROOT}/backup/direct_h3/..."
    rsync -rlv "${PROJECT_ROOT}/outputs/direct_h3/" "${GLOBAL_ROOT}/backup/direct_h3/"
fi

echo "[SYNC] Backing up project deliverables & storyboards (excluding heavy temp frames) -> ${GLOBAL_ROOT}/backup/projects/..."
rsync -rlv \
    --include='*/' \
    --include='deliverables/**' \
    --include='storyboard/**' \
    --include='pipeline_state.json' \
    --exclude='*' \
    "${PROJECT_ROOT}/projects/" "${GLOBAL_ROOT}/backup/projects/"

if [ -f "/workspace/.env_ntv" ]; then
    cp -f "/workspace/.env_ntv" "${GLOBAL_ROOT}/.env_ntv"
fi

echo "[SYNC] Done! Safe to Terminate Pod or switch to any GPU in any RunPod region."
