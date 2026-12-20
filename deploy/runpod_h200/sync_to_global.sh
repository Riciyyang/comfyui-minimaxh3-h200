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

mkdir -p "${GLOBAL_ROOT}/assets/characters" "${GLOBAL_ROOT}/backup/deliverables" "${GLOBAL_ROOT}/models/loras/characters"

echo "[SYNC] Backing up character assets & trained LoRAs -> ${GLOBAL_ROOT}..."
rsync -av "${PROJECT_ROOT}/assets/characters/" "${GLOBAL_ROOT}/assets/characters/"
rsync -av "${PROJECT_ROOT}/models/loras/characters/" "${GLOBAL_ROOT}/models/loras/characters/"

echo "[SYNC] Backing up project deliverables & storyboards (excluding heavy temp frames) -> ${GLOBAL_ROOT}/backup/projects/..."
rsync -av \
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
