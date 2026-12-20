# syntax=docker/dockerfile:1.7
# NovelToVideo · RunPod H200 (141GB) / B300 (288GB) Full-Fat BF16 MiniMax-H3 Docker Image
# Build from project root:
#   docker build -f deploy/runpod_h200/Dockerfile -t <your-registry>/noveltovideo-h200:latest .

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PROJECT_ROOT=/workspace/ntv_project \
    NTV_ALLOW_REMOTE_BIND=1 \
    NTV_WEB_HOST=0.0.0.0 \
    NTV_WEB_PORT=17860 \
    NTV_VIDEO_ENGINE=minimax_h3 \
    NTV_COMFY_VRAM_MODE=highvram

# 1. System packages: Python 3.12, FFmpeg, CJK fonts for Chinese subtitles, SSH/rsync/aria2/rclone/tmux
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common curl wget ca-certificates git \
        ffmpeg libgl1 libglib2.0-0 libsndfile1 \
        openssh-server rsync tmux aria2 rclone unzip \
        fonts-noto-cjk fonts-wqy-zenhei \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/sshd /opt/ntv_app /opt/llama_cpp

# 2. Isolated ComfyUI + Pipeline venv (CUDA 12.8 PyTorch, baked into image for instant boot)
RUN python3.12 -m venv /opt/venv_comfyui \
    && /opt/venv_comfyui/bin/pip install --upgrade pip wheel setuptools \
    && /opt/venv_comfyui/bin/pip install \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision torchaudio \
    && /opt/venv_comfyui/bin/pip install \
        fastapi uvicorn python-multipart pillow numpy opencv-python-headless \
        safetensors einops spandrel onnxruntime-gpu psutil pyyaml aiohttp \
        scipy tqdm requests gguf sentencepiece protobuf kornia \
        transformers accelerate diffusers av pyav jupyterlab

# 3. Isolated Audio + Lip-Sync venv (Qwen3-TTS + MuseTalk 1.5)
RUN python3.12 -m venv /opt/venv_audio \
    && /opt/venv_audio/bin/pip install --upgrade pip wheel setuptools \
    && /opt/venv_audio/bin/pip install \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision torchaudio \
    && /opt/venv_audio/bin/pip install \
        qwen-tts diffusers transformers accelerate einops soundfile \
        numpy opencv-python-headless onnxruntime-gpu safetensors scipy

# 4. Clone ComfyUI 0.49+ (native MiniMax H3 nodes) & audited custom nodes at pinned commits
WORKDIR /opt/ntv_app
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /opt/ntv_app/ComfyUI \
    && git -C /opt/ntv_app/ComfyUI checkout 3c786618c44d24ee483cc5a5ca9f943e10a8ee3a \
    && git clone https://github.com/city96/ComfyUI-GGUF.git /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI-GGUF \
    && git -C /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI-GGUF checkout 6ea2651e7df66d7585f6ffee804b20e92fb38b8a \
    && git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus.git /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus \
    && git -C /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus checkout a0f451a5113cf9becb0847b92884cb10cbdec0ef \
    && rm -rf /opt/ntv_app/ComfyUI/.git \
              /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI-GGUF/.git \
              /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus/.git \
    && /opt/venv_comfyui/bin/pip install -r /opt/ntv_app/ComfyUI/requirements.txt || true

# 5. Copy project application code, workflows, configs, and RunPod deployment scripts
COPY src/ /opt/ntv_app/src/
COPY configs/ /opt/ntv_app/configs/
COPY workflows/ /opt/ntv_app/workflows/
COPY tests/ /opt/ntv_app/tests/
COPY deploy/runpod_h200/ /opt/ntv_app/deploy/runpod_h200/

RUN chmod +x /opt/ntv_app/deploy/runpod_h200/entrypoint.sh /opt/ntv_app/deploy/runpod_h200/sync_to_global.sh

# 5. Expose RunPod HTTP/SSH service ports:
#    17860 = NovelToVideo Web UI
#    18188 = ComfyUI (optional direct access)
#    8888  = JupyterLab (browser file manager & terminal)
#    22    = SSH / SCP / rsync
EXPOSE 17860 18188 8888 22

ENTRYPOINT ["/opt/ntv_app/deploy/runpod_h200/entrypoint.sh"]
