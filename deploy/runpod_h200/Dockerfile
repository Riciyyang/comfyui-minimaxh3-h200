# syntax=docker/dockerfile:1.7
# NovelToVideo · RunPod H200 (141GB) / B300 (288GB) Full-Fat BF16 MiniMax-H3 Docker Image
# Build from project root:
#   docker build -f deploy/runpod_h200/Dockerfile -t <your-registry>/noveltovideo-h200:latest .

FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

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
    NTV_H3_TIER=auto \
    NTV_VIDEO_ENGINE=auto \
    NTV_COMFY_VRAM_MODE=auto

# 1. System packages: Python 3.12, FFmpeg, SoX (for Qwen3-TTS), CJK fonts, SSH/rsync/aria2/rclone/tmux
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common curl wget ca-certificates git \
        ffmpeg sox libgl1 libglib2.0-0 libsndfile1 \
        openssh-server rsync tmux aria2 rclone unzip \
        fonts-noto-cjk fonts-wqy-zenhei \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/sshd /opt/ntv_app /opt/llama_cpp

# 2a. ComfyUI + Pipeline venv: PyTorch CUDA 12.8 base layer (cached independently)
RUN python3.12 -m venv /opt/venv_comfyui \
    && /opt/venv_comfyui/bin/pip install --upgrade pip wheel setuptools \
    && /opt/venv_comfyui/bin/pip install \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision torchaudio

# 2b. Clone ComfyUI 0.49+ (native MiniMax H3 nodes) & audited custom nodes at pinned commits
WORKDIR /opt/ntv_app
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /opt/ntv_app/ComfyUI \
    && git -C /opt/ntv_app/ComfyUI checkout 3c786618c44d24ee483cc5a5ca9f943e10a8ee3a \
    && git clone https://github.com/city96/ComfyUI-GGUF.git /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI-GGUF \
    && git -C /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI-GGUF checkout 6ea2651e7df66d7585f6ffee804b20e92fb38b8a \
    && git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus.git /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus \
    && git -C /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus checkout a0f451a5113cf9becb0847b92884cb10cbdec0ef \
    && rm -rf /opt/ntv_app/ComfyUI/.git \
              /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI-GGUF/.git \
              /opt/ntv_app/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus/.git

# 2c. ComfyUI core requirements + NovelToVideo Web UI / pipeline / JupyterLab deps
RUN /opt/venv_comfyui/bin/pip install \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        -r /opt/ntv_app/ComfyUI/requirements.txt \
    && /opt/venv_comfyui/bin/pip install \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        fastapi uvicorn python-multipart opencv-python-headless \
        onnxruntime-gpu gguf protobuf accelerate diffusers jupyterlab \
    && /opt/venv_comfyui/bin/python -c "import importlib.metadata as m, torch, av, fastapi, diffusers, transformers; print('venv_comfyui OK:', torch.__version__, 'comfy-kitchen:', m.version('comfy-kitchen'), 'comfy-aimdo:', m.version('comfy-aimdo'), 'ort:', m.version('onnxruntime-gpu'))"

# 3a. Isolated Audio + Lip-Sync venv: PyTorch CUDA 12.8 base layer
RUN python3.12 -m venv /opt/venv_audio \
    && /opt/venv_audio/bin/pip install --upgrade pip wheel setuptools \
    && /opt/venv_audio/bin/pip install \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision torchaudio

# 3b. Qwen3-TTS + MuseTalk 1.5 deps (pinned transformers 4.57.3 + diffusers 0.39.0 to match verified lock)
RUN /opt/venv_audio/bin/pip install \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        qwen-tts "transformers==4.57.3" "diffusers==0.39.0" accelerate einops soundfile \
        numpy opencv-python-headless onnxruntime-gpu safetensors scipy \
    && /opt/venv_audio/bin/python -c "import importlib.metadata as m, torch, qwen_tts, diffusers, transformers, soundfile; print('venv_audio OK:', torch.__version__, transformers.__version__, 'ort:', m.version('onnxruntime-gpu'))"

# 4. Copy project application code, workflows, configs, and RunPod deployment scripts
COPY src/ /opt/ntv_app/src/
COPY configs/ /opt/ntv_app/configs/
COPY workflows/ /opt/ntv_app/workflows/
COPY tests/ /opt/ntv_app/tests/
COPY deploy/runpod_h200/ /opt/ntv_app/deploy/runpod_h200/

RUN sed -i 's/\r$//' /opt/ntv_app/deploy/runpod_h200/*.sh \
    && chmod +x /opt/ntv_app/deploy/runpod_h200/entrypoint.sh /opt/ntv_app/deploy/runpod_h200/sync_to_global.sh

# 5. Expose RunPod HTTP/SSH service ports:
#    17860 = NovelToVideo Web UI
#    18188 = ComfyUI (optional direct access)
#    8888  = JupyterLab (browser file manager & terminal)
#    22    = SSH / SCP / rsync
EXPOSE 17860 18188 8888 22

ENTRYPOINT ["/opt/ntv_app/deploy/runpod_h200/entrypoint.sh"]
