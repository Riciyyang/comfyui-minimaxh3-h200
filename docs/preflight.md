# Preflight 报告｜RTX 4060 Laptop 8GB 小说转写实短片项目

- 生成时间：2026-12-20
- 项目根目录（`PROJECT_ROOT`）：`F:\Agent项目\ComfyUI`
- 开发与执行环境：已确认直连目标 Windows 11 物理主机（非远程沙箱）
- 实际开发 Agent 模型记录：Antigravity 当前会话模型（无法直接切换为 MiniMax-M3 驱动开发 Agent；运行时导演模块严格按规范对接用户授权的 MiniMax-M3 接口）

---

## 1. 目标机硬件与基础环境实测（只读探测）

| 检查项 | 实测结果 | 备注 |
|---|---|---|
| 操作系统 | Microsoft Windows 11 专业版 64 位 (`10.0.26300`) | 目标主机确认 |
| CPU | Intel(R) Core(TM) Ultra 5 125H（14 核 / 18 线程） | 适合 CPU 卸载与 FFmpeg 编解码 |
| 物理内存 | 31.61 GiB（33,150,328 KB），当前空闲 ~20.35 GiB | 需严格单 GPU 并发与显存/内存释放 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU | Compute Capability 8.9 (Ada Lovelace) |
| 显存 | 8,188 MiB 总量，空闲 7,428 MiB（约 7.25 GiB 可用） | 驱动 591.86，CUDA Runtime 13.1 |
| 显卡功耗上限 | 75 W / Max 80 W | 需监控温控与长时训练/生成稳定性 |
| 项目所在盘符 (`F:\`) | 已用 592.42 GiB / **可用 407.58 GiB** | 空间充裕，所有缓存、环境、模型与输出留在 `F:\Agent项目\ComfyUI` |
| 系统盘 (`C:\`) | 可用 31.87 GiB | 禁止向 `C:\` 写入任何缓存、模型或虚拟环境 |
| Python | `py -3.12` -> `C:\Users\yqq\AppData\Local\Programs\Python\Python312\python.exe` | 只读作为项目内 venv 基座，不修改全局包 |
| Git | `2.45.1.windows.1` | 用于拉取 ComfyUI、sd-scripts 等源码至项目内 |
| FFmpeg / FFprobe | `8.1.1-full_build`（含 libx264、aac、libass、nvenc、filter） | 系统只读调用 |
| C++ 编译器 / NVCC | `cl` / `cmake` / `nvcc` 未安装 | 优先使用预编译 PyTorch CUDA 12.4/12.6/12.8 wheel 与预编译 llama.cpp Windows CUDA 运行时 |

---

## 2. MiniMax-M3 接口与授权检查

- 环境变量只读扫描结果：当前进程与系统环境中**未配置** `MINIMAX_API_KEY`（及 `MINIMAX_BASE_URL`）。
- 遵循规范第 1 节与第 8 节：
  1. 绝不伪造 MiniMax-M3 响应，绝不擅自替换为其他未授权大模型。
  2. 完整实现真实 MiniMax-M3 客户端（支持通过进程环境变量注入 `MINIMAX_API_KEY`、`MINIMAX_BASE_URL`、`MINIMAX_MODEL`，不将密钥写入日志、工作流、版本库或交付包）、JSON Schema 校验、原文-分镜可追溯性引擎与连续性冲突检测/修复引擎。
  3. 明确将「实时 MiniMax-M3 API 调用连通性验收」标记为外部阻塞项（待用户注入 `MINIMAX_API_KEY` 后一键补测），先推进并实测其余所有独立模块（G0、G1、G2、G3 结构与冲突修复、G4 界面/配音/口型/视频/重做/恢复、G5 端到端实测成片）。

---

## 3. 模型选型、来源（仅 ModelScope）、授权与磁盘预算

所有模型权重严格限定来源于 **ModelScope 魔搭社区** (`https://www.modelscope.cn`)，并通过项目内统一下载器与 `configs/models.lock.json` 锁定 revision 与 SHA-256。

### 3.1 P0 最小闭环与核心视觉/角色模型（总下载约 23.0 GiB）

| 环节 | ModelScope 仓库 | 精确文件 | 大小 | 许可 | 兼容组件与退路 |
|---|---|---|---|---|---|
| SDXL 底模 | `stabilityai/stable-diffusion-xl-base-1.0` | `sd_xl_base_1.0.safetensors` | 6.46 GiB | OpenRAIL++ | ComfyUI + sd-scripts 单文件底模 |
| SDXL FP16 VAE | `AI-ModelScope/sdxl-vae-fp16-fix` | `sdxl_vae.safetensors` | 0.31 GiB | MIT | 解决 RTX 4060 FP16 训练/推理 NaN 风险 |
| 面部/服装 IP-Adapter | `AI-ModelScope/IP-Adapter` | `sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors` + `ip-adapter-plus-face_sdxl_vit-h.safetensors` | 1.58 GiB | Apache-2.0 | ComfyUI_IPAdapter_plus（搭配 ViT-H，不混用 bigG） |
| IP-Adapter 图像编码器 | `AI-ModelScope/IP-Adapter` | `models/image_encoder/model.safetensors` + `config.json` | 2.35 GiB | Apache-2.0 | OpenCLIP ViT-H/14 |
| Wan2.2 视频主模型 (GGUF) | `QuantStack/Wan2.2-TI2V-5B-GGUF` | `Wan2.2-TI2V-5B-Q5_K_M.gguf` | 3.55 GiB | Apache-2.0 | ComfyUI-GGUF；退路：`Q4_K_M.gguf` (3.20 GiB) / `Q6_K.gguf` (3.92 GiB) / 原生 `wan2.2_ti2v_5B_fp16.safetensors` (9.31 GiB) |
| Wan2.2 文本编码器 | `Comfy-Org/Wan-2.2` | `split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.27 GiB | Apache-2.0 | ComfyUI 原生 CLIPLoader (wan type) + CPU 卸载 |
| Wan2.2 5B 专用 VAE | `Comfy-Org/Wan-2.2` | `split_files/vae/wan2.2_vae.safetensors` | 1.31 GiB | Apache-2.0 | 5B 专用高压缩比 VAE（严禁混用 14B 的 `wan_2.1_vae`） |
| 视觉标注与抽帧审核 | `ggml-org/Qwen2.5-VL-3B-Instruct-GGUF` | `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf` | 2.58 GiB | Apache-2.0 | 项目内便携版 `llama.cpp` CUDA 推理（~3 GiB VRAM）；退路：`Qwen/Qwen3-VL-4B-Instruct` |

### 3.2 P1 正式交付组件（按需在 G2/G4 下载，总计约 7.2 GiB）

| 环节 | ModelScope 仓库 | 精确文件 | 大小 | 许可 | 用途 |
|---|---|---|---|---|---|
| 姿态检测 DWPose | `zhangjin/DWPose` | `yolox_l.onnx` + `dw-ll_ucoco_384.onnx` | 0.33 GiB | Apache-2.0 | 三视图与扩充样本姿态提取 |
| 姿态控制 ControlNet SDXL | `SDXL-LoRA/thibaud-controlnet-openpose-sdxl-1.0` | `control-lora-openposeXL2-rank256.safetensors` | 0.72 GiB | Other (非商/研究需核对) | 轻量 rank256 SDXL OpenPose ControlLoRA；Apache-2.0 备选：`lzllover/controlnet-openpose-sdxl` (2.33 GiB) |
| 中文配音 TTS | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | 全套权重 + `speech_tokenizer` | ~2.35 GiB | Apache-2.0 | 固定角色音色中文语音合成 |
| 口型同步 MuseTalk 1.5 | `AI-ModelScope/MuseTalk` + 辅助权重 | `musetalkV15/unet.pth` + `musetalk.json` + `stabilityai/sd-vae-ft-mse` + `openai-mirror/whisper-tiny` + `oddmeta/face-parse-bisent` | ~3.65 GiB | MIT / Apache-2.0 | 可见说话人口型同步 |
| 插帧 RIFE | `Comfy-Org/rife` | `frame_interpolation/rife_v4.25.safetensors` | 0.02 GiB | MIT/Other | 连续镜头插帧至 24fps（禁跨硬切） |
| 超分 Real-ESRGAN | `Comfy-Org/Real-ESRGAN_repackaged` | `RealESRGAN_x4plus.safetensors` | 0.06 GiB | BSD-3-Clause | 原生视频超分并缩放至 1080p |

### 3.3 磁盘峰值预算

- P0 + P1 模型总计：~30.2 GiB
- 三个独立项目内虚拟环境（`envs/comfyui`、`envs/train`、`envs/audio`）+ pip 缓存 + ComfyUI/sd-scripts 源码 + llama.cpp 便携运行时：~22–28 GiB
- 数据集、latent 缓存、LoRA 检查点、项目输出、临时文件与下载分片峰值：~15–25 GiB
- **预计峰值总磁盘需求**：~70–85 GiB
- **当前 `F:\` 可用空间**：**407.58 GiB**（余量 > 320 GiB，满足要求，无需清理任何用户文件）

---

## 4. 环境隔离与安全边界说明

1. **三套独立虚拟环境**（全部位于 `PROJECT_ROOT\envs\`）：
   - `envs\comfyui`：ComfyUI、ComfyUI-GGUF、ComfyUI_IPAdapter_plus、Web UI 与主调度引擎。
   - `envs\train`：sd-scripts（kohya-ss）、bitsandbytes/AdamW8bit、accelerate、safetensors、xformers/sdpa，专用于 SDXL LoRA 训练。
   - `envs\audio`：Qwen3-TTS、soundfile、MuseTalk 1.5 推理依赖、whisper/torchaudio，隔离语音与视觉推理版本冲突。
2. **目录隔离与防逃逸**：
   - 所有脚本入口先 dot-source `scripts\env_bootstrap.ps1`，配置所有临时目录、编译缓存与包缓存至项目内，并设置 `PYTHONNOUSERSITE=1`、`PIP_NO_USER=1`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。
   - `src\paths.py` 对所有读写路径、用户导入素材和压缩包成员执行规范化校验，拒绝绝对路径逃逸、`..` 穿越、符号链接及 Windows 目录联接（Reparse Point）。
3. **模型来源强制拦截与审计**：
   - 每个虚拟环境注入 `sitecustomize.py`，自动加载 `src\network_guard.py`，在 Python `socket.getaddrinfo`、`urllib` 与 `http.client` 层拦截一切指向 Hugging Face (`huggingface.co`, `hf-mirror.com`, `cdn-lfs.huggingface.co`, `civitai.com`) 等禁止模型站的出站连接，并记录所有出站解析日志至 `logs\network_audit.jsonl`。
   - **可核查范围与系统级审计盲区**：
     - 可核查：所有 Python 进程及子进程的文件读写边界、环境变量、pip/uv/torch/modelscope/cuda 缓存落点、Python 层网络访问审计。
     - 系统级盲区：Windows 系统本身（如 DWM、显卡驱动全局着色器缓存的底层系统回退、杀软扫描、系统 DLL 读取 `C:\Windows\Temp`）无法由非管理员用户态进程完全拦截；已通过 `CUDA_CACHE_PATH`、`TEMP`、`TMP`、`TMPDIR` 最大程度收拢至项目内，并在验收时核查项目内缓存增长与零越界写入。
