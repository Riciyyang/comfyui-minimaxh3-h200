# NovelToVideo｜RTX 4060 Laptop 8GB 写实小说短片工坊

本项目在 Windows 11 + NVIDIA GeForce RTX 4060 Laptop 8GB + 32GB 内存环境下，构建了两套完全独立运行又无缝衔接的写实影视生产工作流：

- **工作流 A（角色三视图 -> 可复用角色资产）**：导入横排三视图或正/侧/背三张单图 -> 自动切分裁剪 -> 本地视觉模型（Qwen2.5-VL-3B）建档 `character.json` -> SDXL + IP-Adapter + OpenPose 扩充多视角/景别/光照样本 -> 去重与 VLM 质检 -> `sd-scripts` 训练 SDXL LoRA（支持检查点与真实恢复） -> 自动验证并发布 `assets/characters/<id>/<version>/` 及自包含 ZIP 资产包。
- **工作流 B（中文小说 -> 写实有声带字幕短片）**：通过角色 ID 自动读取工作流 A 资产 -> MiniMax-M3（或结构化分镜导入）规划 `story/script/scenes/shots/continuity.json` 并校验连续性冲突 -> Qwen3-TTS 0.6B 生成固定音色中文配音并修订镜头时长 -> SDXL + LoRA + IP-Adapter 生成关键帧并经 VLM 预审 -> Wan2.2-TI2V-5B-GGUF 生成原生 24fps 视频 -> 多帧 VLM 连续性审核与有界重试（默认最多 2 次） -> 可选 MuseTalk 1.5 可见说话人口型同步 -> Real-ESRGAN x4plus 逐镜超分 1080p -> FFmpeg 混音压低背景音、UTF-8 字幕与双版本 MP4 交付。

---

## 硬约束保障

1. **所有文件留在项目根目录内**：所有虚拟环境（`envs/comfyui`、`envs/train`、`envs/audio`）、缓存（`cache/`）、临时文件（`temp/`）、便携运行时（`runtime/llama_cpp/`）、源码（`ComfyUI/`、`tools/`）、模型（`models/`）、数据集（`datasets/`）、训练检查点（`training/`）和输出（`projects/`、`outputs/`）严格受限于项目根目录，不修改全局 Python 或系统环境变量。
2. **所有模型仅从 ModelScope 下载**：由 `src/model_downloader.py` 按 `configs/models.lock.json` 锁定的仓库、revision 与 SHA-256 唯一下载；所有虚拟环境内置 `sitecustomize.py`，运行时强制 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 与进程级网络守卫，硬拦截 Hugging Face 及任何回退源。
3. **8GB 显存单并发调度**：严格保证 GPU 并发 = 1，切换阶段自动卸载并停止前一阶段模型进程。

---

## 目录结构

```text
PROJECT_ROOT/
  setup.ps1             # 可重复执行的项目内环境与模型安装脚本
  start.ps1             # 一键启动中文 Web UI (127.0.0.1:7860) 或纯 ComfyUI
  verify.ps1            # G0-G5 自动化自检与验收入口
  README.md             # 中文使用与故障排查说明
  PROGRESS.md           # 持续维护的开发进度与验收记录
  scripts/              # env_bootstrap.ps1 等环境隔离脚本
  runtime/              # 便携 llama.cpp CUDA 运行时
  envs/                 # 独立隔离虚拟环境 (comfyui / train / audio)
  tools/                # sd-scripts 等源码工具
  ComfyUI/              # 项目内 ComfyUI 及已审计自定义节点
  workflows/            # 可编辑 ComfyUI 工作流与 API JSON (character/ & novel/)
  configs/              # models.lock.json、依赖锁、ComfyUI 路径映射、Wan 预设
  src/                  # Python 调度器、导演、连续性、训练、音频、后期与 Web UI
  tests/                # G0 隔离测试、G3 导演与连续性冲突测试
  models/               # ModelScope 统一下载的单份模型权重
  assets/characters/    # 工作流 A 发布的版本化角色资产
  datasets/ training/   # 角色扩充数据集与 LoRA 检查点
  projects/ outputs/    # 工作流 B 项目断点、逐镜视频与最终 MP4
  logs/ docs/ reports/  # 网络审计日志、Preflight、性能与交付报告
```

---

## 快速开始

### 1. 首次安装与环境自检

```powershell
# 1) 初始化项目内隔离虚拟环境（可安全重复执行）
.\setup.ps1

# 2) 按组从 ModelScope 下载锁定模型（支持断点续传与 SHA-256 校验）
.\setup.ps1 -DownloadGroup g1_minimal
.\setup.ps1 -DownloadGroup g2_character
.\setup.ps1 -DownloadGroup g4_audio
.\setup.ps1 -DownloadGroup g4_post

# 3) 运行 G0 隔离与 ModelScope 策略自检
.\verify.ps1 -Stage G0
```

### 2. 配置导演大模型接口（默认推荐 DeepSeek，仅进程环境变量注入，绝不落盘）

```powershell
# 推荐：DeepSeek（默认 deepseek-chat，也可选 deepseek-reasoner）
$env:DEEPSEEK_API_KEY = "你的 DeepSeek API Key"
# 可选：$env:DEEPSEEK_MODEL = "deepseek-chat"

# 验证实时连通性与结构化 JSON 输出
.\verify.ps1 -Stage G3 -RunLLMLive -LLMProvider deepseek

# 其他兼容引擎示例：
# 阿里百炼 Qwen：$env:LLM_PROVIDER="dashscope"; $env:DASHSCOPE_API_KEY="..."
# MiniMax-M3：   $env:LLM_PROVIDER="minimax";   $env:MINIMAX_API_KEY="..."
```

### 3. 日常一键启动中文界面

```powershell
.\start.ps1
# 浏览器打开 http://127.0.0.1:17860
```

- **首次建角色**：进入「工作流 A｜角色三视图资产」，上传横排三视图或正/侧/背单图，输入角色名和音色，点击启动即可自动建档、扩充、训练并发布资产。
- **日常生成短片**：进入「工作流 B｜小说生成短片」，填入项目 ID、绑定角色 ID、粘贴中文小说、点击「开始生成 / 断点恢复」。
- **单独启动 ComfyUI 编辑器**（如需手工查看/编辑工作流节点）：
  ```powershell
  .\start.ps1 -ComfyOnly
  # 浏览器打开 http://127.0.0.1:8188
  ```

---

## 断点恢复与单镜重做

- **断点恢复**：工作流 B 每完成一镜即原子写入 `projects/<项目ID>/pipeline_state.json`。中断后使用相同项目 ID 重新启动，系统自动按输入哈希跳过已通过验收的镜头，绝不覆盖原始素材或已通过镜头。
- **单镜重做**：在 Web UI「单镜重做」面板输入项目 ID 与镜号（如 `S03`），系统仅重做该镜并自动复核相邻镜头连续性，再重新组装 MP4。

---

## 常见故障排查

| 现象 | 排查方式 |
|---|---|
| 提示 `MINIMAX_API_KEY 未配置` | 按上文在当前 PowerShell 进程设置 `$env:MINIMAX_API_KEY` 后重试；严禁写入代码或配置文件。 |
| 提示 `NetworkPolicyError: huggingface.co blocked` | 属正常安全拦截。请确认对应模型或分词器已通过 `src.model_downloader` 从 ModelScope 下载至 `models/`。 |
| 显存不足 (CUDA OOM) | 检查是否有其他占用显存的程序；训练会自动按 `768 -> 640 -> 512` 降级，Wan2.2 会自动回退至 `512x288 / 49f` 预设；查看 `logs/comfyui_server.log` 与 `logs/train_<id>.log`。 |
| 字幕未正确显示中文 | 确认系统存在 `Microsoft YaHei` 字体且生成的 `subtitles.srt` 为 UTF-8 编码。 |
