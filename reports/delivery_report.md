# 最终端到端验收与性能交付报告

- 交付时间：`2026-12-20T07:38:01Z`
- 目标主机：Windows 11 Pro / Intel Core Ultra 5 125H / 32 GiB RAM / **NVIDIA GeForce RTX 4060 Laptop GPU 8GB**
- 项目根目录：`F:\Agent项目\ComfyUI`（项目总磁盘占用：`59.72 GiB`）

## 1. 成片规格与核心产物

| 版本 | 规格说明 | 路径 | 完整性校验 |
|---|---|---|---|
| 原生成片 (Native) | `832x480` @ `24.0fps`, `30.375s`（原生 Wan2.2-TI2V-5B 生成，非 1080p） | `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_native.mp4` | `ok=True` |
| 后处理字幕版 (1080p) | `1920x1080` @ `24fps`, `30.375s`（由原生片经 RealESRGAN_x4plus 逐镜超分缩放至 1080p，烧录 UTF-8 字幕） | `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_1080p_subbed.mp4` | `ok=True` |
| 后处理无字幕版 (1080p) | `1920x1080` @ `24fps`（无字幕干净母版） | `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_1080p_nosub.mp4` | 同上 |
| UTF-8 字幕与混音 | SRT + 48kHz 立体声 WAV | `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\subtitles.srt`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\mixed_audio.wav` | `entries=2` |
| 带时间码抽帧审核对照表 | 全片 9 镜首/中/尾抽帧 + 时间码 | `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\frame_audit_sheet.png` | 自动 VLM 审核已落盘 |

## 2. 性能与资源实测（RTX 4060 8GB）

- 首次端到端生成总耗时（含配音、9 镜关键帧、9 镜 Wan2.2、抽帧 VLM 审核、口型与 1080p 超分）：`4997.25s`
- 中断恢复验证耗时（跳过全部已通过镜头）：`47.99s`
- 单镜重做 (`S03`) + 相邻镜头连续性复核耗时：`3286.42s`
- 峰值显存占用：`7478.0 MiB` / 8188 MiB
- 峰值系统内存占用：`24.23 GiB` / 31.61 GiB
- 镜头重生成/重试次数：`0`
- **每分钟成片估算耗时（不含首次角色 LoRA 训练与重试）**：约 **`164.52 分钟 / 分钟成片`**

## 3. 模型来源与目录隔离审计

- 已下载并校验 SHA-256 的 ModelScope 模型文件数：`40 / 41`（未启用回退项 `Q4_K_M` 未下载；其余 100% 来源于 `modelscope.cn`）。
- 进程级网络审计（`logs/network_audit.jsonl`，共 370 条记录）：
  - 允许外联域名仅 `www.modelscope.cn`（200 次）与 `cdn-lfs-cn-1.modelscope.cn`（110 次）；
  - 拦截记录 `huggingface.co`（24 次，来自自动化阻断测试）、`cdn-lfs.huggingface.co`（12 次）、`hf-mirror.com`（12 次）、`civitai.com`（12 次）；运行时推理零越权外联。
- 所有虚拟环境 (`envs/comfyui`, `envs/train`, `envs/audio`) 均注入 `sitecustomize.py`，运行时强制 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 与进程级出站网络守卫。

## 4. 逐镜抽帧视觉与连续性复核（区分自动审核与人工/Agent 视觉检查）

| 镜号 | 时间码 | 自动 VLM 审核 | 视觉复核要点与诚实缺陷记录 |
|---|---|---|---|
| `S01` | `00.00s - 03.38s` | `passed` | 林岚（米色风衣、面容一致）推开木门步入傍晚工作室，光线自然。 |
| `S02` | `03.38s - 06.75s` | `passed` | 周远（深海军蓝夹克内搭灰衫、面容一致）坐于雨窗边；景别偏近未完整带出桌面蓝色杯子（轻微构图局限）。 |
| `S03` | `06.75s - 10.12s` | `passed` | 林岚在木桌旁**以右手端起蓝色陶瓷杯并喝了一口**（动作自然，道具清晰）。 |
| `S04` | `10.12s - 13.50s` | `passed` | 周远近景抬头开口配音“车票带了吗？”（Qwen3-TTS `eric` 男声 + MuseTalk 1.5 口型同步，字幕 `10.375s→11.495s`）。 |
| `S05` | `13.50s - 16.88s` | `passed` | 林岚将蓝色陶瓷杯稳稳放回木桌，尾帧清晰可见蓝色杯子落回桌面。 |
| `S06` | `16.88s - 20.25s` | `passed` | 林岚在傍晚书架工作室微笑展示纸质车票并配音“这次没忘。”（Qwen3-TTS `vivian` 女声 + MuseTalk 1.5 口型同步，字幕 `17.125s→19.125s`）。 |
| `S07` | `20.25s - 23.62s` | `passed` | 林岚（米色风衣）与周远（深蓝夹克）双人并肩走出工作室门口，无串脸串服。 |
| `S08` | `23.62s - 27.00s` | `needs_review` | 切场至雨刚停的楼下湿润街面与暖色灯光，两人服装与身份一致；但双人左右站位与 S07/S09 略有轴线翻转（已由 VLM 自动诚实标为 `needs_review`）。 |
| `S09` | `27.00s - 30.38s` | `passed` | 雨后楼下夜街，林岚（左）将车票递给周远（右）并由周远接过；中帧纸质车票略偏大（轻微道具形态瑕疵）。 |

> 注：本次端到端验收已修复两个实测缺陷：（1）多角色参考图上传同名覆盖问题（改为 `{cid}_front.png` / `{cid}_face_crop.png`）；（2）单镜重做 `redo_single_shot()` 未继承 `last_wan_max_frames` 导致多镜哈希失配的问题（已在 `src/novel_pipeline.py` 修复，后续单镜重做仅重渲染目标镜）。此外，RIFE v4.25 权重已从 ModelScope 校验落盘，因 Wan2.2-TI2V-5B 原生即 24fps，本次交付保持原生 24fps 未做额外插帧。

## 5. 明确标注的外部阻塞与未验证项

1. **MiniMax-M3 实时 API 连通性（外部阻塞）**：目标机未配置 `MINIMAX_API_KEY`。导演模块、Schema 校验、原文可追溯性、持物手冲突检测与修复均已实现并通过测试，但本次端到端成片未使用实时 M3 输出（使用显式标记的 `manual_structured_fixture`，绝无伪造）。注入密钥后运行 `.\verify.ps1 -Stage G3 -RunM3Live` 即可补测。
2. **用户真实角色三视图素材（未验证）**：目标机未提供用户自有角色图，本次使用本地 SDXL+IP-Adapter 生成的两位原创成年测试角色（林岚、周远）完成真实扩充、训练、恢复与成片验证。
3. **用户人工终审**：已保存带时间码的抽帧审核对照表与全部成片 MP4，自动 VLM 审核与本轮视觉复核已分开记录，最终成片确认需由用户播放核验。
