# 开发进度与验收记录（PROGRESS）

- 项目根目录：`F:\Agent项目\ComfyUI`
- 最近更新时间：`2026-12-20T07:38:11Z`
- 状态数据源：`reports/status.json`

## 阶段总览

| 阶段 | 名称 | 状态 | 最近更新 |
|---|---|---|---|
| G0 | 环境与隔离 | `passed` | 2026-12-20T03:03:13Z |
| G1 | 最小闭环 | `passed` | 2026-12-20T03:52:16Z |
| G2 | 角色工作流 | `passed` | 2026-12-20T04:39:47Z |
| G3 | 导演与分镜 | `partial_passed_m3_blocked` | 2026-12-20T04:40:19Z |
| G4 | 有声短片 | `passed` | 2026-12-20T07:38:11Z |
| G5 | 正式交付 | `partial_passed_m3_blocked` | 2026-12-20T07:38:11Z |

## 外部阻塞项

- **[G3] `missing_minimax_m3_api_key`**: 当前系统与进程环境变量中未检测到 MINIMAX_API_KEY，实时 MiniMax-M3 API 连通性验证暂处于外部阻塞状态（严禁伪造 M3 响应或擅自替换未授权模型）。  
  解决方式：在启动前通过进程环境变量注入 MINIMAX_API_KEY（及可选 MINIMAX_BASE_URL / MINIMAX_MODEL），然后运行 .erify.ps1 -Stage G3 -RunM3Live。

## 阶段执行明细

### G0 — 环境与隔离 (`passed`)

- **时间**：`2026-12-20T03:03:13Z` | **结果**：`passed` | **耗时**：`0.58s`
  - **命令**：`setup.ps1; verify.ps1 -Stage G0`
  - **输入版本**：`lockfile-v1.0.0`
  - **输出路径**：`docs/preflight.md`, `scripts/env_bootstrap.ps1`, `configs/models.lock.json`, `envs/comfyui/Lib/site-packages/sitecustomize.py`, `src/paths.py`, `src/network_guard.py`, `src/model_downloader.py`, `tests/test_g0_isolation.py`
  - **指标**：`{"tests_passed": 7, "disk_free_f_gb": 407.58, "vram_total_mib": 8188, "vram_free_mib": 7428, "ram_total_gib": 31.61}`
  - **下一步**：Install ComfyUI, ComfyUI-GGUF, ComfyUI_IPAdapter_plus into envs/comfyui, download G1 P0 models from ModelScope, and run SDXL -> Wan2.2 minimal loop.

### G1 — 最小闭环 (`passed`)

- **时间**：`2026-12-20T03:52:16Z` | **结果**：`passed` | **耗时**：`584.34s`
  - **命令**：`envs/comfyui/Scripts/python.exe -m src.g1_benchmark`
  - **输入版本**：`sdxl_base_1.0 + Wan2.2-TI2V-5B-Q5_K_M`
  - **输出路径**：`reports/g1_benchmark.json`, `configs/wan22_preset.json`, `workflows/novel/sdxl_keyframe_api.json`, `workflows/novel/wan22_ti2v_5b_api.json`, `F:\Agent项目\ComfyUI\outputs\g1_minimal\keyframe\g1_sdxl_keyframe_00001_.png`, `F:\Agent项目\ComfyUI\outputs\g1_minimal\p1_512x288_33f\g1_p1_512x288_33f.mp4`, `F:\Agent项目\ComfyUI\outputs\g1_minimal\p2_640x352_49f\g1_p2_640x352_49f.mp4`, `F:\Agent项目\ComfyUI\outputs\g1_minimal\p3_832x480_81f\g1_p3_832x480_81f.mp4`
  - **指标**：`{"sdxl_sec": 17.17, "sdxl_peak_vram_mib": 7412.0, "wan_passed_presets": ["p1_512x288_33f", "p2_640x352_49f", "p3_832x480_81f"], "selected_preset": "p3_832x480_81f", "selected_wan_sec": 299.36, "selected_wan_peak_vram_mib": 6578.0, "selected_wan_peak_ram_gib": 26.73}`
  - **下一步**：Proceed to G2: download G2 models (IP-Adapter, OpenCLIP ViT-H, Qwen2.5-VL, DWPose, ControlNet), setup sd-scripts training env, and run Workflow A end-to-end.

### G2 — 角色工作流 (`passed`)

- **时间**：`2026-12-20T04:39:47Z` | **结果**：`passed` | **耗时**：`1420.77s`
  - **命令**：`envs/comfyui/Scripts/python.exe -m src.run_g2_characters`
  - **输入版本**：`locally_generated_3view_v1 + sdxl_base_1.0 + sd-scripts`
  - **输出路径**：`reports/g2_characters_report.json`, `assets/characters/char_linlan/v1/lora/char_linlan_v1.safetensors`, `F:\Agent项目\ComfyUI\outputs\exports\char_linlan_v1_bundle.zip`, `F:\Agent项目\ComfyUI\outputs\g2_reload_verify\char_linlan\reload_verify_char_linlan_00001_.png`, `assets/characters/char_zhouyuan/v1/lora/char_zhouyuan_v1.safetensors`, `F:\Agent项目\ComfyUI\outputs\exports\char_zhouyuan_v1_bundle.zip`, `F:\Agent项目\ComfyUI\outputs\g2_reload_verify\char_zhouyuan\reload_verify_char_zhouyuan_00001_.png`
  - **指标**：`{"characters_published": ["char_linlan", "char_zhouyuan"], "all_fresh_reloads_ok": true, "resume_training_verified": true}`
  - **下一步**：Complete G4 audio/lipsync/post-processing environment setup and run end-to-end Workflow B (G4 & G5).

### G3 — 导演与分镜 (`partial_passed_m3_blocked`)

- **时间**：`2026-12-20T04:40:19Z` | **结果**：`partial_passed_m3_blocked` | **耗时**：`0.05s`
  - **命令**：`verify.ps1 -Stage G3`
  - **输入版本**：`director-v1.0.0 + acceptance_story_schema`
  - **输出路径**：`src/minimax_client.py`, `src/director.py`, `src/continuity.py`, `tests/test_g3_director.py`
  - **指标**：`{"unit_tests_passed": 5, "held_hand_conflict_detect_and_fix": true, "live_m3_api_verified": false}`
  - **错误/告警**：外部阻塞：缺少 MINIMAX_API_KEY，实时 MiniMax-M3 API 调用尚未执行（未伪造响应或替换模型）。
  - **下一步**：Complete G4/G5 real audio, lip-sync, upscale, UI, and 30-60s end-to-end video delivery.

### G4 — 有声短片 (`passed`)

- **时间**：`2026-12-20T07:38:11Z` | **结果**：`passed` | **耗时**：`8335.59s`
  - **命令**：`envs/comfyui/Scripts/python.exe -m src.run_g5_delivery`
  - **输入版本**：`char_linlan:v1 + char_zhouyuan:v1 + Qwen3-TTS + Wan2.2-5B + RealESRGAN`
  - **输出路径**：`F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_native.mp4`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_1080p_subbed.mp4`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_1080p_nosub.mp4`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\subtitles.srt`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\frame_audit_sheet.png`
  - **指标**：`{"ui_smoke_ok": true, "resume_sec": 47.99, "redo_s03_sec": 3286.42, "duration_sec": 30.375, "peak_vram_mib": 7478.0, "peak_ram_gib": 24.23}`
  - **下一步**：Finalize G5 delivery report and audit checklist.

### G5 — 正式交付 (`partial_passed_m3_blocked`)

- **时间**：`2026-12-20T07:38:11Z` | **结果**：`partial_passed_m3_blocked` | **耗时**：`8335.59s`
  - **命令**：`envs/comfyui/Scripts/python.exe -m src.run_g5_delivery`
  - **输入版本**：`fixed_acceptance_story (30-60s end-to-end)`
  - **输出路径**：`reports/delivery_report.md`, `reports/g5_delivery_summary.json`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_native.mp4`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_1080p_subbed.mp4`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\final_1080p_nosub.mp4`, `F:\Agent项目\ComfyUI\projects\acceptance_demo\deliverables\frame_audit_sheet.png`
  - **指标**：`{"native_duration_sec": 30.375, "native_integrity_ok": true, "post_integrity_ok": true, "est_min_per_1min_film_no_train": 164.52, "project_disk_gb": 59.72}`
  - **错误/告警**：MiniMax-M3 实时 API 调用因缺少 MINIMAX_API_KEY 处于外部阻塞，本次成片分镜使用明确标注的非 M3 结构化测试剧本（未伪造 M3 响应）。; 用户实际角色三视图未提供，使用本地 SDXL 生成的两位原创测试角色完成全流程真实训练与渲染。
  - **下一步**：用户注入 MINIMAX_API_KEY 并放入真实角色三视图后即可运行完整闭环。

