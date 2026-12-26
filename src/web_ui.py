"""Chinese Web UI for Workflow A (Character Assets) and Workflow B (Novel to Short Film).

Binds strictly to 127.0.0.1. Zero external CDN assets (100% offline self-contained HTML/CSS/JS).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
import uvicorn

from src.character_registry import export_character_bundle, list_character_assets, load_character_asset
from src.character_workflow import run_workflow_a
from src.comfy_workflows import align_minimax_h3_frames, build_minimax_h3_fl2va_workflow
from src.comfyui_client import ComfyUIClient
from src.env_isolation import configure_project_env, verify_isolation
from src.ffmpeg_utils import images_to_mp4, mux_audio_and_subtitles, probe_media
from src.gpu_monitor import query_gpu_stats, query_system_ram_gib
from src.llm_client import DirectorLLMClient, get_providers_status
from src.model_downloader import load_lockfile
from src.network_guard import read_audit_events
from src.novel_pipeline import NovelToVideoPipeline, _resolve_minimax_h3_weights
from src.paths import atomic_write_json, ensure_within_project, get_project_root

configure_project_env(policy="runtime")

app = FastAPI(title="NovelToVideo RTX 4060 8GB Studio", version="1.0.0")

_JOBS: dict[str, dict[str, Any]] = {}
_GPU_LOCK = threading.Lock()


def _run_bg_job(job_id: str, fn, *args, **kwargs) -> None:
    _JOBS[job_id]["status"] = "queued_waiting_gpu"
    with _GPU_LOCK:
        _JOBS[job_id]["status"] = "running"
        _JOBS[job_id]["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            res = fn(*args, **kwargs)
            _JOBS[job_id]["status"] = "completed"
            _JOBS[job_id]["result"] = res
        except Exception as exc:
            _JOBS[job_id]["status"] = "failed"
            _JOBS[job_id]["error"] = str(exc)
            _JOBS[job_id]["traceback"] = traceback.format_exc()
            traceback.print_exc()
        finally:
            _JOBS[job_id]["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.get("/api/system/status")
def api_system_status() -> dict[str, Any]:
    lock = load_lockfile()
    llm = DirectorLLMClient()
    providers = get_providers_status()
    models_root = Path(os.environ["NTV_MODELS_DIR"]).resolve() if os.environ.get("NTV_MODELS_DIR") else (get_project_root() / "models")
    rv_ok = (models_root / "checkpoints" / "RealVisXL_V5.0_fp16.safetensors").is_file() or (get_project_root() / "models" / "checkpoints" / "RealVisXL_V5.0_fp16.safetensors").is_file()
    h3_ok = any(
        (models_root / "diffusion_models" / fn).is_file() or (get_project_root() / "models" / "diffusion_models" / fn).is_file()
        for fn in ("minimax_h3_fl2va_bf16.safetensors", "minimax_h3_fl2va_pruned_fp8_scaled.safetensors", "minimax_h3_fl2va_pruned_w6a8.safetensors")
    )
    return {
        "gpu": query_gpu_stats(),
        "ram": query_system_ram_gib(),
        "isolation": verify_isolation(),
        "models_root": str(models_root),
        "gpu_tier": os.environ.get("NTV_H3_TIER", "auto"),
        "director_llm": {
            "active_provider": llm.provider,
            "configured": llm.is_configured,
            "model": llm.model,
            "base_url": llm.base_url,
            "api_key_env": llm.api_key_env_name,
            "providers": providers,
        },
        "minimax_m3": providers.get("minimax", {}),
        "photoreal_checkpoint": "RealVisXL_V5.0_fp16.safetensors" if rv_ok else "missing",
        "video_engine_default": "minimax_h3" if h3_ok else "wan22",
        "minimax_h3_ready": h3_ok,
        "models_total": len(lock.get("models", [])),
        "models_verified": len([m for m in lock.get("models", []) if str(m.get("verification_status", "")).startswith("verified")]),
        "network_audit_tail": read_audit_events()[-20:],
    }


@app.get("/api/characters")
def api_list_characters() -> dict[str, Any]:
    return {"characters": list_character_assets()}


@app.get("/api/characters/{character_id}")
def api_get_character(character_id: str) -> dict[str, Any]:
    try:
        return load_character_asset(character_id, version="latest")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/characters/{character_id}/export")
def api_export_character(character_id: str) -> dict[str, Any]:
    zip_path = export_character_bundle(character_id, version="latest")
    return {"ok": True, "bundle_zip": str(zip_path)}


@app.post("/api/workflow_a/run")
async def api_run_workflow_a(
    character_id: str = Form(...),
    name: str = Form(...),
    aliases: str = Form(""),
    description: str = Form(""),
    speaker: str = Form("Vivian"),
    target_samples: int = Form(24),
    total_steps: int = Form(240),
    sheet_file: Optional[UploadFile] = File(None),
    front_file: Optional[UploadFile] = File(None),
    side_file: Optional[UploadFile] = File(None),
    back_file: Optional[UploadFile] = File(None),
) -> dict[str, Any]:
    root = get_project_root()
    up_dir = ensure_within_project(root / "temp" / "ui_uploads" / f"{character_id}_{uuid.uuid4().hex[:8]}")
    up_dir.mkdir(parents=True, exist_ok=True)

    async def _save(uf: Optional[UploadFile], fname: str) -> Optional[Path]:
        if uf is None or not uf.filename:
            return None
        dst = ensure_within_project(up_dir / fname, base_dir=up_dir)
        dst.write_bytes(await uf.read())
        return dst

    sheet_p = await _save(sheet_file, "sheet.png")
    front_p = await _save(front_file, "front.png")
    side_p = await _save(side_file, "side.png")
    back_p = await _save(back_file, "back.png")

    if not sheet_p and not (front_p and side_p and back_p):
        raise HTTPException(status_code=400, detail="请上传一张横排三视图，或同时上传正面、侧面、背面三张单图。")

    alias_list = [a.strip() for a in aliases.replace("，", ",").split(",") if a.strip()]
    trigger = f"ntv_{character_id}"
    version = time.strftime("v%Y%m%d_%H%M%S")
    job_id = f"wfa_{uuid.uuid4().hex[:8]}"
    _JOBS[job_id] = {"job_id": job_id, "type": "workflow_a", "status": "created"}

    th = threading.Thread(
        target=_run_bg_job,
        args=(job_id, run_workflow_a),
        kwargs={
            "character_id": character_id,
            "version": version,
            "name": name,
            "aliases": alias_list,
            "trigger_word": trigger,
            "description": description,
            "source_origin": "user_uploaded_ui",
            "input_sheet": sheet_p,
            "front_path": front_p,
            "side_path": side_p,
            "back_path": back_p,
            "voice_config": {"engine": "Qwen3-TTS-12Hz-0.6B-CustomVoice", "speaker": speaker, "language": "Chinese"},
            "target_samples": int(target_samples),
            "total_steps": int(total_steps),
            "resume_split_step": max(40, int(total_steps) // 2),
        },
        daemon=True,
    )
    th.start()
    return {"ok": True, "job_id": job_id}


@app.post("/api/workflow_b/run")
def api_run_workflow_b(payload: dict[str, Any]) -> dict[str, Any]:
    project_id = str(payload.get("project_id", "")).strip() or f"proj_{time.strftime('%Y%m%d_%H%M%S')}"
    novel_text = str(payload.get("novel_text", "")).strip()
    character_ids = list(payload.get("character_ids", []))
    if not novel_text:
        raise HTTPException(status_code=400, detail="请粘贴中文小说文本。")
    if not character_ids:
        raise HTTPException(status_code=400, detail="请至少绑定一个已发布的角色资产 ID。")

    job_id = f"wfb_{uuid.uuid4().hex[:8]}"
    _JOBS[job_id] = {"job_id": job_id, "type": "workflow_b", "project_id": project_id, "status": "created"}

    def _exec():
        pipe = NovelToVideoPipeline(project_id)
        return pipe.run(
            novel_text=novel_text,
            character_ids=character_ids,
            alias_bindings=payload.get("alias_bindings", {}),
            llm_provider=str(payload.get("llm_provider", "deepseek")).strip() or "deepseek",
            llm_model=(str(payload.get("llm_model", "")).strip() or None),
            video_engine=str(payload.get("video_engine", "auto")).strip() or "auto",
            enable_tts=bool(payload.get("enable_tts", True)),
            enable_lipsync=bool(payload.get("enable_lipsync", True)),
            enable_upscale_1080p=bool(payload.get("enable_upscale_1080p", True)),
            enable_subtitles=bool(payload.get("enable_subtitles", True)),
        )

    threading.Thread(target=_run_bg_job, args=(job_id, _exec), daemon=True).start()
    return {"ok": True, "job_id": job_id, "project_id": project_id}


@app.post("/api/workflow_b/redo_shot")
def api_redo_shot(payload: dict[str, Any]) -> dict[str, Any]:
    project_id = str(payload.get("project_id", "")).strip()
    shot_id = str(payload.get("shot_id", "")).strip()
    novel_text = str(payload.get("novel_text", "")).strip()
    character_ids = list(payload.get("character_ids", []))
    prompt_override = payload.get("prompt_override")
    if not project_id or not shot_id:
        raise HTTPException(status_code=400, detail="缺少 project_id 或 shot_id。")

    job_id = f"redo_{uuid.uuid4().hex[:8]}"
    _JOBS[job_id] = {"job_id": job_id, "type": "redo_shot", "project_id": project_id, "shot_id": shot_id, "status": "created"}

    def _exec():
        pipe = NovelToVideoPipeline(project_id)
        return pipe.redo_single_shot(
            shot_id=shot_id,
            novel_text=novel_text,
            character_ids=character_ids,
            prompt_override=prompt_override,
        )

    threading.Thread(target=_run_bg_job, args=(job_id, _exec), daemon=True).start()
    return {"ok": True, "job_id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict[str, Any]:
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return _JOBS[job_id]


@app.get("/api/projects")
def api_list_projects() -> dict[str, Any]:
    proot = ensure_within_project(get_project_root() / "projects")
    proot.mkdir(parents=True, exist_ok=True)
    items = []
    for p in sorted(proot.iterdir()):
        if p.is_dir():
            st_file = p / "pipeline_state.json"
            state = json.loads(st_file.read_text(encoding="utf-8")) if st_file.is_file() else {}
            items.append(
                {
                    "project_id": p.name,
                    "updated_at": state.get("updated_at"),
                    "shots_count": len(state.get("shots", {})),
                    "has_delivery": bool(state.get("last_delivery")),
                    "deliverables": state.get("last_delivery", {}).get("deliverables", {}),
                }
            )
    return {"projects": items}


@app.get("/api/files")
def api_serve_file(relpath: str):
    target = ensure_within_project(get_project_root() / relpath, allow_nonexistent=False)
    return FileResponse(str(target))


@app.get("/api/direct_h3/list")
def api_list_direct_h3() -> dict[str, Any]:
    out_dir = ensure_within_project(get_project_root() / "outputs" / "direct_h3")
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, Any]] = []
    for mp4 in sorted(out_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
        meta_p = mp4.with_suffix(".json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        rel = f"outputs/direct_h3/{mp4.name}"
        clips.append(
            {
                "clip_id": mp4.stem,
                "video_relpath": rel,
                "video_url": f"/api/files?relpath={rel}",
                "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
                "created_at": meta.get("created_at"),
                "prompt": meta.get("prompt", ""),
                "mode": meta.get("mode", "t2va"),
                "resolution": meta.get("resolution", ""),
                "duration_sec": meta.get("duration_sec"),
                "seed": meta.get("seed"),
            }
        )
    return {"clips": clips}


@app.post("/api/direct_h3/run")
async def api_run_direct_h3(
    prompt: str = Form(...),
    resolution: str = Form("1344x768"),
    length: int = Form(124),
    steps: int = Form(20),
    seed: int = Form(-1),
    use_turbo: bool = Form(False),
    first_frame: Optional[UploadFile] = File(None),
    last_frame: Optional[UploadFile] = File(None),
) -> dict[str, Any]:
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise HTTPException(status_code=400, detail="请输入视频提示词（支持中英文画面、运镜、对白与音效描述）。")

    try:
        w_str, h_str = resolution.lower().split("x", 1)
        width, height = int(w_str), int(h_str)
    except Exception:
        width, height = 1344, 768

    clip_id = f"h3_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
    root = get_project_root()
    out_dir = ensure_within_project(root / "outputs" / "direct_h3")
    work_dir = ensure_within_project(root / "temp" / f"direct_{clip_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    async def _save_opt(f: Optional[UploadFile], name: str) -> Optional[Path]:
        if f is None or not f.filename:
            return None
        ext = Path(f.filename).suffix or ".png"
        dst = ensure_within_project(work_dir / f"{name}{ext}", base_dir=work_dir)
        dst.write_bytes(await f.read())
        return dst

    first_p = await _save_opt(first_frame, "first_frame")
    last_p = await _save_opt(last_frame, "last_frame")
    eff_seed = int(seed) if int(seed) >= 0 else int(uuid.uuid4().int % 2_000_000_000)
    eff_length = align_minimax_h3_frames(max(22, min(362, int(length))))

    job_id = f"h3_{uuid.uuid4().hex[:8]}"
    _JOBS[job_id] = {"job_id": job_id, "type": "direct_h3", "clip_id": clip_id, "status": "created"}

    def _exec() -> dict[str, Any]:
        import shutil

        vram_mode = os.environ.get("NTV_COMFY_VRAM_MODE") or "highvram"
        if vram_mode == "auto":
            vram_mode = "highvram"
        client = ComfyUIClient(vram_mode=vram_mode)
        try:
            client.start(startup_timeout=240)
            up_first = client.upload_image(first_p, overwrite=True, upload_name=f"{clip_id}_first.png") if first_p else None
            up_last = client.upload_image(last_p, overwrite=True, upload_name=f"{clip_id}_last.png") if last_p else None

            h3_weights = _resolve_minimax_h3_weights()
            turbo_lora = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" if use_turbo else None
            eff_steps = 8 if turbo_lora else max(8, min(40, int(steps)))

            wf = build_minimax_h3_fl2va_workflow(
                positive_prompt=clean_prompt,
                first_frame_name=up_first,
                last_frame_name=up_last,
                width=width,
                height=height,
                length=eff_length,
                steps=eff_steps,
                seed=eff_seed,
                unet_name=h3_weights["unet_name"],
                clip_name=h3_weights["clip_name"],
                video_vae_name=h3_weights["video_vae_name"],
                audio_vae_name=h3_weights["audio_vae_name"],
                turbo_lora_name=turbo_lora,
                save_native_audio=True,
                filename_prefix=clip_id,
            )
            raw_dir = ensure_within_project(work_dir / "raw", base_dir=work_dir)
            res = client.run_workflow(wf, raw_dir, timeout_sec=1800)
            pngs = sorted([Path(p) for p in res["saved_files"] if p.lower().endswith(".png")])
            auds = sorted([Path(p) for p in res["saved_files"] if p.lower().endswith((".flac", ".wav", ".mp3"))])
            if not pngs:
                raise RuntimeError("MiniMax-H3 did not produce any video frames.")

            seq_dir = ensure_within_project(work_dir / "seq", base_dir=work_dir)
            seq_dir.mkdir(parents=True, exist_ok=True)
            for idx, p in enumerate(pngs):
                (seq_dir / f"f_{idx:05d}.png").write_bytes(p.read_bytes())

            vid_only = ensure_within_project(work_dir / f"{clip_id}_vid.mp4", base_dir=work_dir)
            images_to_mp4(str(seq_dir / "f_%05d.png"), vid_only, fps=24.0, crf=16)

            final_mp4 = ensure_within_project(out_dir / f"{clip_id}.mp4", base_dir=out_dir)
            if auds:
                mux_audio_and_subtitles(vid_only, auds[0], final_mp4, burn_subtitles=False)
            else:
                shutil.copy2(vid_only, final_mp4)

            pinfo = probe_media(final_mp4)
            rel = f"outputs/direct_h3/{final_mp4.name}"
            mode_tag = "fl2va" if (up_first and up_last) else ("i2va" if up_first else "t2va")
            meta = {
                "clip_id": clip_id,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mode": mode_tag,
                "prompt": clean_prompt,
                "resolution": f"{width}x{height}",
                "frames": len(pngs),
                "steps": eff_steps,
                "seed": eff_seed,
                "duration_sec": pinfo.get("duration_sec"),
                "has_audio": bool(pinfo.get("has_audio")),
                "video_relpath": rel,
                "video_url": f"/api/files?relpath={rel}",
            }
            atomic_write_json(out_dir / f"{clip_id}.json", meta)
            return meta
        finally:
            client.stop()
            shutil.rmtree(work_dir, ignore_errors=True)

    threading.Thread(target=_run_bg_job, args=(job_id, _exec), daemon=True).start()
    return {"ok": True, "job_id": job_id, "clip_id": clip_id}


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NovelToVideo · RTX 4060 8GB 写实小说短片工坊</title>
<style>
  :root { --bg:#0f1218; --card:#171c26; --border:#273042; --accent:#4c8bf5; --ok:#2ecc71; --warn:#f39c12; --text:#e8edf5; --muted:#8f9bb3; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:"Microsoft YaHei",system-ui,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:#131722; }
  header h1 { margin:0; font-size:18px; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; background:#1f293d; color:#a8c5ff; }
  nav { display:flex; gap:8px; padding:12px 24px; border-bottom:1px solid var(--border); background:#131722; }
  nav button { background:transparent; color:var(--muted); border:1px solid var(--border); padding:8px 16px; border-radius:8px; cursor:pointer; }
  nav button.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  main { max-width:1180px; margin:20px auto; padding:0 20px; }
  .panel { display:none; }
  .panel.active { display:block; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  label { display:block; font-size:13px; color:var(--muted); margin:8px 0 4px; }
  input, textarea, select { width:100%; background:#0e121a; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:9px 11px; font-size:14px; }
  textarea { min-height:110px; resize:vertical; }
  .btn { background:var(--accent); color:#fff; border:none; padding:10px 18px; border-radius:8px; cursor:pointer; font-weight:600; margin-top:10px; }
  .btn.secondary { background:#273042; }
  pre { background:#0b0e14; border:1px solid var(--border); border-radius:8px; padding:12px; overflow:auto; max-height:320px; font-size:12px; }
  .row { display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
</style>
</head>
<body>
<header>
  <h1>NovelToVideo · 写实小说短片工坊 (H200 MiniMax-H3 / 多卡自适应)</h1>
  <div class="row">
    <span class="badge" id="gpuBadge">GPU 检测中...</span>
    <span class="badge" id="m3Badge">MiniMax-M3 检测中...</span>
  </div>
</header>
<nav>
  <button class="active" onclick="showTab('tabB', this)">工作流 B｜小说生成短片</button>
  <button onclick="showTab('tabH3', this)">极速直出｜MiniMax-H3 文生/图生视频</button>
  <button onclick="showTab('tabA', this)">工作流 A｜角色三视图资产</button>
  <button onclick="showTab('tabS', this)">系统状态与安全审计</button>
</nav>
<main>
  <section id="tabB" class="panel active">
    <div class="card">
      <h3>日常一键生成写实有声短片</h3>
      <div class="grid">
        <div>
          <label>项目 ID（恢复断点请填原项目 ID）</label>
          <input id="projId" value="acceptance_demo" />
        </div>
        <div>
          <label>绑定已发布角色资产 ID（逗号分隔，自动读取工作流 A 资产）</label>
          <input id="charIds" value="char_linlan,char_zhouyuan" />
        </div>
      </div>
      <div class="grid">
        <div>
          <label>视频生成引擎（H200 自动启用满血 BF16 MiniMax-H3）</label>
          <select id="videoEngine">
            <option value="auto" selected>自动检测（H200 → MiniMax-H3 满血 / 本地 → Wan2.2）</option>
            <option value="minimax_h3">MiniMax-H3 满血 BF16（20步 · 1344×768 · H200/B300）</option>
            <option value="minimax_h3_turbo">MiniMax-H3 满血 + 8步 Turbo LoRA（快速 · H200/B300）</option>
            <option value="wan22">Wan2.2-TI2V-5B（本地 8GB 显存模式）</option>
          </select>
        </div>
        <div>
          <label>导演大模型模型 ID（留空用默认，如 deepseek-chat）</label>
          <input id="llmModel" value="deepseek-chat" />
        </div>
      </div>
      <div class="grid">
        <div>
          <label>导演大模型引擎（密钥由环境变量注入，不落盘）</label>
          <select id="llmProvider" onchange="onProviderChange()">
            <option value="deepseek" selected>DeepSeek（推荐，读取 DEEPSEEK_API_KEY）</option>
            <option value="dashscope">阿里百炼 Qwen（读取 DASHSCOPE_API_KEY）</option>
            <option value="minimax">MiniMax-M3（读取 MINIMAX_API_KEY）</option>
            <option value="custom">自定义 OpenAI 兼容（读取 LLM_API_KEY）</option>
          </select>
        </div>
        <div></div>
      </div>
      <label>中文小说段落</label>
      <textarea id="novelText">傍晚，林岚推开工作室的门。周远坐在窗边，桌上放着一只蓝色杯子。林岚走到桌边，右手拿起杯子，喝了一口。周远抬头问：“车票带了吗？”她把杯子放回桌上，从左侧衣袋里取出车票，笑着说：“这次没忘。”两人走出工作室。到了楼下，雨刚停，林岚把车票交到周远手中。</textarea>
      <div class="row" style="margin-top:8px;">
        <label><input type="checkbox" id="optTts" checked style="width:auto;" /> 中文配音 (Qwen3-TTS)</label>
        <label><input type="checkbox" id="optUpscale" checked style="width:auto;" /> Real-ESRGAN 1080p 超分</label>
        <label><input type="checkbox" id="optSub" checked style="width:auto;" /> 烧录 UTF-8 字幕</label>
        <label><input type="checkbox" id="optLip" checked style="width:auto;" /> 可见说话人口型同步 (MuseTalk 平滑窗)</label>
      </div>
      <button class="btn" onclick="runWorkflowB()">开始生成 / 断点恢复</button>
      <button class="btn secondary" onclick="refreshProjects()">刷新项目列表</button>
      <pre id="wfbOut">等待任务提交...</pre>
    </div>
    <div class="card">
      <h3>单镜重做（自动复核相邻镜头与连续性）</h3>
      <div class="grid">
        <div><label>项目 ID</label><input id="redoProj" value="acceptance_demo" /></div>
        <div><label>镜号 (如 S03)</label><input id="redoShot" value="S03" /></div>
      </div>
      <label>可选覆盖提示词（留空则按新种子重试）</label>
      <input id="redoPrompt" placeholder="可选" />
      <button class="btn secondary" onclick="redoShot()">重做单镜并重新成片</button>
    </div>
    <div class="card">
      <h3>已有项目与成片交付</h3>
      <div id="projVideos" style="margin-bottom:12px;"></div>
      <pre id="projList">加载中...</pre>
    </div>
  </section>

  <section id="tabH3" class="panel">
    <div class="card">
      <h3>MiniMax-H3 满血极速直出（纯文本 T2VA / 首帧 I2VA / 首尾帧 FL2VA · 带原生同步音效）</h3>
      <p style="color:var(--muted);font-size:13px;margin-top:0;">跳过 DeepSeek 分镜与角色 LoRA，直接输入中英文提示词（可同时写画面、运镜、人物对白与环境音效），由 H200 满血 MiniMax-H3 直接生成高清有声视频。</p>
      <label>视频提示词（支持中文或英文，可包含台词与音效描述）</label>
      <textarea id="h3Prompt" placeholder="例如：黄昏细雨中的上海街头，一名穿深蓝色风衣的年轻女子撑着透明雨伞缓缓回头微笑，轻声说：“好久不见。”雨水滴落伞面的沙沙声与远处柔和的城市车流声，35mm 电影胶片质感，ARRI Alexa 拍摄，浅景深缓推镜头。"></textarea>
      <div class="grid">
        <div>
          <label>画面尺寸（分辨率）</label>
          <select id="h3Res">
            <option value="1344x768" selected>1344×768（16:9 电影横屏 · 满血原生）</option>
            <option value="768x1344">768×1344（9:16 竖屏短视频）</option>
            <option value="1024x1024">1024×1024（1:1 方形）</option>
          </select>
        </div>
        <div>
          <label>视频时长（24fps · 自动对齐 17k+5 帧格）</label>
          <select id="h3Len">
            <option value="124" selected>约 5.2 秒（124 帧 · 推荐默认）</option>
            <option value="158">约 6.6 秒（158 帧）</option>
            <option value="209">约 8.7 秒（209 帧）</option>
            <option value="243">约 10.1 秒（243 帧）</option>
          </select>
        </div>
      </div>
      <div class="grid">
        <div>
          <label>采样步数（20 步为官方满血质量）</label>
          <input id="h3Steps" type="number" value="20" min="8" max="40" />
        </div>
        <div>
          <label>随机种子（-1 为每次随机）</label>
          <input id="h3Seed" type="number" value="-1" />
        </div>
      </div>
      <div class="grid">
        <div>
          <label>可选首帧图片（不传 = 纯文生有声视频）</label>
          <input type="file" id="h3First" accept="image/*" />
        </div>
        <div>
          <label>可选尾帧图片（与首帧同时传 = 首尾帧平滑过渡）</label>
          <input type="file" id="h3Last" accept="image/*" />
        </div>
      </div>
      <div class="row" style="margin-top:8px;">
        <button class="btn" onclick="runDirectH3()">立即生成满血有声视频</button>
        <button class="btn secondary" onclick="refreshDirectH3()">刷新直出视频库</button>
      </div>
      <div id="h3PlayerBox" style="margin-top:14px;"></div>
      <pre id="h3Out">等待任务提交...</pre>
    </div>
    <div class="card">
      <h3>已生成的极速直出视频</h3>
      <div id="h3Gallery" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px;"></div>
    </div>
  </section>

  <section id="tabA" class="panel">
    <div class="card">
      <h3>导入角色三视图并训练 SDXL LoRA</h3>
      <div class="grid">
        <div><label>角色 ID (英文)</label><input id="aCharId" value="char_custom" /></div>
        <div><label>角色中文名</label><input id="aName" value="林岚" /></div>
        <div><label>别名（逗号分隔）</label><input id="aAliases" value="岚岚" /></div>
        <div><label>固定音色 (Qwen3-TTS)</label>
          <select id="aSpeaker"><option>Vivian</option><option>Serena</option><option>Uncle_Fu</option><option>Dylan</option><option>Eric</option><option>Ryan</option></select>
        </div>
      </div>
      <label>角色外观与服装补充描述（可选）</label>
      <input id="aDesc" placeholder="如：25岁女性，齐肩黑发，米色风衣内搭白色针织衫" />
      <div class="grid">
        <div><label>方式 1：横排三视图单图</label><input type="file" id="aSheet" accept="image/*" /></div>
        <div><label>方式 2：正面 / 侧面 / 背面单图</label>
          <input type="file" id="aFront" accept="image/*" />
          <input type="file" id="aSide" accept="image/*" />
          <input type="file" id="aBack" accept="image/*" />
        </div>
      </div>
      <button class="btn" onclick="runWorkflowA()">启动工作流 A（建档 + 扩充 + 训练 + 导出）</button>
      <pre id="wfaOut">等待任务提交...</pre>
    </div>
    <div class="card">
      <h3>已发布角色资产库</h3>
      <button class="btn secondary" onclick="refreshChars()">刷新角色资产</button>
      <pre id="charList">加载中...</pre>
    </div>
  </section>

  <section id="tabS" class="panel">
    <div class="card">
      <h3>硬件、目录隔离与 ModelScope 审计</h3>
      <button class="btn secondary" onclick="refreshSystem()">刷新系统状态</button>
      <pre id="sysOut">加载中...</pre>
    </div>
  </section>
</main>
<script>
function showTab(id, btn){
  document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b=>b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}
function onProviderChange(){
  const p = document.getElementById('llmProvider').value;
  const map = {deepseek:'deepseek-chat', dashscope:'qwen-max', minimax:'MiniMax-M3', custom:''};
  document.getElementById('llmModel').value = map[p] || '';
}
async function refreshSystem(){
  const r = await fetch('/api/system/status'); const d = await r.json();
  document.getElementById('sysOut').textContent = JSON.stringify(d, null, 2);
  const h3Tag = d.minimax_h3_ready ? `MiniMax-H3 (${d.gpu_tier || 'auto'})` : (d.video_engine_default || 'wan22');
  document.getElementById('gpuBadge').textContent = `VRAM ${d.gpu.vram_used_mib}/${d.gpu.vram_total_mib} MiB | ${h3Tag}`;
  const llm = d.director_llm || {};
  document.getElementById('m3Badge').textContent = llm.configured ? `导演LLM就绪: ${llm.active_provider}/${llm.model}` : `导演LLM未配置 (${llm.api_key_env || 'DEEPSEEK_API_KEY'})`;
}
async function refreshChars(){
  const r = await fetch('/api/characters'); const d = await r.json();
  document.getElementById('charList').textContent = JSON.stringify(d, null, 2);
}
async function refreshProjects(){
  const r = await fetch('/api/projects'); const d = await r.json();
  document.getElementById('projList').textContent = JSON.stringify(d, null, 2);
  const box = document.getElementById('projVideos');
  if(!box) return;
  box.innerHTML = '';
  (d.projects || []).forEach(p => {
    if(p.has_delivery){
      const subUrl = `/api/files?relpath=projects/${encodeURIComponent(p.project_id)}/deliverables/final_1080p_subbed.mp4`;
      const clnUrl = `/api/files?relpath=projects/${encodeURIComponent(p.project_id)}/deliverables/final_1080p_clean.mp4`;
      const div = document.createElement('div');
      div.style.cssText = 'margin-bottom:14px;padding:12px;border:1px solid var(--border);border-radius:10px;background:#0e121a;';
      div.innerHTML = `<div style="margin-bottom:8px;font-weight:600;">${p.project_id} · 成片已交付 <a href="${subUrl}" target="_blank" style="color:#6ea8fe;margin-left:10px;">打开/下载带字幕版</a> <a href="${clnUrl}" target="_blank" style="color:#6ea8fe;margin-left:10px;">无字幕版</a></div><video controls style="width:100%;max-height:420px;border-radius:8px;background:#000;" src="${subUrl}"></video>`;
      box.appendChild(div);
    }
  });
}
async function refreshDirectH3(){
  const r = await fetch('/api/direct_h3/list'); const d = await r.json();
  const gal = document.getElementById('h3Gallery');
  if(!gal) return;
  gal.innerHTML = '';
  const clips = d.clips || [];
  if(!clips.length){ gal.innerHTML = '<div style="color:var(--muted);font-size:13px;">暂无直出视频，在上方输入提示词即可生成。</div>'; return; }
  clips.forEach(c => {
    const card = document.createElement('div');
    card.style.cssText = 'padding:12px;border:1px solid var(--border);border-radius:10px;background:#0e121a;';
    card.innerHTML = `<video controls style="width:100%;border-radius:8px;background:#000;" src="${c.video_url}"></video>` +
      `<div style="margin-top:8px;font-size:12px;color:var(--muted);">${c.clip_id} | ${c.mode} | ${c.resolution || ''} | ${c.duration_sec || '?'}s | ${c.size_mb}MB</div>` +
      `<div style="margin-top:4px;font-size:13px;white-space:pre-wrap;word-break:break-word;">${(c.prompt || '').replace(/</g,'&lt;')}</div>` +
      `<a href="${c.video_url}" download="${c.clip_id}.mp4" style="display:inline-block;margin-top:8px;color:#6ea8fe;font-size:13px;">下载 MP4</a>`;
    gal.appendChild(card);
  });
}
async function runDirectH3(){
  const fd = new FormData();
  fd.append('prompt', document.getElementById('h3Prompt').value.trim());
  fd.append('resolution', document.getElementById('h3Res').value);
  fd.append('length', document.getElementById('h3Len').value);
  fd.append('steps', document.getElementById('h3Steps').value);
  fd.append('seed', document.getElementById('h3Seed').value);
  if(document.getElementById('h3First').files[0]) fd.append('first_frame', document.getElementById('h3First').files[0]);
  if(document.getElementById('h3Last').files[0]) fd.append('last_frame', document.getElementById('h3Last').files[0]);
  document.getElementById('h3PlayerBox').innerHTML = '';
  const r = await fetch('/api/direct_h3/run', {method:'POST', body:fd});
  const d = await r.json();
  document.getElementById('h3Out').textContent = JSON.stringify(d, null, 2);
  if(d.job_id){
    const timer = setInterval(async ()=>{
      const jr = await fetch('/api/jobs/' + d.job_id); const jd = await jr.json();
      document.getElementById('h3Out').textContent = JSON.stringify(jd, null, 2);
      if(jd.status === 'completed'){
        clearInterval(timer);
        if(jd.result && jd.result.video_url){
          document.getElementById('h3PlayerBox').innerHTML = `<video controls autoplay style="width:100%;max-height:460px;border-radius:8px;background:#000;" src="${jd.result.video_url}"></video><div style="margin-top:6px;"><a href="${jd.result.video_url}" download="${jd.result.clip_id}.mp4" style="color:#6ea8fe;">下载本次生成的 MP4</a></div>`;
        }
        refreshDirectH3();
      } else if(jd.status === 'failed'){ clearInterval(timer); }
    }, 2500);
  }
}
async function pollJob(jobId, targetEl){
  const el = document.getElementById(targetEl);
  const timer = setInterval(async ()=>{
    const r = await fetch('/api/jobs/' + jobId); const d = await r.json();
    el.textContent = JSON.stringify(d, null, 2);
    if(d.status === 'completed' || d.status === 'failed'){ clearInterval(timer); refreshChars(); refreshProjects(); }
  }, 2500);
}
async function runWorkflowB(){
  const payload = {
    project_id: document.getElementById('projId').value.trim(),
    novel_text: document.getElementById('novelText').value.trim(),
    character_ids: document.getElementById('charIds').value.split(',').map(s=>s.trim()).filter(Boolean),
    llm_provider: document.getElementById('llmProvider').value,
    llm_model: document.getElementById('llmModel').value.trim(),
    video_engine: document.getElementById('videoEngine').value,
    enable_tts: document.getElementById('optTts').checked,
    enable_upscale_1080p: document.getElementById('optUpscale').checked,
    enable_subtitles: document.getElementById('optSub').checked,
    enable_lipsync: document.getElementById('optLip').checked,
  };
  const r = await fetch('/api/workflow_b/run', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const d = await r.json();
  document.getElementById('wfbOut').textContent = JSON.stringify(d, null, 2);
  if(d.job_id) pollJob(d.job_id, 'wfbOut');
}
async function redoShot(){
  const payload = {
    project_id: document.getElementById('redoProj').value.trim(),
    shot_id: document.getElementById('redoShot').value.trim(),
    novel_text: document.getElementById('novelText').value.trim(),
    character_ids: document.getElementById('charIds').value.split(',').map(s=>s.trim()).filter(Boolean),
    prompt_override: document.getElementById('redoPrompt').value.trim() || null,
  };
  const r = await fetch('/api/workflow_b/redo_shot', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const d = await r.json();
  document.getElementById('wfbOut').textContent = JSON.stringify(d, null, 2);
  if(d.job_id) pollJob(d.job_id, 'wfbOut');
}
async function runWorkflowA(){
  const fd = new FormData();
  fd.append('character_id', document.getElementById('aCharId').value.trim());
  fd.append('name', document.getElementById('aName').value.trim());
  fd.append('aliases', document.getElementById('aAliases').value.trim());
  fd.append('description', document.getElementById('aDesc').value.trim());
  fd.append('speaker', document.getElementById('aSpeaker').value);
  if(document.getElementById('aSheet').files[0]) fd.append('sheet_file', document.getElementById('aSheet').files[0]);
  if(document.getElementById('aFront').files[0]) fd.append('front_file', document.getElementById('aFront').files[0]);
  if(document.getElementById('aSide').files[0]) fd.append('side_file', document.getElementById('aSide').files[0]);
  if(document.getElementById('aBack').files[0]) fd.append('back_file', document.getElementById('aBack').files[0]);
  const r = await fetch('/api/workflow_a/run', {method:'POST', body:fd});
  const d = await r.json();
  document.getElementById('wfaOut').textContent = JSON.stringify(d, null, 2);
  if(d.job_id) pollJob(d.job_id, 'wfaOut');
}
refreshSystem(); refreshChars(); refreshProjects(); refreshDirectH3();
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="NovelToVideo Web UI (127.0.0.1 locally; 0.0.0.0 inside RunPod Docker)")
    parser.add_argument("--host", default=os.environ.get("NTV_WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("NTV_WEB_PORT", "17860")))
    args = parser.parse_args()
    allow_remote = os.environ.get("NTV_ALLOW_REMOTE_BIND", "0") == "1"
    if not allow_remote and args.host not in ("127.0.0.1", "localhost"):
        raise ValueError("Web UI must listen on 127.0.0.1 locally (set NTV_ALLOW_REMOTE_BIND=1 inside RunPod Docker).")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    main()
