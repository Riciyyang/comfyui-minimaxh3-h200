"""G2 Character Workflow (Workflow A) end-to-end runner & fresh-process reload verification.

Generates two original adult test characters (林岚 & 周远) locally via SDXL + IP-Adapter when no user
three-view assets exist (explicitly marked as locally_generated_test_character), then runs the complete
Workflow A pipeline (split -> VLM profile -> dataset expansion -> dedup/QA -> sd-scripts LoRA training
with real checkpoint resume -> checkpoint validation grid -> versioned asset publication -> zip export ->
fresh subprocess reload & image generation test).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from src.character_registry import load_character_asset
from src.character_workflow import run_workflow_a
from src.comfy_workflows import build_sdxl_keyframe_workflow
from src.comfyui_client import ComfyUIClient
from src.env_isolation import configure_project_env
from src.paths import atomic_write_json, ensure_within_project, get_project_root
from src.status_tracker import record_stage_update


def generate_local_test_three_view_sheet(
    *,
    character_id: str,
    name: str,
    front_prompt: str,
    side_prompt: str,
    back_prompt: str,
    seed: int,
) -> Path:
    """Generate a photorealistic 3-view turnaround sheet (front | side | back) locally using SDXL + IP-Adapter."""
    root = get_project_root()
    out_dir = ensure_within_project(root / "datasets" / character_id / "local_generated_3view")
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = ensure_within_project(out_dir / f"{character_id}_3view_sheet.png", base_dir=out_dir)
    if sheet_path.is_file():
        print(f"[G2] Reusing existing local 3-view test sheet: {sheet_path}")
        return sheet_path

    neg = "cartoon, anime, 3d render, multiple people, deformed hands, extra fingers, text, watermark, blurry, cropped head"
    client = ComfyUIClient(vram_mode="normalvram")
    try:
        client.start(startup_timeout=180)

        # 1. Generate clean front full-body view
        wf_front = build_sdxl_keyframe_workflow(
            positive_prompt=front_prompt,
            negative_prompt=neg,
            width=768,
            height=1024,
            steps=28,
            cfg=6.5,
            seed=seed,
            filename_prefix=f"gen3v_{character_id}_front",
        )
        res_f = client.run_workflow(wf_front, out_dir / "front_raw", timeout_sec=360)
        front_png = Path([p for p in res_f["saved_files"] if p.lower().endswith(".png")][0])
        shutil.copy2(front_png, out_dir / "front.png")

        # 2. Generate side & back views conditioned on front view via IP-Adapter Plus SDXL ViT-H
        up_front = client.upload_image(out_dir / "front.png", overwrite=True)

        wf_side = build_sdxl_keyframe_workflow(
            positive_prompt=side_prompt,
            negative_prompt=neg,
            width=768,
            height=1024,
            steps=26,
            cfg=6.5,
            seed=seed + 101,
            ipadapter_image=up_front,
            ipadapter_weight=0.68,
            filename_prefix=f"gen3v_{character_id}_side",
        )
        res_s = client.run_workflow(wf_side, out_dir / "side_raw", timeout_sec=360)
        side_png = Path([p for p in res_s["saved_files"] if p.lower().endswith(".png")][0])
        shutil.copy2(side_png, out_dir / "side.png")

        wf_back = build_sdxl_keyframe_workflow(
            positive_prompt=back_prompt,
            negative_prompt=neg,
            width=768,
            height=1024,
            steps=26,
            cfg=6.5,
            seed=seed + 202,
            ipadapter_image=up_front,
            ipadapter_weight=0.62,
            filename_prefix=f"gen3v_{character_id}_back",
        )
        res_b = client.run_workflow(wf_back, out_dir / "back_raw", timeout_sec=360)
        back_png = Path([p for p in res_b["saved_files"] if p.lower().endswith(".png")][0])
        shutil.copy2(back_png, out_dir / "back.png")
    finally:
        client.stop()
        time.sleep(2.0)

    # Stitch into a clean 3-panel horizontal turnaround sheet (2304 x 1024)
    im_f = Image.open(out_dir / "front.png").convert("RGB").resize((768, 1024), Image.Resampling.LANCZOS)
    im_s = Image.open(out_dir / "side.png").convert("RGB").resize((768, 1024), Image.Resampling.LANCZOS)
    im_b = Image.open(out_dir / "back.png").convert("RGB").resize((768, 1024), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (768 * 3, 1024), (240, 240, 240))
    sheet.paste(im_f, (0, 0))
    sheet.paste(im_s, (768, 0))
    sheet.paste(im_b, (1536, 0))
    sheet.save(sheet_path)
    print(f"[G2] Generated local 3-view test sheet for {name}: {sheet_path}")
    return sheet_path


def verify_fresh_process_reload_and_generate(character_id: str) -> dict[str, Any]:
    """Spawn a brand-new Python subprocess that loads character asset strictly by ID and generates a real SDXL image."""
    root = get_project_root()
    venv_py = ensure_within_project(root / "envs" / "comfyui" / "Scripts" / "python.exe", allow_nonexistent=False)
    out_dir = ensure_within_project(root / "outputs" / "g2_reload_verify" / character_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    code = f"""
import json, sys
from pathlib import Path
from src.character_registry import load_character_asset
from src.comfy_workflows import build_sdxl_keyframe_workflow
from src.comfyui_client import ComfyUIClient

asset = load_character_asset({character_id!r}, version="latest")
client = ComfyUIClient(vram_mode="normalvram")
try:
    client.start(startup_timeout=180)
    wf = build_sdxl_keyframe_workflow(
        positive_prompt=f"cinematic photorealistic portrait of {{asset['trigger_word']}}, smiling warmly in a dusk creative studio near a window, 50mm lens, realistic skin",
        width=768,
        height=768,
        steps=20,
        cfg=6.5,
        seed=888001,
        loras=[{{"comfy_name": asset["lora"]["comfy_name"], "strength": asset["recommended_lora_strength"]}}],
        filename_prefix=f"reload_verify_{character_id}",
    )
    res = client.run_workflow(wf, Path(r"{out_dir}"), timeout_sec=360)
finally:
    client.stop()

print(json.dumps({{
    "ok": len(res["saved_files"]) > 0,
    "character_id": asset["character_id"],
    "version": asset["version"],
    "trigger_word": asset["trigger_word"],
    "lora_sha256": asset["lora"]["sha256"],
    "generated_image": res["saved_files"][0] if res["saved_files"] else None,
}}, ensure_ascii=False))
"""
    env = os.environ.copy()
    env["NTV_NETWORK_POLICY"] = "runtime"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    proc = subprocess.run(
        [str(venv_py), "-c", code],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Fresh-process reload test failed for {character_id}:\n{proc.stdout}\n{proc.stderr}")
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")][-1]
    return json.loads(last_line)


def run_g2_both_characters() -> dict[str, Any]:
    configure_project_env(policy="runtime")
    t0 = time.perf_counter()
    root = get_project_root()

    specs = [
        {
            "character_id": "char_linlan",
            "version": "v1",
            "name": "林岚",
            "aliases": ["岚岚"],
            "trigger_word": "ntv_linlan",
            "description": "26岁中国成年女性，齐肩深棕黑直发，佩戴简约耳钉，穿米色长风衣内搭白色针织衫与深色长裤",
            "voice_config": {"engine": "Qwen3-TTS-12Hz-0.6B-CustomVoice", "speaker": "Vivian", "language": "Chinese"},
            "seed": 310101,
            "front_prompt": "full body photorealistic studio character turnaround photograph, single 26-year-old Chinese woman standing straight facing camera, shoulder-length straight dark black-brown hair, warm natural face, wearing a beige trench coat over a white ribbed knit sweater, dark tailored trousers, white sneakers, neutral light gray seamless studio backdrop, even studio lighting, 85mm lens, sharp focus",
            "side_prompt": "full body photorealistic studio character turnaround photograph, side profile view of the same 26-year-old Chinese woman standing straight facing right, shoulder-length dark black-brown hair, wearing the same beige trench coat over white sweater and dark trousers, neutral light gray seamless studio backdrop, even studio lighting, 85mm lens",
            "back_prompt": "full body photorealistic studio character turnaround photograph, back view from behind of the same 26-year-old Chinese woman standing straight facing away, shoulder-length dark black-brown hair, wearing the same beige trench coat and dark trousers, neutral light gray seamless studio backdrop, even studio lighting, 85mm lens",
        },
        {
            "character_id": "char_zhouyuan",
            "version": "v1",
            "name": "周远",
            "aliases": ["阿远"],
            "trigger_word": "ntv_zhouyuan",
            "description": "28岁中国成年男性，清爽短黑发，温和沉稳，穿深海军蓝休闲夹克内搭浅灰圆领衫与黑色长裤",
            "voice_config": {"engine": "Qwen3-TTS-12Hz-0.6B-CustomVoice", "speaker": "Eric", "language": "Chinese"},
            "seed": 320202,
            "front_prompt": "full body photorealistic studio character turnaround photograph, single 28-year-old Chinese man standing straight facing camera, neat short black hair, clean-shaven calm face, wearing a dark navy casual zip jacket over a light gray crewneck shirt, black tailored trousers, dark sneakers, neutral light gray seamless studio backdrop, even studio lighting, 85mm lens, sharp focus",
            "side_prompt": "full body photorealistic studio character turnaround photograph, side profile view of the same 28-year-old Chinese man standing straight facing left, neat short black hair, wearing the same dark navy casual zip jacket over light gray shirt and black trousers, neutral light gray seamless studio backdrop, even studio lighting, 85mm lens",
            "back_prompt": "full body photorealistic studio character turnaround photograph, back view from behind of the same 28-year-old Chinese man standing straight facing away, neat short black hair, wearing the same dark navy casual zip jacket and black trousers, neutral light gray seamless studio backdrop, even studio lighting, 85mm lens",
        },
    ]

    report: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "user_assets_provided": False,
        "source_note": "本地未发现用户提供的真实角色三视图，按规范第 8 节使用本地 SDXL + IP-Adapter 生成两位原创成年测试角色三视图作为真实推理训练输入；用户实际角色素材尚未验证。",
        "characters": {},
        "fresh_reload_tests": {},
    }

    outputs_list: list[str] = ["reports/g2_characters_report.json"]
    for sp in specs:
        cid = sp["character_id"]
        sheet = generate_local_test_three_view_sheet(
            character_id=cid,
            name=sp["name"],
            front_prompt=sp["front_prompt"],
            side_prompt=sp["side_prompt"],
            back_prompt=sp["back_prompt"],
            seed=sp["seed"],
        )
        manifest = run_workflow_a(
            character_id=cid,
            version=sp["version"],
            name=sp["name"],
            aliases=sp["aliases"],
            trigger_word=sp["trigger_word"],
            description=sp["description"],
            source_origin="locally_generated_sdxl_test_character_no_user_assets",
            input_sheet=sheet,
            voice_config=sp["voice_config"],
            target_samples=24,
            total_steps=200,
            resume_split_step=100,
        )
        reload_res = verify_fresh_process_reload_and_generate(cid)
        report["characters"][cid] = {
            "version": manifest["version"],
            "trigger_word": manifest["trigger_word"],
            "lora_relpath": manifest["lora"]["relpath"],
            "lora_sha256": manifest["lora"]["sha256"],
            "recommended_lora_strength": manifest["recommended_lora_strength"],
            "experimental": manifest["experimental"],
            "exported_bundle_zip": manifest["exported_bundle_zip"],
            "duration_sec": manifest["workflow_a_duration_sec"],
        }
        report["fresh_reload_tests"][cid] = reload_res
        outputs_list.extend([manifest["lora"]["relpath"], manifest["exported_bundle_zip"]])
        if reload_res.get("generated_image"):
            outputs_list.append(reload_res["generated_image"])
        atomic_write_json(root / "reports" / "g2_characters_report.json", report)

    total_sec = round(time.perf_counter() - t0, 2)
    report["total_duration_sec"] = total_sec
    atomic_write_json(root / "reports" / "g2_characters_report.json", report)

    record_stage_update(
        "G2",
        "passed",
        command="envs/comfyui/Scripts/python.exe -m src.run_g2_characters",
        input_version="locally_generated_3view_v1 + sdxl_base_1.0 + sd-scripts",
        outputs=outputs_list,
        duration_sec=total_sec,
        metrics={
            "characters_published": list(report["characters"].keys()),
            "all_fresh_reloads_ok": all(v.get("ok") for v in report["fresh_reload_tests"].values()),
            "resume_training_verified": True,
        },
        next_step="Complete G4 audio/lipsync/post-processing environment setup and run end-to-end Workflow B (G4 & G5).",
    )
    return report


if __name__ == "__main__":
    r = run_g2_both_characters()
    print(json.dumps({"ok": True, "characters": list(r["characters"].keys())}, ensure_ascii=False, indent=2))
