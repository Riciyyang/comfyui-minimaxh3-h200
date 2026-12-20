"""G1 Minimal Closed Loop runner & RTX 4060 8GB progressive benchmark (SDXL -> Wan2.2-TI2V-5B-GGUF)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from src.comfy_workflows import build_sdxl_keyframe_workflow, build_wan22_ti2v_5b_workflow
from src.comfyui_client import ComfyUIClient, ComfyUIError, ComfyUIOOMError
from src.env_isolation import configure_project_env
from src.ffmpeg_utils import images_to_mp4, probe_media, verify_video_integrity
from src.gpu_monitor import monitor_resources
from src.model_downloader import resolve_model_path
from src.paths import atomic_write_json, ensure_within_project, get_project_root
from src.status_tracker import record_stage_update

WAN22_NATIVE_FPS = 24.0


def run_g1_minimal_loop(
    presets: list[dict[str, Any]] | None = None,
    *,
    vram_mode: str = "normalvram",
) -> dict[str, Any]:
    configure_project_env(policy="runtime")
    root = get_project_root()

    # Verify all G1 P0 models exist locally (zero network fallback!)
    for mid in ("realvisxl_v5_fp16", "sdxl_vae_fp16_fix", "wan22_ti2v_5b_q5_k_m", "wan22_umt5_xxl_fp8", "wan22_5b_vae"):
        resolve_model_path(mid, require_exists=True)

    out_dir = ensure_within_project(root / "outputs" / "g1_minimal")
    out_dir.mkdir(parents=True, exist_ok=True)

    if presets is None:
        presets = [
            {"name": "p1_512x288_33f", "width": 512, "height": 288, "length": 33, "steps": 20},
            {"name": "p2_640x352_49f", "width": 640, "height": 352, "length": 49, "steps": 20},
            {"name": "p3_832x480_81f", "width": 832, "height": 480, "length": 81, "steps": 20},
        ]

    client = ComfyUIClient(vram_mode=vram_mode)
    t_all = time.perf_counter()
    results: dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vram_mode": vram_mode,
        "wan_native_fps": WAN22_NATIVE_FPS,
        "sdxl_stage": {},
        "wan_presets": [],
        "selected_default_preset": None,
    }

    try:
        print("[G1] Starting ComfyUI server (127.0.0.1:8188)...")
        stats = client.start(startup_timeout=180)
        results["comfy_system_stats"] = stats

        # Verify required ComfyUI nodes exist
        for node_name in ("CheckpointLoaderSimple", "UnetLoaderGGUF", "Wan22ImageToVideoLatent", "VAEDecodeTiled"):
            info = client.get_object_info(node_name)
            if node_name not in info:
                raise ComfyUIError(f"Required ComfyUI node '{node_name}' not available!")
        print("[G1] Verified ComfyUI nodes: CheckpointLoaderSimple, UnetLoaderGGUF, Wan22ImageToVideoLatent, VAEDecodeTiled")

        # 1. SDXL Keyframe Stage
        kf_prompt = (
            "cinematic photorealistic film still, young East Asian woman in beige trench coat standing beside a wooden desk "
            "in a cozy dusk creative studio, a solid blue ceramic cup resting on the wooden desk, rain-streaked window, "
            "warm desk lamp lighting, 50mm film lens, natural skin texture, shallow depth of field"
        )
        sdxl_wf = build_sdxl_keyframe_workflow(
            positive_prompt=kf_prompt,
            width=1024,
            height=576,
            steps=24,
            cfg=6.5,
            seed=202601,
            filename_prefix="g1_sdxl_keyframe",
        )
        atomic_write_json(root / "workflows" / "novel" / "sdxl_keyframe_api.json", sdxl_wf)

        kf_dir = ensure_within_project(out_dir / "keyframe")
        with monitor_resources("g1_sdxl_keyframe") as m_sdxl:
            sdxl_res = client.run_workflow(sdxl_wf, kf_dir, timeout_sec=600)

        kf_files = [Path(p) for p in sdxl_res["saved_files"] if p.lower().endswith(".png")]
        if not kf_files:
            raise ComfyUIError("SDXL workflow produced no PNG keyframe!")
        kf_path = kf_files[0]
        results["sdxl_stage"] = {
            "ok": True,
            "keyframe_path": str(kf_path),
            "metrics": m_sdxl.to_dict(),
        }
        print(f"[G1] SDXL keyframe ready: {kf_path} | metrics={m_sdxl.to_dict()}")

        # Free VRAM strictly before Wan2.2
        client.free_vram()
        time.sleep(2.0)

        # Upload keyframe to ComfyUI input once
        uploaded_name = client.upload_image(kf_path, overwrite=True)
        wan_prompt = (
            "cinematic photorealistic live-action video, the young woman gently reaches her right hand toward the blue ceramic cup "
            "on the wooden studio desk at dusk, subtle natural breathing and soft warm desk lamp lighting, steady 50mm camera"
        )

        # 2. Progressive Wan2.2-TI2V-5B-Q5_K_M presets
        for preset in presets:
            pname = preset["name"]
            w, h, length, steps = preset["width"], preset["height"], preset["length"], preset["steps"]
            print(f"[G1] Testing Wan2.2 preset {pname}: {w}x{h}, {length} frames, {steps} steps...")
            wan_wf = build_wan22_ti2v_5b_workflow(
                start_image_name=uploaded_name,
                positive_prompt=wan_prompt,
                width=w,
                height=h,
                length=length,
                steps=steps,
                cfg=5.0,
                shift=8.0,
                seed=202601,
                filename_prefix=f"g1_{pname}",
            )
            if pname == presets[0]["name"]:
                atomic_write_json(root / "workflows" / "novel" / "wan22_ti2v_5b_api.json", wan_wf)

            frames_dir = ensure_within_project(out_dir / pname / "frames")
            frames_dir.mkdir(parents=True, exist_ok=True)
            mp4_path = ensure_within_project(out_dir / pname / f"g1_{pname}.mp4")

            entry: dict[str, Any] = {"preset": preset, "ok": False}
            try:
                with monitor_resources(f"g1_wan_{pname}") as m_wan:
                    wan_res = client.run_workflow(wan_wf, frames_dir, timeout_sec=1800)

                pngs = sorted([Path(p) for p in wan_res["saved_files"] if p.lower().endswith(".png")])
                if len(pngs) < length:
                    raise ComfyUIError(f"Expected {length} frames, got {len(pngs)}")

                # Normalize sequential frame filenames for FFmpeg
                seq_dir = ensure_within_project(out_dir / pname / "seq")
                seq_dir.mkdir(parents=True, exist_ok=True)
                for idx, src_p in enumerate(pngs):
                    dst_p = seq_dir / f"frame_{idx:05d}.png"
                    dst_p.write_bytes(src_p.read_bytes())

                images_to_mp4(str(seq_dir / "frame_%05d.png"), mp4_path, fps=WAN22_NATIVE_FPS, crf=18)
                integrity = verify_video_integrity(mp4_path, min_duration_sec=1.0)
                meta = integrity["meta"]
                entry.update(
                    {
                        "ok": integrity["ok"],
                        "mp4_path": str(mp4_path),
                        "frame_count": len(pngs),
                        "native_fps": WAN22_NATIVE_FPS,
                        "playback_speed": 1.0,
                        "actual_duration_sec": meta["duration_sec"],
                        "video_meta": meta,
                        "integrity": integrity,
                        "metrics": m_wan.to_dict(),
                    }
                )
                print(f"[G1] Preset {pname} PASSED: {mp4_path} ({meta['duration_sec']}s) | {m_wan.to_dict()}")
            except ComfyUIOOMError as exc:
                entry["error"] = f"CUDA_OOM: {exc}"
                print(f"[G1] Preset {pname} OOM: {exc}")
                client.stop()
                time.sleep(3.0)
                client.start(startup_timeout=180)
            except Exception as exc:
                entry["error"] = str(exc)
                print(f"[G1] Preset {pname} FAILED: {exc}")
            finally:
                try:
                    if client.is_alive():
                        client.free_vram()
                        time.sleep(2.0)
                except Exception:
                    pass

            results["wan_presets"].append(entry)
            atomic_write_json(root / "reports" / "g1_benchmark.json", results)

            # Stop escalating if a preset OOMed or took > 12 minutes for a single clip
            if not entry["ok"]:
                break
            if entry.get("metrics", {}).get("duration_sec", 0) > 600:
                print(f"[G1] Preset {pname} exceeded 600s; stopping escalation to keep production practical.")
                break
    finally:
        client.stop()

    # Select best passing preset as default (balance quality and speed for 8GB laptop)
    passed = [p for p in results["wan_presets"] if p.get("ok")]
    if not passed:
        raise ComfyUIError("No Wan2.2 preset succeeded in G1!")

    # Prefer highest resolution passing preset with duration <= 300s, else best passing
    practical = [p for p in passed if p["metrics"]["duration_sec"] <= 300.0]
    chosen = practical[-1] if practical else passed[0]
    results["selected_default_preset"] = chosen["preset"]
    results["total_duration_sec"] = round(time.perf_counter() - t_all, 2)

    atomic_write_json(root / "reports" / "g1_benchmark.json", results)
    atomic_write_json(
        root / "configs" / "wan22_preset.json",
        {
            "schema_version": "1.0.0",
            "selected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_id": "wan22_ti2v_5b_q5_k_m",
            "native_fps": WAN22_NATIVE_FPS,
            "default_preset": chosen["preset"],
            "fallback_preset": passed[0]["preset"],
            "benchmark_metrics": chosen["metrics"],
        },
    )

    record_stage_update(
        "G1",
        "passed",
        command="envs/comfyui/Scripts/python.exe -m src.g1_benchmark",
        input_version="sdxl_base_1.0 + Wan2.2-TI2V-5B-Q5_K_M",
        outputs=[
            "reports/g1_benchmark.json",
            "configs/wan22_preset.json",
            "workflows/novel/sdxl_keyframe_api.json",
            "workflows/novel/wan22_ti2v_5b_api.json",
            results["sdxl_stage"]["keyframe_path"],
            *[p["mp4_path"] for p in passed],
        ],
        duration_sec=results["total_duration_sec"],
        metrics={
            "sdxl_sec": results["sdxl_stage"]["metrics"]["duration_sec"],
            "sdxl_peak_vram_mib": results["sdxl_stage"]["metrics"]["peak_vram_used_mib"],
            "wan_passed_presets": [p["preset"]["name"] for p in passed],
            "selected_preset": chosen["preset"]["name"],
            "selected_wan_sec": chosen["metrics"]["duration_sec"],
            "selected_wan_peak_vram_mib": chosen["metrics"]["peak_vram_used_mib"],
            "selected_wan_peak_ram_gib": chosen["metrics"]["peak_ram_used_gib"],
        },
        next_step="Proceed to G2: download G2 models (IP-Adapter, OpenCLIP ViT-H, Qwen2.5-VL, DWPose, ControlNet), setup sd-scripts training env, and run Workflow A end-to-end.",
    )
    return results


if __name__ == "__main__":
    res = run_g1_minimal_loop()
    print(json.dumps({"ok": True, "selected_default_preset": res["selected_default_preset"]}, ensure_ascii=False, indent=2))
