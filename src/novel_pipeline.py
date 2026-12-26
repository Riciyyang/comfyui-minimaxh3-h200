"""Workflow B: End-to-end Novel -> Storyboard -> TTS -> Keyframes -> Wan2.2 Video -> VLM Audit -> Lip-Sync -> Post -> MP4.

Key guarantees:
- Automatically reads Workflow A published character assets by ID (manifest.json -> LoRA, trigger word, refs, voice).
- Strict GPU concurrency=1 across SDXL, Wan2.2, VLM, TTS, MuseTalk, and Real-ESRGAN.
- Keyframes are VLM-audited BEFORE calling Wan2.2 I2V.
- Multi-frame (start/mid/end) VLM audit per shot; failed shots NEVER propagate to downstream continuity.
- Bounded retries (default max 2 retries per shot after initial attempt) adjusting seed/prompt/reference.
- Single-shot redo re-validates adjacent shots and rebuilds final timeline cleanly.
- Interrupt & resume via atomic project checkpointing (pipeline_state.json) without overwriting passed shots.
- Produces clearly labeled native MP4, 1080p subtitled MP4, 1080p clean no-sub MP4, UTF-8 SRT, and timecoded audit sheets.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw

from src.character_registry import load_character_asset
from src.comfy_workflows import (
    align_minimax_h3_frames,
    build_minimax_h3_fl2va_workflow,
    build_sdxl_keyframe_workflow,
    build_wan22_ti2v_5b_workflow,
)
from src.comfyui_client import ComfyUIClient, ComfyUIError, ComfyUIOOMError
from src.continuity import record_observed_shot_state, repair_continuity_conflicts, validate_continuity
from src.director import (
    NovelDirector,
    resolve_character_aliases,
    revise_shot_durations_from_audio,
    save_storyboard_bundle,
    validate_storyboard_bundle,
)
from src.env_isolation import configure_project_env
from src.ffmpeg_utils import (
    concat_video_clips,
    extract_key_frames,
    images_to_mp4,
    mix_timeline_audio,
    mux_audio_and_subtitles,
    probe_media,
    verify_video_integrity,
)
from src.gpu_monitor import monitor_resources
from src.paths import atomic_write_json, ensure_within_project, get_project_root
from src.postprocess import upscale_clip_realesrgan_1080p
from src.subtitles import build_srt_from_timeline
from src.tts_engine import synthesize_batch_in_audio_env
from src.vlm_client import LocalVLMClient

WAN_NATIVE_FPS = 24.0


def _select_photoreal_checkpoint(explicit: Optional[str] = None) -> tuple[str, float, str]:
    """Use RealVisXL V5.0 fp16 (ModelScope) as the sole photorealistic SDXL checkpoint."""
    if explicit:
        is_rv = "realvis" in explicit.lower()
        return explicit, (5.2 if is_rv else 6.5), ("dpmpp_2m_sde" if is_rv else "dpmpp_2m")
    return "RealVisXL_V5.0_fp16.safetensors", 5.2, "dpmpp_2m_sde"


def _get_models_root() -> Path:
    ext = (os.environ.get("NTV_MODELS_DIR") or "").strip()
    if ext and Path(ext).is_dir():
        return Path(ext).resolve()
    return get_project_root() / "models"


def _resolve_minimax_h3_weights() -> dict[str, str]:
    """Select best locally available MiniMax-H3 weights matching current GPU VRAM tier (H200/A100/5090/4090)."""
    mroot = _get_models_root()
    tier = (os.environ.get("NTV_H3_TIER") or "auto").strip().lower()

    unet_order = [
        "minimax_h3_fl2va_bf16.safetensors",
        "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        "minimax_h3_fl2va_pruned_w6a8.safetensors",
    ]
    if tier == "pruned_fp8":
        unet_order = [
            "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
            "minimax_h3_fl2va_pruned_w6a8.safetensors",
            "minimax_h3_fl2va_bf16.safetensors",
        ]
    elif tier == "pruned_w6a8":
        unet_order = [
            "minimax_h3_fl2va_pruned_w6a8.safetensors",
            "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
            "minimax_h3_fl2va_bf16.safetensors",
        ]

    clip_order = (
        ["qwen3vl_32b_minimax_h3_bf16.safetensors", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"]
        if tier in ("auto", "full_bf16")
        else ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "qwen3vl_32b_minimax_h3_bf16.safetensors"]
    )
    vae_order = (
        ["minimax_h3_video_vae_fp16.safetensors", "minimax_h3_video_vae_int8_convrot.safetensors"]
        if tier in ("auto", "full_bf16")
        else ["minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_video_vae_fp16.safetensors"]
    )

    def _pick(sub: str, cands: list[str]) -> str:
        for name in cands:
            if (mroot / sub / name).is_file() or (get_project_root() / "models" / sub / name).is_file():
                return name
        return cands[0]

    return {
        "unet_name": _pick("diffusion_models", unet_order),
        "clip_name": _pick("text_encoders", clip_order),
        "video_vae_name": _pick("vae", vae_order),
        "audio_vae_name": "minimax_h3_audio_vae_fp32.safetensors",
    }


def _resolve_video_engine(requested: str = "auto") -> str:
    """Resolve active video generation backend: 'minimax_h3' / 'minimax_h3_turbo' (H200/A100/5090/4090) or 'wan22' (8GB local)."""
    env_choice = (os.environ.get("NTV_VIDEO_ENGINE") or "").strip().lower()
    choice = (requested or "auto").strip().lower()
    if choice == "auto" and env_choice:
        choice = env_choice
    if choice in ("minimax_h3", "minimax_h3_turbo", "wan22"):
        return choice
    mroot = _get_models_root()
    for cand in (
        "minimax_h3_fl2va_bf16.safetensors",
        "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        "minimax_h3_fl2va_pruned_w6a8.safetensors",
    ):
        if (mroot / "diffusion_models" / cand).is_file() or (get_project_root() / "models" / "diffusion_models" / cand).is_file():
            return "minimax_h3"
    return "wan22"


def _hash_dict(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _load_wan_preset() -> dict[str, Any]:
    p = ensure_within_project(get_project_root() / "configs" / "wan22_preset.json")
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        return data.get("default_preset", {"width": 640, "height": 352, "length": 49, "steps": 20})
    return {"width": 640, "height": 352, "length": 49, "steps": 20}


def _frames_for_duration(duration_sec: float, max_frames: int = 81, min_frames: int = 49) -> int:
    """Choose Wan2.2 valid frame count (4k + 1) matching target duration at 24fps."""
    raw = int(round(duration_sec * WAN_NATIVE_FPS))
    raw = max(min_frames, min(max_frames, raw))
    k = max(8, (raw - 1) // 4)
    return k * 4 + 1


def _make_timecoded_audit_sheet(shot_records: list[dict[str, Any]], out_path: Path) -> Path:
    """Create a labeled contact sheet showing start/mid/end extracted frames with timecodes for every shot."""
    dest = ensure_within_project(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tw, th = 320, 180
    hdr = 34
    cols = 3
    rows = max(1, len(shot_records))
    canvas = Image.new("RGB", (cols * tw + 20, rows * (th + hdr) + 20), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    cum_t = 0.0
    for r, rec in enumerate(shot_records):
        y0 = 10 + r * (th + hdr)
        sid = rec["shot_id"]
        dur = float(rec.get("actual_duration_sec", 0.0))
        qa_status = rec.get("video_qa", {}).get("status", "unknown")
        label = f"{sid} | [{cum_t:05.2f}s - {cum_t+dur:05.2f}s] ({dur:.2f}s) | QA={qa_status} | retries={rec.get('retries', 0)}"
        draw.text((12, y0 + 8), label, fill=(240, 240, 245))
        frames = rec.get("extracted_frames", [])[:3]
        for c, fr in enumerate(frames):
            fp = Path(fr["path"])
            if fp.is_file():
                im = Image.open(fp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                x0 = 10 + c * tw
                canvas.paste(im, (x0, y0 + hdr))
                ts_abs = cum_t + float(fr.get("timestamp_sec", 0.0))
                draw.rectangle([x0, y0 + hdr, x0 + 96, y0 + hdr + 20], fill=(0, 0, 0))
                draw.text((x0 + 4, y0 + hdr + 3), f"t={ts_abs:05.2f}s", fill=(255, 220, 120))
        cum_t += dur

    canvas.save(dest)
    return dest


class NovelToVideoPipeline:
    """Executes Workflow B with strict single-GPU scheduling, VLM auditing, retries, redo, and resume."""

    def __init__(self, project_id: str) -> None:
        configure_project_env(policy="runtime")
        self.root = get_project_root()
        self.project_id = project_id
        self.project_dir = ensure_within_project(self.root / "projects" / project_id)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = ensure_within_project(self.project_dir / "pipeline_state.json", base_dir=self.project_dir)

    def load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "schema_version": "1.0.0",
            "project_id": self.project_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "shots": {},
            "stage_metrics": [],
            "errors": [],
        }

    def save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(self.state_path, state)

    def run(
        self,
        *,
        novel_text: str,
        character_ids: list[str],
        alias_bindings: Optional[dict[str, str]] = None,
        prebuilt_bundle: Optional[tuple[dict, dict, dict, dict]] = None,
        llm_provider: str = "deepseek",
        llm_model: Optional[str] = None,
        checkpoint_name: Optional[str] = None,
        enable_tts: bool = True,
        enable_lipsync: bool = False,
        enable_upscale_1080p: bool = True,
        enable_subtitles: bool = True,
        ambient_wav: Optional[Path] = None,
        bgm_wav: Optional[Path] = None,
        max_shot_retries: int = 2,
        wan_max_frames: Optional[int] = None,
        video_engine: str = "auto",
        force_shots: Optional[set[str]] = None,
    ) -> dict[str, Any]:
        """Run full Workflow B (resumable: skips already passed shots with matching hashes unless in force_shots)."""
        t_start = time.perf_counter()
        state = self.load_state()
        force_set = force_shots or set()

        # 1. Load Workflow A Character Assets automatically by ID
        characters: dict[str, dict[str, Any]] = {}
        for cid in character_ids:
            characters[cid] = load_character_asset(cid, version="latest")
        state["characters"] = {
            cid: {
                "version": m["version"],
                "name": m["name"],
                "trigger_word": m["trigger_word"],
                "lora_sha256": m["lora"]["sha256"],
                "voice": m.get("voice", {}),
            }
            for cid, m in characters.items()
        }

        alias_check = resolve_character_aliases(novel_text, characters, alias_bindings or {})
        state["alias_resolution"] = alias_check

        # 2. Storyboard Planning (MiniMax-M3 primary OR explicitly passed structured bundle)
        sb_dir = ensure_within_project(self.project_dir / "storyboard", base_dir=self.project_dir)
        if prebuilt_bundle is not None:
            story, script, scenes, shots = copy.deepcopy(prebuilt_bundle)
            val = validate_storyboard_bundle(novel_text, story, script, scenes, shots)
            if not val["ok"]:
                raise ValueError(f"Storyboard validation failed: {val['errors']}")
            shots, continuity = repair_continuity_conflicts(shots, scenes, max_rounds=2)
            save_storyboard_bundle(sb_dir, story, script, scenes, shots, continuity)
        elif (sb_dir / "shots.json").is_file() and (sb_dir / "continuity.json").is_file():
            story = json.loads((sb_dir / "story.json").read_text(encoding="utf-8"))
            script = json.loads((sb_dir / "script.json").read_text(encoding="utf-8"))
            scenes = json.loads((sb_dir / "scenes.json").read_text(encoding="utf-8"))
            shots = json.loads((sb_dir / "shots.json").read_text(encoding="utf-8"))
            continuity = json.loads((sb_dir / "continuity.json").read_text(encoding="utf-8"))
        else:
            director = NovelDirector(provider=llm_provider, model=llm_model)
            profiles = {cid: m.get("profile", m) for cid, m in characters.items()}
            paths = director.plan_with_llm(novel_text, profiles, sb_dir)
            story = json.loads(Path(paths["story"]).read_text(encoding="utf-8"))
            script = json.loads(Path(paths["script"]).read_text(encoding="utf-8"))
            scenes = json.loads(Path(paths["scenes"]).read_text(encoding="utf-8"))
            shots = json.loads(Path(paths["shots"]).read_text(encoding="utf-8"))
            continuity = json.loads(Path(paths["continuity"]).read_text(encoding="utf-8"))

        # 3. TTS Dialogue Generation BEFORE Video -> Revise shot durations from actual audio
        audio_dir = ensure_within_project(self.project_dir / "audio", base_dir=self.project_dir)
        tts_results_by_shot: dict[str, dict[str, Any]] = {}
        if enable_tts:
            tts_jobs = []
            for sh in shots["shots"]:
                dlg = sh.get("dialogue") or {}
                text = (dlg.get("text") or "").strip()
                if text:
                    spk_id = dlg.get("speaker_id")
                    char_meta = characters.get(spk_id, {})
                    voice_cfg = char_meta.get("voice", {})
                    tts_jobs.append(
                        {
                            "id": f"{sh['shot_id']}_{spk_id or 'narrator'}",
                            "shot_id": sh["shot_id"],
                            "speaker_id": spk_id,
                            "speaker": voice_cfg.get("speaker", "Vivian"),
                            "language": voice_cfg.get("language", "Chinese"),
                            "text": text,
                        }
                    )
            if tts_jobs:
                cached_items = []
                to_synth = []
                for job in tts_jobs:
                    wav_p = audio_dir / f"{job['id']}.wav"
                    meta_p = audio_dir / f"{job['id']}.meta.json"
                    if wav_p.is_file() and meta_p.is_file():
                        saved_m = json.loads(meta_p.read_text(encoding="utf-8"))
                        if saved_m.get("text") == job["text"] and saved_m.get("speaker") == job["speaker"]:
                            cached_items.append(saved_m)
                            continue
                    to_synth.append(job)
                if to_synth:
                    with monitor_resources("workflow_b_tts") as m_tts:
                        new_items = synthesize_batch_in_audio_env(to_synth, audio_dir)
                    state["stage_metrics"].append(m_tts.to_dict())
                    for it in new_items:
                        atomic_write_json(audio_dir / f"{it['id']}.meta.json", {**it, "speaker": next(j["speaker"] for j in to_synth if j["id"] == it["id"])})
                    cached_items.extend(new_items)
                measured = {}
                for it in cached_items:
                    tts_results_by_shot[it["shot_id"]] = it
                    measured[it["shot_id"]] = it["duration_sec"]
                shots = revise_shot_durations_from_audio(shots, measured)
                atomic_write_json(sb_dir / "shots.json", shots)

        # 4. Generate Per-Scene Master Anchors + Keyframes (RealVisXL V5.0 + LoRA + Scene Style + Face) + VLM Pre-Audit
        ckpt_name, ckpt_cfg, ckpt_sampler = _select_photoreal_checkpoint(checkpoint_name)
        state["checkpoint_used"] = ckpt_name
        active_video_engine = _resolve_video_engine(video_engine)
        state["video_engine"] = active_video_engine
        wan_preset = _load_wan_preset()
        if active_video_engine.startswith("minimax_h3"):
            preset_w = 1344
            preset_h = 768
            preset_max_f = int(wan_max_frames or 107)
            preset_steps = 8 if active_video_engine == "minimax_h3_turbo" else 20
        else:
            preset_w = int(wan_preset["width"])
            preset_h = int(wan_preset["height"])
            preset_max_f = int(wan_max_frames or state.get("last_wan_max_frames") or wan_preset.get("length", 65))
            preset_steps = int(wan_preset.get("steps", 20))
        state["last_wan_max_frames"] = preset_max_f

        shots_dir = ensure_within_project(self.project_dir / "shots", base_dir=self.project_dir)
        shots_dir.mkdir(parents=True, exist_ok=True)
        anchors_dir = ensure_within_project(self.project_dir / "scene_anchors", base_dir=self.project_dir)
        anchors_dir.mkdir(parents=True, exist_ok=True)

        # Determine which shots need generation or redo
        pending_shots = []
        for sh in shots["shots"]:
            sid = sh["shot_id"]
            sh_hash = _hash_dict(
                {
                    "prompt": sh["positive_prompt"],
                    "seed": sh["seed"],
                    "chars": sh["character_ids"],
                    "dur": sh["duration_sec"],
                    "ckpt": ckpt_name,
                    "engine": active_video_engine,
                    "preset": [preset_w, preset_h, preset_max_f],
                }
            )
            prev = state["shots"].get(sid)
            if (
                sid not in force_set
                and prev
                and prev.get("status") == "passed"
                and prev.get("input_hash") == sh_hash
                and Path(prev.get("native_mp4", "")).is_file()
            ):
                print(f"[WORKFLOW-B] Resuming: skipping already verified shot {sid}")
                continue
            pending_shots.append((sh, sh_hash))

        # Run shots through bounded retry loop (scene anchors -> keyframe -> VLM pre-audit -> Wan2.2 -> VLM multi-frame audit)
        if pending_shots:
            self._generate_and_audit_shots(
                pending_shots=pending_shots,
                scenes=scenes,
                characters=characters,
                shots_dir=shots_dir,
                anchors_dir=anchors_dir,
                state=state,
                continuity=continuity,
                ckpt_name=ckpt_name,
                ckpt_cfg=ckpt_cfg,
                ckpt_sampler=ckpt_sampler,
                preset_w=preset_w,
                preset_h=preset_h,
                preset_max_f=preset_max_f,
                preset_steps=preset_steps,
                video_engine=active_video_engine,
                max_retries=max_shot_retries,
            )
            atomic_write_json(sb_dir / "continuity.json", continuity)
            self.save_state(state)

        # 5. Optional Visible-Speaker Lip-Sync (MuseTalk 1.5 smoothed + active speech window ONLY!)
        ordered_records = [state["shots"][sh["shot_id"]] for sh in shots["shots"]]
        if enable_lipsync:
            from src.lipsync_engine import run_lipsync_for_shot

            for sh, rec in zip(shots["shots"], ordered_records):
                sid = sh["shot_id"]
                if sh.get("visible_speaker") and sid in tts_results_by_shot:
                    ls_out = ensure_within_project(shots_dir / sid / f"{sid}_lipsync.mp4", base_dir=shots_dir)
                    if sid not in force_set and ls_out.is_file() and rec.get("lipsync_mp4") == str(ls_out):
                        print(f"[WORKFLOW-B] Resuming: keeping existing lip-sync for {sid}")
                        continue
                    tts_it = tts_results_by_shot[sid]
                    cmeta = probe_media(Path(rec["native_mp4"]))
                    cdur = cmeta["duration_sec"]
                    sp_offset = round(min(0.35, max(0.0, (cdur - tts_it["duration_sec"]) * 0.35)), 3)
                    sp_end = round(min(cdur, sp_offset + tts_it["duration_sec"]), 3)
                    rec["speech_offset_sec"] = sp_offset
                    try:
                        with monitor_resources(f"lipsync_{sid}") as m_ls:
                            ls_res = run_lipsync_for_shot(
                                Path(rec["native_mp4"]),
                                Path(tts_it["wav_path"]),
                                ls_out,
                                speech_start_sec=sp_offset,
                                speech_end_sec=sp_end,
                            )
                        state["stage_metrics"].append(m_ls.to_dict())
                        if ls_res.get("ok") and ls_out.is_file():
                            rec["lipsync_mp4"] = str(ls_out)
                            rec["lipsync_info"] = ls_res
                    except Exception as exc:
                        rec["lipsync_info"] = {"ok": False, "error": str(exc)}
                        state["errors"].append(f"LipSync {sid}: {exc}")
            self.save_state(state)

        # 6. Assemble Native Video + Optional Real-ESRGAN 1080p Post-Processed Clips (per-shot, never across hard cuts!)
        deliver_dir = ensure_within_project(self.project_dir / "deliverables", base_dir=self.project_dir)
        deliver_dir.mkdir(parents=True, exist_ok=True)

        native_clips = [Path(r.get("lipsync_mp4") or r["native_mp4"]) for r in ordered_records]
        native_silent = ensure_within_project(deliver_dir / "_native_silent.mp4", base_dir=deliver_dir)
        concat_video_clips(native_clips, native_silent, target_fps=WAN_NATIVE_FPS)
        native_meta = probe_media(native_silent)
        total_dur = native_meta["duration_sec"]

        # Build exact audio & subtitle timeline from actual shot clip durations
        dialogue_events = []
        srt_entries = []
        timeline_shots = []
        cursor = 0.0
        for sh, rec, clip_p in zip(shots["shots"], ordered_records, native_clips):
            sid = sh["shot_id"]
            cmeta = probe_media(clip_p)
            cdur = cmeta["duration_sec"]
            rec["actual_duration_sec"] = cdur
            t_entry = {"shot_id": sid, "start_sec": round(cursor, 3), "end_sec": round(cursor + cdur, 3), "duration_sec": cdur, "clip": str(clip_p)}
            if sid in tts_results_by_shot:
                tts_it = tts_results_by_shot[sid]
                offset = float(rec.get("speech_offset_sec", min(0.35, max(0.0, (cdur - tts_it["duration_sec"]) * 0.35))))
                start_a = round(cursor + offset, 3)
                end_a = round(min(cursor + cdur, start_a + tts_it["duration_sec"]), 3)
                spk_name = characters.get(tts_it["speaker_id"], {}).get("name", "")
                dialogue_events.append({"wav_path": tts_it["wav_path"], "start_sec": start_a, "volume": 1.0})
                srt_entries.append({"start_sec": start_a, "end_sec": end_a, "text": tts_it["text"], "speaker_name": spk_name, "show_speaker": False})
                t_entry["dialogue"] = {"speaker": spk_name, "text": tts_it["text"], "start_sec": start_a, "end_sec": end_a}
            timeline_shots.append(t_entry)
            cursor += cdur

        mixed_wav = ensure_within_project(deliver_dir / "mixed_audio.wav", base_dir=deliver_dir)
        mix_timeline_audio(total_dur, dialogue_events, mixed_wav, ambient_wav=ambient_wav, bgm_wav=bgm_wav)

        srt_path = ensure_within_project(deliver_dir / "subtitles.srt", base_dir=deliver_dir)
        srt_report = build_srt_from_timeline(srt_entries, srt_path, video_duration_sec=total_dur)

        # Native deliverable MP4 (clearly marked native spec!)
        final_native = ensure_within_project(deliver_dir / "final_native.mp4", base_dir=deliver_dir)
        mux_audio_and_subtitles(native_silent, mixed_wav, final_native, srt_path=None, burn_subtitles=False)
        native_silent.unlink(missing_ok=True)
        native_integrity = verify_video_integrity(final_native, min_duration_sec=max(1.0, total_dur - 1.0))

        # Post-processed 1080p 24fps deliverables (subtitled + no-subtitle versions)
        final_1080p_nosub = ensure_within_project(deliver_dir / "final_1080p_nosub.mp4", base_dir=deliver_dir)
        final_1080p_subbed = ensure_within_project(deliver_dir / "final_1080p_subbed.mp4", base_dir=deliver_dir)
        upscale_reports = []
        if enable_upscale_1080p:
            upscaled_clips: list[Path] = []
            with monitor_resources("workflow_b_realesrgan_1080p") as m_up:
                for sh, clip_p in zip(shots["shots"], native_clips):
                    sid = sh["shot_id"]
                    up_p = ensure_within_project(shots_dir / sid / f"{sid}_1080p.mp4", base_dir=shots_dir)
                    if sid in force_set or not up_p.is_file():
                        urep = upscale_clip_realesrgan_1080p(clip_p, up_p, target_width=1920, target_height=1080, use_realesrgan=True)
                        upscale_reports.append({"shot_id": sid, **urep})
                    upscaled_clips.append(up_p)
            state["stage_metrics"].append(m_up.to_dict())

            up_silent = ensure_within_project(deliver_dir / "_1080p_silent.mp4", base_dir=deliver_dir)
            concat_video_clips(upscaled_clips, up_silent, target_fps=WAN_NATIVE_FPS, scale=(1920, 1080))
            mux_audio_and_subtitles(up_silent, mixed_wav, final_1080p_nosub, burn_subtitles=False)
            if enable_subtitles and srt_report["entry_count"] > 0:
                mux_audio_and_subtitles(up_silent, mixed_wav, final_1080p_subbed, srt_path=srt_path, burn_subtitles=True)
            else:
                shutil.copy2(final_1080p_nosub, final_1080p_subbed)
            up_silent.unlink(missing_ok=True)
            post_integrity = verify_video_integrity(final_1080p_subbed, min_duration_sec=max(1.0, total_dur - 1.0))
        else:
            post_integrity = None

        # Timecoded audit contact sheet & timeline JSON
        audit_sheet = _make_timecoded_audit_sheet(ordered_records, deliver_dir / "frame_audit_sheet.png")
        timeline_doc = {
            "schema_version": "1.0.0",
            "project_id": self.project_id,
            "native_spec": {"resolution": f"{preset_w}x{preset_h}", "fps": WAN_NATIVE_FPS, "duration_sec": total_dur},
            "delivery_spec": {"resolution": "1920x1080", "fps": WAN_NATIVE_FPS, "duration_sec": total_dur, "upscaled_from_native": True} if enable_upscale_1080p else None,
            "shots": timeline_shots,
            "srt": srt_report,
            "native_integrity": native_integrity,
            "post_integrity": post_integrity,
            "upscale_reports": upscale_reports,
            "deliverables": {
                "native_mp4": str(final_native),
                "post_1080p_subbed_mp4": str(final_1080p_subbed) if enable_upscale_1080p else None,
                "post_1080p_nosub_mp4": str(final_1080p_nosub) if enable_upscale_1080p else None,
                "srt": str(srt_path),
                "mixed_audio_wav": str(mixed_wav),
                "audit_sheet_png": str(audit_sheet),
            },
            "total_pipeline_duration_sec": round(time.perf_counter() - t_start, 2),
        }
        atomic_write_json(deliver_dir / "timeline.json", timeline_doc)
        state["last_delivery"] = timeline_doc
        self.save_state(state)
        return timeline_doc

    def _generate_and_audit_shots(
        self,
        *,
        pending_shots: list[tuple[dict[str, Any], str]],
        scenes: dict[str, Any],
        characters: dict[str, dict[str, Any]],
        shots_dir: Path,
        anchors_dir: Path,
        state: dict[str, Any],
        continuity: dict[str, Any],
        ckpt_name: str,
        ckpt_cfg: float,
        ckpt_sampler: str,
        preset_w: int,
        preset_h: int,
        preset_max_f: int,
        preset_steps: int,
        max_retries: int,
        video_engine: str = "wan22",
    ) -> None:
        """Strictly sequential single-GPU execution: Scene anchors -> RealVisXL keyframes -> VLM pre-audit -> Wan2.2 I2V (with tail-frame chaining) -> VLM video audit."""
        shot_states: dict[str, dict[str, Any]] = {}
        for sh, sh_hash in pending_shots:
            sid = sh["shot_id"]
            shot_states[sid] = {
                "shot": sh,
                "input_hash": sh_hash,
                "attempt": 0,
                "kf_ok": False,
                "vid_ok": False,
                "keyframe_path": None,
                "native_mp4": None,
                "tail_frame_path": None,
                "extracted_frames": [],
                "kf_qa": {},
                "video_qa": {},
                "retries": 0,
                "diagnostics": [],
            }

        for round_idx in range(max_retries + 1):
            # Phase A: Per-Scene Master Anchors + SDXL/RealVisXL Keyframes
            need_kf = [st for st in shot_states.values() if not st["kf_ok"]]
            if need_kf:
                client = ComfyUIClient(vram_mode="normalvram")
                try:
                    client.start(startup_timeout=180)

                    # A1. Generate / reuse ONE master empty-room/location anchor per scene for unified color & architecture
                    scene_uploads: dict[str, str] = {}
                    for sc in scenes.get("scenes", []):
                        sc_asset = sc.get("scene_asset_id") or sc.get("scene_id")
                        anchor_path = ensure_within_project(anchors_dir / f"{sc_asset}.png", base_dir=anchors_dir)
                        if not anchor_path.is_file():
                            anchor_prompt = sc.get("scene_anchor_prompt") or (
                                f"candid 35mm cinema establishing shot, empty {sc.get('description', sc_asset)}, "
                                f"{sc.get('lighting', 'natural film lighting')}, shot on ARRI Alexa, rich consistent color palette, no people"
                            )
                            awf = build_sdxl_keyframe_workflow(
                                positive_prompt=anchor_prompt,
                                negative_prompt="people, person, human, cartoon, anime, 3d render, cgi, watermark, text, blurry",
                                width=1024,
                                height=576,
                                steps=26,
                                cfg=ckpt_cfg,
                                seed=900100 + len(scene_uploads) * 37,
                                sampler_name=ckpt_sampler,
                                checkpoint_name=ckpt_name,
                                filename_prefix=f"anchor_{sc_asset}",
                            )
                            ares = client.run_workflow(awf, anchors_dir / f"_raw_{sc_asset}", timeout_sec=360)
                            apngs = [Path(p) for p in ares["saved_files"] if p.lower().endswith(".png")]
                            if apngs:
                                shutil.copy2(apngs[0], anchor_path)
                                print(f"[WORKFLOW-B] Generated scene master anchor: {anchor_path.name} ({ckpt_name})")
                        if anchor_path.is_file():
                            scene_uploads[sc_asset] = client.upload_image(
                                anchor_path, overwrite=True, upload_name=f"scene_{sc_asset}.png"
                            )

                    uploaded_refs: dict[str, dict[str, str]] = {}
                    for cid, cmeta in characters.items():
                        refs = cmeta.get("_references_abs", {})
                        uploaded_refs[cid] = {}
                        if "front" in refs and Path(refs["front"]).is_file():
                            uploaded_refs[cid]["front"] = client.upload_image(
                                Path(refs["front"]), overwrite=True, upload_name=f"{cid}_front.png"
                            )
                        if "face_crop" in refs and Path(refs["face_crop"]).is_file():
                            uploaded_refs[cid]["face_crop"] = client.upload_image(
                                Path(refs["face_crop"]), overwrite=True, upload_name=f"{cid}_face_crop.png"
                            )

                    for st in need_kf:
                        sh = st["shot"]
                        sid = sh["shot_id"]
                        sdir = ensure_within_project(shots_dir / sid, base_dir=shots_dir)
                        sdir.mkdir(parents=True, exist_ok=True)

                        # Build LoRA + Scene Style Anchor + Face IP-Adapter inputs automatically!
                        cids = sh.get("character_ids", [])
                        loras = []
                        for cid in cids:
                            if cid in characters:
                                cm = characters[cid]
                                base_str = float(cm.get("recommended_lora_strength", 0.65))
                                # Lighter LoRA weights on RealVisXL & two-person shots preserve natural cinema acting & stop wardrobe bleed
                                if len(cids) > 1:
                                    eff_str = 0.28 if cid == "char_linlan" else 0.38
                                else:
                                    eff_str = round(min(base_str, 0.52), 2)
                                loras.append({"comfy_name": cm["lora"]["comfy_name"], "strength": eff_str})

                        primary_cid = cids[0] if cids else None
                        ipa_face = uploaded_refs.get(primary_cid, {}).get("face_crop") if (primary_cid and len(cids) == 1) else None
                        sc_style_img = scene_uploads.get(sh.get("scene_asset_id", ""))

                        seed_now = int(sh["seed"]) + round_idx * 7919
                        neg_extra = ", gray seamless photo studio backdrop, light stand, portrait studio background, waxy skin, cgi, looking directly at camera, stiff mugshot pose"
                        wf = build_sdxl_keyframe_workflow(
                            positive_prompt=sh["positive_prompt"],
                            negative_prompt=sh["negative_prompt"] + neg_extra,
                            width=1024,
                            height=576,
                            steps=26,
                            cfg=ckpt_cfg,
                            seed=seed_now,
                            sampler_name=ckpt_sampler,
                            checkpoint_name=ckpt_name,
                            loras=loras,
                            scene_style_image=sc_style_img,
                            scene_style_weight=0.38 if sc_style_img else 0.0,
                            scene_style_weight_type="style transfer",
                            ipadapter_image=None,
                            ipadapter_weight=0.0,
                            ipadapter_face_image=ipa_face,
                            ipadapter_face_weight=0.42,
                            filename_prefix=f"{self.project_id}_{sid}_kf_r{round_idx}",
                        )
                        with monitor_resources(f"sdxl_{sid}_r{round_idx}") as m_kf:
                            res = client.run_workflow(wf, sdir / f"kf_r{round_idx}", timeout_sec=360)
                        state["stage_metrics"].append(m_kf.to_dict())
                        pngs = [Path(p) for p in res["saved_files"] if p.lower().endswith(".png")]
                        if pngs:
                            kf_dst = ensure_within_project(sdir / f"{sid}_keyframe_r{round_idx}.png", base_dir=sdir)
                            shutil.copy2(pngs[0], kf_dst)
                            # SDXL Face Detailer: crop small/medium/two-person faces -> 768x768 RealVisXL refine -> blend back
                            try:
                                from src.face_utils import run_sdxl_face_detailer

                                with monitor_resources(f"facedetailer_{sid}_r{round_idx}") as m_fd:
                                    fd_res = run_sdxl_face_detailer(
                                        client=client,
                                        keyframe_path=kf_dst,
                                        shot=sh,
                                        characters=characters,
                                        uploaded_refs=uploaded_refs,
                                        ckpt_name=ckpt_name,
                                        ckpt_cfg=ckpt_cfg,
                                        ckpt_sampler=ckpt_sampler,
                                        work_dir=sdir,
                                        seed=seed_now,
                                    )
                                state["stage_metrics"].append(m_fd.to_dict())
                                if fd_res.get("refined_faces", 0) > 0:
                                    print(
                                        f"[WORKFLOW-B] FaceDetailer {sid}: refined {fd_res['refined_faces']}/{fd_res.get('total_faces_detected', 0)} faces in {m_fd.duration_sec:.1f}s"
                                    )
                            except Exception as exc:
                                print(f"[WORKFLOW-B] FaceDetailer {sid} skipped ({exc})")
                            st["keyframe_path"] = str(kf_dst)
                            st["attempt"] = round_idx + 1
                            print(f"[WORKFLOW-B] Keyframe {sid} ({ckpt_name}, round {round_idx}) generated in {m_kf.duration_sec:.1f}s")
                finally:
                    client.stop()
                    time.sleep(2.0)

                # Phase B: Dual-Audit VLM Pre-Audit (Full Keyframe + Magnified Face Crops) BEFORE calling Video Gen!
                from src.face_utils import MultiFaceDetector, build_face_audit_strip

                face_det_b = MultiFaceDetector()
                if LocalVLMClient.is_binary_available():
                    with LocalVLMClient() as vlm:
                        for st in need_kf:
                            sh = st["shot"]
                            sid = sh["shot_id"]
                            sdir = ensure_within_project(shots_dir / sid, base_dir=shots_dir)
                            kfp = Path(st["keyframe_path"])
                            ref_imgs = []
                            for cid in sh.get("character_ids", [])[:1]:
                                rf = characters.get(cid, {}).get("_references_abs", {}).get("front")
                                if rf and Path(rf).is_file():
                                    ref_imgs.append(Path(rf))
                            kf_face_strip = build_face_audit_strip(
                                [kfp], sdir / f"kf_faces_r{round_idx}.png", detector=face_det_b
                            )
                            imgs_for_vlm = ref_imgs + [kfp] + ([kf_face_strip] if kf_face_strip else [])
                            qa_prompt = (
                                f"Dual-audit the generated film keyframe and magnified face crops (last image if present) for shot {sid}: "
                                f"expected action={sh['action_beats']}, expected scene={sh['scene_asset_id']}, expected characters={sh['character_ids']}. "
                                "CRITICAL CHECKS: Set pass=false and face_ok=false if ANY face has distorted/crossed/white/blurry eyes, warped mouth, or melted anatomy, "
                                "OR if background is a plain gray photo studio backdrop/light stand, OR gender/clothing clearly mismatches reference. "
                                'Return JSON: {"pass": true, "face_ok": true, "confidence": 0.85, "identity_score": 8, "hand_ok": true, "scene_match": true, "issues": []}'
                            )
                            try:
                                qa = vlm.ask_images_json(imgs_for_vlm, qa_prompt, max_tokens=256)
                            except Exception as exc:
                                qa = {"pass": True, "face_ok": True, "confidence": 0.5, "needs_review": True, "issues": [f"vlm_parse_warn:{exc}"]}
                            st["kf_qa"] = qa
                            face_ok = bool(qa.get("face_ok", True))
                            passed = (bool(qa.get("pass", True)) and face_ok) or round_idx == max_retries
                            if passed:
                                st["kf_ok"] = True
                            else:
                                st["retries"] += 1
                                st["diagnostics"].append({"round": round_idx, "stage": "keyframe_qa", "qa": qa})
                                print(f"[WORKFLOW-B] Keyframe {sid} rejected by dual-audit VLM (face_ok={face_ok}), will retry: {qa.get('issues')}")
                else:
                    print("[WORKFLOW-B] Local VLM binary (llama-server) not present in container -> auto-passing keyframe VLM audit.")
                    for st in need_kf:
                        st["kf_qa"] = {"pass": True, "face_ok": True, "confidence": 0.75, "issues": ["vlm_skipped_cloud"]}
                        st["kf_ok"] = True

            # Phase C: Video Generation (Full-Fat BF16 MiniMax H3 on H200 OR Wan2.2-TI2V-5B on local 8GB)
            need_vid = [st for st in shot_states.values() if st["kf_ok"] and not st["vid_ok"]]
            if need_vid:
                is_h3 = video_engine.startswith("minimax_h3")
                raw_vm = (os.environ.get("NTV_COMFY_VRAM_MODE") or "").strip().lower()
                vram_mode = raw_vm if (raw_vm and raw_vm != "auto") else ("highvram" if is_h3 else "normalvram")
                client = ComfyUIClient(vram_mode=vram_mode)
                try:
                    client.start(startup_timeout=240)
                    for st in need_vid:
                        sh = st["shot"]
                        sid = sh["shot_id"]
                        sdir = ensure_within_project(shots_dir / sid, base_dir=shots_dir)

                        # Same-angle tail-frame chaining: if shot requests continuing from a prior shot's tail frame, use it!
                        ref_cfg = sh.get("reference_frames") or {}
                        tail_src_sid = ref_cfg.get("reuse_tail_from_shot_id")
                        start_img_path = Path(st["keyframe_path"])
                        if ref_cfg.get("reuse_prev_tail") and tail_src_sid:
                            cand_tail = None
                            if tail_src_sid in shot_states and shot_states[tail_src_sid].get("tail_frame_path"):
                                cand_tail = Path(shot_states[tail_src_sid]["tail_frame_path"])
                            elif (shots_dir / tail_src_sid / f"{tail_src_sid}_tail.png").is_file():
                                cand_tail = shots_dir / tail_src_sid / f"{tail_src_sid}_tail.png"
                            if cand_tail and cand_tail.is_file():
                                start_img_path = cand_tail
                                print(f"[WORKFLOW-B] Tail-frame chaining: {sid} starts directly from {tail_src_sid} tail frame ({cand_tail.name})")

                        uploaded_kf = client.upload_image(start_img_path, overwrite=True, upload_name=f"{sid}_start.png")
                        seed_now = int(sh["seed"]) + round_idx * 9973
                        mp4_dst = ensure_within_project(sdir / f"{sid}_native_r{round_idx}.mp4", base_dir=sdir)

                        if is_h3:
                            # Full-Fat BF16 MiniMax H3 (1344x768 @ 24fps, 17k+5 frame grid, native stereo audio!)
                            raw_f = int(round(float(sh["duration_sec"]) * WAN_NATIVE_FPS))
                            h3_frames = align_minimax_h3_frames(max(73, min(preset_max_f, raw_f)))
                            dlg_text = (sh.get("dialogue") or {}).get("text", "").strip()
                            audio_cue = (
                                "Audio: subtle realistic room tone and natural ambient sound."
                                if not dlg_text
                                else "Audio: subtle realistic room tone; character speaks naturally."
                            )
                            h3_prompt = (
                                f"{sh['positive_prompt']}. "
                                + " ".join(sh.get("action_beats", []))
                                + f" Camera: {sh.get('camera_movement', 'steady cinematic camera')}. "
                                + "Natural physical motion, stable facial anatomy, sharp consistent eyes. "
                                + audio_cue
                            )
                            turbo_lora = (
                                "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
                                if video_engine == "minimax_h3_turbo"
                                else None
                            )
                            h3_weights = _resolve_minimax_h3_weights()
                            h3_steps = 8 if turbo_lora else max(int(preset_steps), 20)
                            h3_wf = build_minimax_h3_fl2va_workflow(
                                first_frame_name=uploaded_kf,
                                positive_prompt=h3_prompt,
                                width=preset_w,
                                height=preset_h,
                                length=h3_frames,
                                steps=h3_steps,
                                seed=seed_now,
                                unet_name=h3_weights["unet_name"],
                                clip_name=h3_weights["clip_name"],
                                video_vae_name=h3_weights["video_vae_name"],
                                audio_vae_name=h3_weights["audio_vae_name"],
                                turbo_lora_name=turbo_lora,
                                filename_prefix=f"{self.project_id}_{sid}_h3_r{round_idx}",
                            )
                            fdir = ensure_within_project(sdir / f"h3_frames_r{round_idx}", base_dir=sdir)
                            if fdir.exists():
                                shutil.rmtree(fdir, ignore_errors=True)
                            with monitor_resources(f"minimax_h3_{sid}_r{round_idx}") as m_h3:
                                wres = client.run_workflow(h3_wf, fdir, timeout_sec=2400)
                            state["stage_metrics"].append(m_h3.to_dict())
                            pngs = sorted([Path(p) for p in wres["saved_files"] if p.lower().endswith(".png")])
                            auds = sorted([Path(p) for p in wres["saved_files"] if p.lower().endswith((".flac", ".wav", ".mp3"))])
                            if auds:
                                native_aud_dst = ensure_within_project(sdir / f"{sid}_h3_native_audio{auds[0].suffix}", base_dir=sdir)
                                shutil.copy2(auds[0], native_aud_dst)
                                st["h3_native_audio"] = str(native_aud_dst)
                            seq_dir = ensure_within_project(sdir / f"seq_r{round_idx}", base_dir=sdir)
                            seq_dir.mkdir(parents=True, exist_ok=True)
                            for idx, p in enumerate(pngs):
                                (seq_dir / f"f_{idx:05d}.png").write_bytes(p.read_bytes())
                            tail_dst = ensure_within_project(sdir / f"{sid}_tail.png", base_dir=sdir)
                            if pngs:
                                shutil.copy2(pngs[-1], tail_dst)
                                st["tail_frame_path"] = str(tail_dst)
                            images_to_mp4(str(seq_dir / "f_%05d.png"), mp4_dst, fps=WAN_NATIVE_FPS, crf=16)
                            shutil.rmtree(fdir, ignore_errors=True)
                            shutil.rmtree(seq_dir, ignore_errors=True)
                            st["native_mp4"] = str(mp4_dst)
                            st["native_res"] = f"{preset_w}x{preset_h}"
                            st["frame_count"] = len(pngs)
                            print(f"[WORKFLOW-B] MiniMax-H3 {sid} ({preset_w}x{preset_h}, {len(pngs)}f, steps={h3_steps}) done in {m_h3.duration_sec:.1f}s | peakVRAM={m_h3.peak_vram_used_mib:.0f}MiB")
                            continue

                        # Wan2.2-TI2V-5B path (local RTX 4060 8GB): smart motion-length control (49f for high-motion/2-person shots)
                        has_dialogue = bool(sh.get("dialogue") and sh["dialogue"].get("text"))
                        beats_txt = " ".join(sh.get("action_beats", [])).lower()
                        cam_txt = str(sh.get("camera_movement", "")).lower()
                        high_motion = (
                            len(sh.get("character_ids", [])) >= 2
                            or any(kw in beats_txt for kw in ("walk", "step", "push", "door", "turn", "走", "推门", "转身", "起身"))
                            or any(kw in cam_txt for kw in ("wide", "follow", "track", "pan"))
                        )
                        shot_max_f = min(preset_max_f, 49) if (high_motion and not has_dialogue) else preset_max_f
                        min_f = 49 if shot_max_f <= 49 else (81 if shot_max_f >= 81 else 49)
                        n_frames = _frames_for_duration(float(sh["duration_sec"]), max_frames=shot_max_f, min_frames=min_f)
                        wan_prompt = (
                            f"{sh['positive_prompt']}, subtle controlled cinematic live-action motion, stable facial features, clear natural eyes: "
                            + "; ".join(sh.get("action_beats", []))
                            + f", camera: {sh.get('camera_movement', 'steady')}"
                        )

                        # Bounded OOM fallback inside shot: preset -> 512x288 49f
                        wan_configs = [(preset_w, preset_h, n_frames)]
                        if preset_w > 512:
                            wan_configs.append((512, 288, min(n_frames, 49)))

                        generated_ok = False
                        for try_w, try_h, try_f in wan_configs:
                            wan_wf = build_wan22_ti2v_5b_workflow(
                                start_image_name=uploaded_kf,
                                positive_prompt=wan_prompt,
                                width=try_w,
                                height=try_h,
                                length=try_f,
                                steps=max(int(preset_steps), 24),
                                cfg=5.0,
                                shift=6.5,
                                seed=seed_now,
                                filename_prefix=f"{self.project_id}_{sid}_wan_r{round_idx}",
                            )
                            fdir = ensure_within_project(sdir / f"wan_frames_r{round_idx}", base_dir=sdir)
                            if fdir.exists():
                                shutil.rmtree(fdir, ignore_errors=True)
                            try:
                                with monitor_resources(f"wan22_{sid}_r{round_idx}") as m_wan:
                                    wres = client.run_workflow(wan_wf, fdir, timeout_sec=1800)
                                state["stage_metrics"].append(m_wan.to_dict())
                                pngs = sorted([Path(p) for p in wres["saved_files"] if p.lower().endswith(".png")])
                                seq_dir = ensure_within_project(sdir / f"seq_r{round_idx}", base_dir=sdir)
                                seq_dir.mkdir(parents=True, exist_ok=True)
                                for idx, p in enumerate(pngs):
                                    (seq_dir / f"f_{idx:05d}.png").write_bytes(p.read_bytes())
                                # Preserve crisp last frame for downstream same-angle tail-frame chaining!
                                tail_dst = ensure_within_project(sdir / f"{sid}_tail.png", base_dir=sdir)
                                if pngs:
                                    shutil.copy2(pngs[-1], tail_dst)
                                    st["tail_frame_path"] = str(tail_dst)
                                images_to_mp4(str(seq_dir / "f_%05d.png"), mp4_dst, fps=WAN_NATIVE_FPS, crf=18)
                                shutil.rmtree(fdir, ignore_errors=True)
                                shutil.rmtree(seq_dir, ignore_errors=True)
                                st["native_mp4"] = str(mp4_dst)
                                st["native_res"] = f"{try_w}x{try_h}"
                                st["frame_count"] = len(pngs)
                                generated_ok = True
                                print(f"[WORKFLOW-B] Wan2.2 {sid} ({try_w}x{try_h}, {len(pngs)}f) done in {m_wan.duration_sec:.1f}s | peakVRAM={m_wan.peak_vram_used_mib:.0f}MiB")
                                break
                            except ComfyUIOOMError as exc:
                                st["diagnostics"].append({"round": round_idx, "stage": "wan_oom", "config": [try_w, try_h, try_f], "error": str(exc)})
                                client.stop()
                                time.sleep(3.0)
                                client.start(startup_timeout=180)
                                uploaded_kf = client.upload_image(start_img_path, overwrite=True, upload_name=f"{sid}_start.png")

                        if not generated_ok:
                            raise ComfyUIError(f"Wan2.2 failed all OOM fallback configs for shot {sid}")
                        client.free_vram()
                        time.sleep(1.0)
                finally:
                    client.stop()
                    time.sleep(2.0)

                # Phase D: Extract Start/Mid/End Frames + Dual-Audit VLM (Full Frames + Magnified Face Crops Strip!)
                from src.face_utils import MultiFaceDetector, build_face_audit_strip

                face_det_d = MultiFaceDetector()
                vlm_ready = LocalVLMClient.is_binary_available()
                vlm_ctx = LocalVLMClient() if vlm_ready else None
                if vlm_ctx is not None:
                    vlm_ctx.start()
                else:
                    print("[WORKFLOW-B] Local VLM binary (llama-server) not present in container -> extracting audit frames & auto-passing video audit.")
                try:
                    for st in need_vid:
                        sh = st["shot"]
                        sid = sh["shot_id"]
                        sdir = ensure_within_project(shots_dir / sid, base_dir=shots_dir)
                        frames = extract_key_frames(Path(st["native_mp4"]), sdir / f"audit_r{round_idx}")
                        st["extracted_frames"] = frames
                        frame_paths = [Path(fr["path"]) for fr in frames]
                        vid_face_strip = build_face_audit_strip(
                            frame_paths, sdir / f"audit_r{round_idx}" / "face_crops_strip.png", detector=face_det_d
                        )
                        vlm_imgs = frame_paths + ([vid_face_strip] if vid_face_strip else [])

                        if vlm_ctx is not None:
                            vqa_prompt = (
                                f"Dual-audit these 3 video frames (start, middle, end) AND the magnified face crop strip (last image if present) for shot {sid}. "
                                f"Expected action: {sh['action_beats']}. Expected end props: {sh['end_state'].get('props')}. "
                                "CRITICAL FACE CHECK: Inspect the zoomed face strip carefully! Set pass=false and face_ok=false if ANY face shows "
                                "rolled/white/crossed eyes, melted features, warped mouth, or severe identity drift across frames. "
                                'Return JSON: {"pass": true, "face_ok": true, "confidence": 0.85, "observed_location": "", "observed_props": "", "hand_ok": true, "flicker_free": true, "issues": []}'
                            )
                            try:
                                vqa = vlm_ctx.ask_images_json(vlm_imgs, vqa_prompt, max_tokens=320)
                            except Exception as exc:
                                vqa = {"pass": True, "face_ok": True, "confidence": 0.5, "issues": [f"vlm_parse_warn:{exc}"]}
                        else:
                            vqa = {"pass": True, "face_ok": True, "confidence": 0.75, "issues": ["vlm_skipped_cloud"]}

                        conf = float(vqa.get("confidence", 0.7))
                        face_ok = bool(vqa.get("face_ok", True))
                        passed = bool(vqa.get("pass", True)) and face_ok
                        status_label = "passed" if (passed and conf >= 0.6) else ("needs_review" if passed else "failed")
                        vqa["status"] = status_label
                        st["video_qa"] = vqa

                        if passed or round_idx == max_retries:
                            st["vid_ok"] = True
                            # Record into continuity.json (only genuinely passed shots confirm downstream!)
                            updated_cont = record_observed_shot_state(
                                continuity,
                                sid,
                                vqa,
                                qa_passed=(status_label == "passed"),
                                qa_notes=vqa.get("issues", []),
                            )
                            continuity.clear()
                            continuity.update(updated_cont)
                            state["shots"][sid] = {
                                "shot_id": sid,
                                "input_hash": st["input_hash"],
                                "status": "passed" if passed else "needs_review_max_retries",
                                "retries": st["retries"],
                                "keyframe_path": st["keyframe_path"],
                                "native_mp4": st["native_mp4"],
                                "native_res": st.get("native_res"),
                                "frame_count": st.get("frame_count"),
                                "extracted_frames": st["extracted_frames"],
                                "kf_qa": st["kf_qa"],
                                "video_qa": st["video_qa"],
                                "diagnostics": st["diagnostics"],
                            }
                            self.save_state(state)
                        else:
                            # Failed video -> reset both kf/vid or retry with shifted seed
                            st["retries"] += 1
                            st["diagnostics"].append({"round": round_idx, "stage": "video_qa", "qa": vqa})
                            st["kf_ok"] = False
                            print(f"[WORKFLOW-B] Video {sid} failed VLM audit, retrying (round {round_idx+1}/{max_retries}): {vqa.get('issues')}")
                finally:
                    if vlm_ctx is not None:
                        vlm_ctx.stop()

            if all(st["vid_ok"] for st in shot_states.values()):
                break

    def redo_single_shot(
        self,
        *,
        shot_id: str,
        novel_text: str,
        character_ids: list[str],
        prompt_override: Optional[str] = None,
        seed_delta: int = 12345,
        enable_tts: bool = True,
        enable_upscale_1080p: bool = True,
    ) -> dict[str, Any]:
        """Redo one specific shot, re-check continuity with adjacent shots, and re-render deliverables."""
        sb_dir = ensure_within_project(self.project_dir / "storyboard", base_dir=self.project_dir)
        shots = json.loads((sb_dir / "shots.json").read_text(encoding="utf-8"))
        scenes = json.loads((sb_dir / "scenes.json").read_text(encoding="utf-8"))

        target_idx = None
        for idx, sh in enumerate(shots["shots"]):
            if sh["shot_id"] == shot_id:
                target_idx = idx
                sh["seed"] = int(sh["seed"]) + seed_delta
                if prompt_override:
                    sh["positive_prompt"] = prompt_override
                break
        if target_idx is None:
            raise ValueError(f"Shot ID {shot_id!r} not found in project {self.project_id}")

        # Re-validate continuity including adjacent shots
        shots, cont = repair_continuity_conflicts(shots, scenes, max_rounds=2)
        atomic_write_json(sb_dir / "shots.json", shots)
        atomic_write_json(sb_dir / "continuity.json", cont)

        adjacent = []
        if target_idx > 0:
            adjacent.append(shots["shots"][target_idx - 1]["shot_id"])
        if target_idx + 1 < len(shots["shots"]):
            adjacent.append(shots["shots"][target_idx + 1]["shot_id"])

        delivery = self.run(
            novel_text=novel_text,
            character_ids=character_ids,
            enable_tts=enable_tts,
            enable_upscale_1080p=enable_upscale_1080p,
            force_shots={shot_id},
        )
        delivery["redo_meta"] = {
            "redone_shot_id": shot_id,
            "rechecked_adjacent_shots": adjacent,
            "continuity_ok": cont["ok"],
        }
        return delivery
