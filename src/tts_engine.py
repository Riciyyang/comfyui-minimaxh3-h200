"""Chinese TTS engine wrapping Qwen3-TTS-12Hz-0.6B-CustomVoice (ModelScope local-only) in isolated envs/audio."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.env_isolation import configure_project_env
from src.ffmpeg_utils import probe_media, run_ffmpeg
from src.model_downloader import resolve_model_path
from src.paths import atomic_write_json, ensure_within_project, get_project_root


def get_tts_model_dir() -> Path:
    model_file = resolve_model_path("qwen3_tts_06b_model", require_exists=True)
    return model_file.parent


def synthesize_batch_in_audio_env(
    jobs: list[dict[str, Any]],
    out_dir: Path,
    *,
    timeout_sec: int = 900,
) -> list[dict[str, Any]]:
    """Run Qwen3-TTS-12Hz-0.6B-CustomVoice in a dedicated envs/audio subprocess so GPU VRAM is fully freed on exit."""
    configure_project_env(policy="runtime")
    root = get_project_root()
    py_win = root / "envs" / "audio" / "Scripts" / "python.exe"
    py_lin = root / "envs" / "audio" / "bin" / "python"
    py_docker = Path("/opt/venv_audio/bin/python")
    if py_win.is_file():
        audio_py = ensure_within_project(py_win, allow_nonexistent=False)
    elif py_lin.is_file():
        audio_py = ensure_within_project(py_lin, allow_nonexistent=False)
    elif py_docker.is_file():
        audio_py = py_docker
    else:
        audio_py = Path(sys.executable)
    model_dir = get_tts_model_dir()
    dest_dir = ensure_within_project(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    manifest_in = ensure_within_project(dest_dir / "_tts_jobs.json", base_dir=dest_dir)
    manifest_out = ensure_within_project(dest_dir / "_tts_results.json", base_dir=dest_dir)
    atomic_write_json(manifest_in, {"model_dir": str(model_dir), "jobs": jobs})

    env = os.environ.copy()
    env["NTV_NETWORK_POLICY"] = "runtime"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUTF8"] = "1"

    cmd = [str(audio_py), "-m", "src.tts_worker", str(manifest_in), str(manifest_out)]
    res = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec)
    if res.returncode != 0:
        raise RuntimeError(f"Qwen3-TTS worker failed (code={res.returncode}):\nSTDOUT: {res.stdout[-1200:]}\nSTDERR: {res.stderr[-1200:]}")

    results = json.loads(manifest_out.read_text(encoding="utf-8"))
    # Normalize all WAVs to 48kHz stereo PCM and probe exact durations
    final_items = []
    for item in results.get("items", []):
        raw_wav = ensure_within_project(item["raw_wav_path"])
        norm_wav = ensure_within_project(dest_dir / f"{item['id']}.wav", base_dir=dest_dir)
        run_ffmpeg(["-i", str(raw_wav), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(norm_wav)])
        meta = probe_media(norm_wav)
        final_items.append(
            {
                **item,
                "wav_path": str(norm_wav),
                "duration_sec": meta["duration_sec"],
            }
        )
    return final_items
