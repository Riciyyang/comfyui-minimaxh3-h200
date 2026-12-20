"""Visible-speaker lip-sync engine wrapping MuseTalk 1.5 (strictly ModelScope weights, isolated envs/audio).

Only processes shots marked visible_speaker=True where a single clear speaker face is detected,
avoiding modifying listeners/bystanders. Gracefully records diagnostic if face is occluded or absent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.env_isolation import configure_project_env
from src.model_downloader import resolve_model_path
from src.paths import ensure_within_project, get_project_root


def run_lipsync_for_shot(
    video_mp4: Path,
    audio_wav: Path,
    out_mp4: Path,
    *,
    speech_start_sec: float = 0.0,
    speech_end_sec: float | None = None,
    timeout_sec: int = 600,
) -> dict[str, Any]:
    """Run MuseTalk 1.5 lip-sync on a visible-speaker shot inside envs/audio subprocess.

    Only modifies frames within [speech_start_sec, speech_end_sec] with smooth edge blending and
    temporally smoothed face boxes so silent frames remain 100% untouched.
    """
    configure_project_env(policy="runtime")
    root = get_project_root()
    src_v = ensure_within_project(video_mp4, allow_nonexistent=False)
    src_a = ensure_within_project(audio_wav, allow_nonexistent=False)
    dst_v = ensure_within_project(out_mp4)
    dst_v.parent.mkdir(parents=True, exist_ok=True)

    # Verify locked MuseTalk 1.5 weights exist locally (no fallback download)
    unet_path = resolve_model_path("musetalk_v15_unet", require_exists=True)
    cfg_path = resolve_model_path("musetalk_v15_config", require_exists=True)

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

    env = os.environ.copy()
    env["NTV_NETWORK_POLICY"] = "runtime"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUTF8"] = "1"

    end_arg = str(speech_end_sec) if speech_end_sec is not None else "-1"
    cmd = [
        str(audio_py),
        "-m", "src.lipsync_worker",
        str(src_v),
        str(src_a),
        str(dst_v),
        str(unet_path),
        str(cfg_path),
        str(speech_start_sec),
        end_arg,
    ]
    res = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec)
    if res.returncode != 0:
        return {
            "ok": False,
            "error": f"lipsync_worker failed (code={res.returncode}): {res.stderr[-800:]}",
            "stdout": res.stdout[-400:],
        }
    try:
        return json.loads(res.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": dst_v.is_file(), "output": str(dst_v)}
