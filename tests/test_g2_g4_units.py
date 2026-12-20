"""Unit tests for Workflow A registry/splitting, SRT subtitles, FFmpeg audio ducking, and multi-venv isolation."""

from __future__ import annotations

import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.character_registry import export_character_bundle, load_character_asset, publish_character_asset
from src.character_workflow import ingest_three_view_inputs
from src.env_isolation import configure_project_env
from src.ffmpeg_utils import mix_timeline_audio, probe_media, run_ffmpeg
from src.paths import ensure_within_project
from src.subtitles import build_srt_from_timeline


class TestWorkflowHelpersAndVenvs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_project_env(policy="runtime")

    def test_01_three_view_split_and_face_crop(self) -> None:
        tmp = ensure_within_project(ROOT / "temp" / "_unit_3view")
        tmp.mkdir(parents=True, exist_ok=True)
        sheet = tmp / "sheet.png"
        Image.new("RGB", (900, 400), (180, 185, 190)).save(sheet)
        try:
            res = ingest_three_view_inputs(character_id="_unit_char", input_sheet=sheet)
            for k in ("front", "side", "back", "face_crop"):
                self.assertTrue(Path(res["views"][k]).is_file(), msg=f"Missing view {k}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(ROOT / "datasets" / "_unit_char", ignore_errors=True)

    def test_02_srt_generation_and_boundary_validation(self) -> None:
        tmp = ensure_within_project(ROOT / "temp" / "_unit_srt")
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            srt = tmp / "test.srt"
            rep = build_srt_from_timeline(
                [
                    {"start_sec": 0.5, "end_sec": 2.3, "text": "车票带了吗？", "speaker_name": "周远"},
                    {"start_sec": 4.0, "end_sec": 6.1, "text": "这次没忘。", "speaker_name": "林岚"},
                ],
                srt,
                video_duration_sec=10.0,
            )
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["entry_count"], 2)
            content = srt.read_text(encoding="utf-8")
            self.assertIn("车票带了吗？", content)
            self.assertIn("这次没忘。", content)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_03_audio_mixing_with_ducking(self) -> None:
        tmp = ensure_within_project(ROOT / "temp" / "_unit_mix")
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            dlg_wav = tmp / "dlg.wav"
            amb_wav = tmp / "amb.wav"
            out_wav = tmp / "mixed.wav"
            run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:duration=1.2", "-ar", "48000", "-ac", "2", str(dlg_wav)])
            run_ffmpeg(["-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.1:duration=3.0", "-ar", "48000", "-ac", "2", str(amb_wav)])
            mix_timeline_audio(3.0, [{"wav_path": str(dlg_wav), "start_sec": 0.5}], out_wav, ambient_wav=amb_wav)
            meta = probe_media(out_wav)
            self.assertTrue(meta["has_audio"])
            self.assertGreaterEqual(meta["duration_sec"], 2.8)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_04_all_created_venvs_block_huggingface_automatically(self) -> None:
        for env_name in ("comfyui", "train", "audio"):
            py = ROOT / "envs" / env_name / "Scripts" / "python.exe"
            if not py.is_file():
                continue
            code = (
                "import socket\n"
                "try:\n"
                "  socket.getaddrinfo('huggingface.co', 443)\n"
                "  raise SystemExit(2)\n"
                "except RuntimeError as e:\n"
                "  assert 'blocked' in str(e).lower()\n"
                "  print('OK', e)\n"
            )
            proc = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, msg=f"venv {env_name} failed HF block test: {proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
