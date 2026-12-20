"""Subprocess worker executed inside envs/audio to synthesize Chinese speech with Qwen3-TTS-12Hz-0.6B-CustomVoice."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.env_isolation import configure_project_env
from src.paths import atomic_write_json, ensure_within_project


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: python -m src.tts_worker <jobs.json> <results.json>", file=sys.stderr)
        return 2

    configure_project_env(policy="runtime")
    jobs_path = ensure_within_project(sys.argv[1], allow_nonexistent=False)
    out_path = ensure_within_project(sys.argv[2])
    payload = json.loads(jobs_path.read_text(encoding="utf-8"))
    model_dir = str(ensure_within_project(payload["model_dir"], allow_nonexistent=False))
    jobs = payload.get("jobs", [])

    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    if device == "cpu":
        dtype = torch.float32

    model = Qwen3TTSModel.from_pretrained(
        model_dir,
        device_map=device,
        dtype=dtype,
        local_files_only=True,
    )

    supported_speakers = []
    try:
        supported_speakers = list(model.get_supported_speakers())
    except Exception:
        supported_speakers = ["vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee"]
    spk_lookup = {s.lower(): s for s in supported_speakers}

    out_items = []
    out_dir = out_path.parent
    for job in jobs:
        jid = job["id"]
        text = str(job["text"]).strip()
        if not text:
            continue
        req_speaker = str(job.get("speaker") or "vivian").strip()
        speaker = spk_lookup.get(req_speaker.lower(), supported_speakers[0] if supported_speakers else req_speaker)
        lang = job.get("language") or "Chinese"
        instruct = job.get("instruct") or ""

        kwargs = {"text": text, "language": lang, "speaker": speaker}
        if instruct:
            kwargs["instruct"] = instruct

        wavs, sr = model.generate_custom_voice(**kwargs)
        raw_wav = ensure_within_project(out_dir / f"{jid}_raw.wav", base_dir=out_dir)
        sf.write(str(raw_wav), wavs[0], sr)
        out_items.append(
            {
                "id": jid,
                "shot_id": job.get("shot_id"),
                "speaker_id": job.get("speaker_id"),
                "speaker_voice": speaker,
                "text": text,
                "raw_wav_path": str(raw_wav),
                "sample_rate": int(sr),
            }
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    atomic_write_json(out_path, {"ok": True, "supported_speakers": supported_speakers, "items": out_items})
    return 0


if __name__ == "__main__":
    sys.exit(main())
