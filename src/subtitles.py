"""UTF-8 SRT subtitle generator and boundary validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.paths import atomic_write_text, ensure_within_project


def _fmt_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_srt_from_timeline(
    entries: list[dict[str, Any]],
    out_srt: Path,
    *,
    video_duration_sec: float,
) -> dict[str, Any]:
    """Generate UTF-8 SRT file from dialogue/narration timeline entries and validate boundaries."""
    dest = ensure_within_project(out_srt)
    blocks: list[str] = []
    validated: list[dict[str, Any]] = []
    issues: list[str] = []

    prev_end = 0.0
    idx = 0
    for item in entries:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        start = max(0.0, float(item["start_sec"]))
        end = min(video_duration_sec, float(item["end_sec"]))
        if start < prev_end:
            start = prev_end
        if end <= start + 0.15:
            issues.append(f"Subtitle entry too short after clamping: {text!r} ({start:.2f}->{end:.2f})")
            end = min(video_duration_sec, start + 0.5)
        if end > video_duration_sec + 0.05:
            issues.append(f"Subtitle entry exceeds video duration: {end:.2f} > {video_duration_sec:.2f}")

        idx += 1
        speaker = item.get("speaker_name")
        line_text = f"{speaker}：{text}" if (speaker and item.get("show_speaker")) else text
        blocks.append(f"{idx}\n{_fmt_srt_ts(start)} --> {_fmt_srt_ts(end)}\n{line_text}\n")
        validated.append({"index": idx, "start_sec": round(start, 3), "end_sec": round(end, 3), "text": line_text})
        prev_end = end

    content = "\n".join(blocks)
    atomic_write_text(dest, content, encoding="utf-8")
    return {
        "ok": len(issues) == 0,
        "srt_path": str(dest),
        "entry_count": len(validated),
        "entries": validated,
        "issues": issues,
    }
