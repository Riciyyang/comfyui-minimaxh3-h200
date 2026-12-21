"""FFmpeg / FFprobe media utilities: encoding, mixing with ducking, frame extraction, and integrity checks."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

from src.paths import ensure_within_project


class MediaError(RuntimeError):
    """Raised when FFmpeg / FFprobe fails or media fails integrity checks."""


def run_ffmpeg(args: list[str], *, timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = ["ffmpeg", "-hide_banner", "-y", *args]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if res.returncode != 0:
        raise MediaError(f"FFmpeg failed (code={res.returncode}): {' '.join(cmd[:12])}...\n{res.stderr[-1500:]}")
    return res


def probe_media(path: Path) -> dict[str, Any]:
    target = ensure_within_project(path, allow_nonexistent=False)
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(target),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    if res.returncode != 0:
        raise MediaError(f"ffprobe failed on {target}: {res.stderr}")
    info = json.loads(res.stdout)
    vstream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    astream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    fmt = info.get("format", {})

    fps = 0.0
    if vstream and vstream.get("r_frame_rate"):
        num, den = vstream["r_frame_rate"].split("/")
        fps = float(num) / max(float(den), 1.0)

    return {
        "path": str(target),
        "duration_sec": round(float(fmt.get("duration", 0.0)), 3),
        "size_bytes": int(fmt.get("size", target.stat().st_size)),
        "has_video": vstream is not None,
        "has_audio": astream is not None,
        "width": int(vstream.get("width", 0)) if vstream else 0,
        "height": int(vstream.get("height", 0)) if vstream else 0,
        "fps": round(fps, 3),
        "video_codec": vstream.get("codec_name") if vstream else None,
        "audio_codec": astream.get("codec_name") if astream else None,
        "audio_sample_rate": int(astream.get("sample_rate", 0)) if astream and astream.get("sample_rate") else 0,
        "nb_frames": int(vstream.get("nb_frames", 0)) if vstream and str(vstream.get("nb_frames", "")).isdigit() else None,
    }


def images_to_mp4(
    frame_pattern: str,
    out_mp4: Path,
    *,
    fps: float = 24.0,
    crf: int = 18,
    scale: Optional[tuple[int, int]] = None,
) -> Path:
    dest = ensure_within_project(out_mp4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    vf_parts = []
    if scale:
        vf_parts.append(f"scale={scale[0]}:{scale[1]}:flags=lanczos")
    vf_parts.append("format=yuv420p")
    args = [
        "-framerate", str(fps),
        "-i", frame_pattern,
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-movflags", "+faststart",
        str(dest),
    ]
    run_ffmpeg(args)
    return dest


def extract_key_frames(video_path: Path, out_dir: Path, ratios: tuple[float, ...] = (0.05, 0.5, 0.92)) -> list[dict[str, Any]]:
    """Extract start/mid/end frames with exact timestamps for visual audit and evidence sheets."""
    src = ensure_within_project(video_path, allow_nonexistent=False)
    dest_dir = ensure_within_project(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_media(src)
    dur = max(meta["duration_sec"], 0.1)
    results = []
    for idx, r in enumerate(ratios):
        ts = round(max(0.0, min(dur - 0.04, dur * r)), 3)
        out_png = ensure_within_project(dest_dir / f"frame_{idx:02d}_{ts:.2f}s.png", base_dir=dest_dir)
        run_ffmpeg(["-ss", f"{ts:.3f}", "-i", str(src), "-frames:v", "1", "-q:v", "2", str(out_png)])
        results.append({"index": idx, "timestamp_sec": ts, "path": str(out_png)})
    return results


def concat_video_clips(clip_paths: list[Path], out_mp4: Path, *, target_fps: Optional[float] = None, scale: Optional[tuple[int, int]] = None) -> Path:
    """Re-encode & concatenate clips cleanly (no timestamp glitches or cross-cut frame blending)."""
    dest = ensure_within_project(out_mp4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    list_file = ensure_within_project(dest.parent / f".concat_{dest.stem}.txt")
    lines = []
    for p in clip_paths:
        rp = ensure_within_project(p, allow_nonexistent=False)
        escaped = str(rp).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    vf_parts = []
    if scale:
        vf_parts.append(f"scale={scale[0]}:{scale[1]}:flags=lanczos")
    if target_fps:
        vf_parts.append(f"fps={target_fps}")
    vf_parts.append("format=yuv420p")

    try:
        run_ffmpeg(
            [
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_file),
                "-vf", ",".join(vf_parts),
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-an",
                "-movflags", "+faststart",
                str(dest),
            ]
        )
    finally:
        list_file.unlink(missing_ok=True)
    return dest


def mux_audio_and_subtitles(
    video_mp4: Path,
    audio_wav: Path,
    out_mp4: Path,
    *,
    srt_path: Optional[Path] = None,
    burn_subtitles: bool = False,
) -> Path:
    """Mux H.264 video + AAC audio and optionally burn UTF-8 Chinese subtitles."""
    v = ensure_within_project(video_mp4, allow_nonexistent=False)
    a = ensure_within_project(audio_wav, allow_nonexistent=False)
    dest = ensure_within_project(out_mp4)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if burn_subtitles and srt_path is not None:
        s = ensure_within_project(srt_path, allow_nonexistent=False)
        # Escape Windows drive colon and backslashes for FFmpeg subtitles filter
        s_escaped = str(s).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        font_name = "Microsoft YaHei" if os.name == "nt" else "Noto Sans CJK SC"
        vf = (
            f"subtitles='{s_escaped}':charenc=UTF-8:"
            f"force_style='FontName={font_name},FontSize=20,PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=1,MarginV=28'"
        )
        run_ffmpeg(
            [
                "-i", str(v),
                "-i", str(a),
                "-vf", vf,
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "192k",
                "-ar", "48000",
                "-ac", "2",
                "-shortest",
                "-movflags", "+faststart",
                str(dest),
            ]
        )
    else:
        run_ffmpeg(
            [
                "-i", str(v),
                "-i", str(a),
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-ar", "48000",
                "-ac", "2",
                "-shortest",
                "-movflags", "+faststart",
                str(dest),
            ]
        )
    return dest


def mix_timeline_audio(
    total_duration_sec: float,
    dialogue_events: list[dict[str, Any]],
    out_wav: Path,
    *,
    ambient_wav: Optional[Path] = None,
    bgm_wav: Optional[Path] = None,
    ambient_volume: float = 0.22,
    bgm_volume: float = 0.16,
) -> Path:
    """Mix dialogue/narration clips onto exact timeline timestamps with optional ducked ambient/BGM."""
    dest = ensure_within_project(out_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)

    inputs = ["-f", "lavfi", "-t", f"{total_duration_sec:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    filter_parts: list[str] = []
    voice_labels: list[str] = []
    idx = 1

    for ev in dialogue_events:
        wav_p = ensure_within_project(ev["wav_path"], allow_nonexistent=False)
        delay_ms = max(0, int(round(float(ev["start_sec"]) * 1000)))
        vol = float(ev.get("volume", 1.0))
        inputs += ["-i", str(wav_p)]
        lbl = f"v{idx}"
        filter_parts.append(
            f"[{idx}:a]aresample=48000,aformat=channel_layouts=stereo,volume={vol},adelay={delay_ms}|{delay_ms}[{lbl}]"
        )
        voice_labels.append(f"[{lbl}]")
        idx += 1

    if voice_labels:
        mix_in = "[0:a]" + "".join(voice_labels)
        filter_parts.append(
            f"{mix_in}amix=inputs={1 + len(voice_labels)}:duration=first:dropout_transition=0:normalize=0[voice_bus]"
        )
    else:
        filter_parts.append("[0:a]acopy[voice_bus]")

    bg_buses: list[str] = []
    if ambient_wav is not None:
        amb_p = ensure_within_project(ambient_wav, allow_nonexistent=False)
        inputs += ["-stream_loop", "-1", "-i", str(amb_p)]
        filter_parts.append(
            f"[{idx}:a]atrim=0:{total_duration_sec:.3f},aresample=48000,aformat=channel_layouts=stereo,"
            f"volume={ambient_volume}[amb_raw]"
        )
        bg_buses.append("[amb_raw]")
        idx += 1

    if bgm_wav is not None:
        bgm_p = ensure_within_project(bgm_wav, allow_nonexistent=False)
        inputs += ["-stream_loop", "-1", "-i", str(bgm_p)]
        filter_parts.append(
            f"[{idx}:a]atrim=0:{total_duration_sec:.3f},aresample=48000,aformat=channel_layouts=stereo,"
            f"volume={bgm_volume}[bgm_raw]"
        )
        bg_buses.append("[bgm_raw]")
        idx += 1

    if bg_buses:
        if len(bg_buses) == 1:
            filter_parts.append(f"{bg_buses[0]}acopy[bg_pre]")
        else:
            filter_parts.append(f"{''.join(bg_buses)}amix=inputs={len(bg_buses)}:duration=first:normalize=0[bg_pre]")
        # Duck background automatically whenever dialogue bus has speech energy
        filter_parts.append("[voice_bus]asplit=2[v_sc][v_mix]")
        filter_parts.append(
            "[bg_pre][v_sc]sidechaincompress=threshold=0.02:ratio=6:attack=25:release=300[bg_ducked]"
        )
        filter_parts.append(
            "[v_mix][bg_ducked]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[out_a]"
        )
    else:
        filter_parts.append("[voice_bus]alimiter=limit=0.95[out_a]")

    args = [
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[out_a]",
        "-t", f"{total_duration_sec:.3f}",
        "-c:a", "pcm_s16le",
        "-ar", "48000",
        "-ac", "2",
        str(dest),
    ]
    run_ffmpeg(args)
    return dest


def verify_video_integrity(video_path: Path, *, min_duration_sec: float = 0.5) -> dict[str, Any]:
    """Verify video decodability, audio/video durations, black frames, and freeze frames."""
    target = ensure_within_project(video_path, allow_nonexistent=False)
    meta = probe_media(target)

    # Full decode + blackdetect + freezedetect
    cmd = [
        "ffmpeg", "-hide_banner", "-v", "info",
        "-i", str(target),
        "-vf", "blackdetect=d=0.3:pix_th=0.08,freezedetect=n=-55dB:d=1.2",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    black_hits = re.findall(r"black_duration:([0-9.]+)", res.stderr)
    freeze_hits = re.findall(r"freeze_duration:([0-9.]+)", res.stderr)
    decode_ok = res.returncode == 0

    issues: list[str] = []
    if not decode_ok:
        issues.append(f"FFmpeg decode returned {res.returncode}")
    if meta["duration_sec"] < min_duration_sec:
        issues.append(f"Duration {meta['duration_sec']}s < expected min {min_duration_sec}s")
    if black_hits:
        issues.append(f"Detected {len(black_hits)} black segments: {black_hits}")
    if freeze_hits:
        issues.append(f"Detected {len(freeze_hits)} long freeze segments: {freeze_hits}")

    return {
        "ok": len(issues) == 0,
        "decode_ok": decode_ok,
        "meta": meta,
        "black_segments": [float(x) for x in black_hits],
        "freeze_segments": [float(x) for x in freeze_hits],
        "issues": issues,
    }
