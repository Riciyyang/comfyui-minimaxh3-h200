"""Per-shot post-processing: RealESRGAN x4plus 1080p upscale + CodeFormer high-fidelity face restoration (never across cuts)."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from src.comfyui_client import ComfyUIClient
from src.ffmpeg_utils import images_to_mp4, probe_media, run_ffmpeg
from src.model_downloader import resolve_model_path
from src.paths import ensure_within_project


def upscale_clip_realesrgan_1080p(
    clip_mp4: Path,
    out_mp4: Path,
    *,
    target_width: int = 1920,
    target_height: int = 1080,
    use_realesrgan: bool = True,
    realesrgan_blend: float = 0.42,
    enable_codeformer: bool = True,
    codeformer_w: float = 0.65,
    codeformer_blend: float = 0.85,
    cinema_grade: bool = True,
) -> dict[str, Any]:
    """Upscale a single shot clip using ModelScope RealESRGAN_x4plus blended gently with Lanczos 1080p,
    followed by sequential CodeFormer face restoration (frontal/3-4 faces, controllable fidelity w)
    and unified cinematic color grade + micro 35mm film grain.

    Preserves exact native fps and duration; never alters playback speed.
    """
    src = ensure_within_project(clip_mp4, allow_nonexistent=False)
    dest = ensure_within_project(out_mp4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_media(src)
    native_fps = meta["fps"] or 24.0
    grade_vf = ",eq=contrast=1.04:saturation=0.95:gamma=1.0,noise=alls=3:allf=t" if cinema_grade else ""

    if not use_realesrgan:
        run_ffmpeg(
            [
                "-i", str(src),
                "-vf", f"scale={target_width}:{target_height}:flags=lanczos{grade_vf},format=yuv420p",
                "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-an",
                "-movflags", "+faststart", str(dest),
            ]
        )
        return {"ok": True, "method": "ffmpeg_lanczos_cinema", "native_res": f"{meta['width']}x{meta['height']}", "output_res": f"{target_width}x{target_height}", "fps": native_fps}

    model_path = resolve_model_path("realesrgan_x4plus", require_exists=True)
    work_dir = ensure_within_project(dest.parent / f"_upscale_{dest.stem}")
    in_frames = ensure_within_project(work_dir / "in", base_dir=work_dir)
    out_frames = ensure_within_project(work_dir / "out", base_dir=work_dir)
    in_frames.mkdir(parents=True, exist_ok=True)
    out_frames.mkdir(parents=True, exist_ok=True)

    try:
        run_ffmpeg(["-i", str(src), "-q:v", "2", str(in_frames / "f_%05d.png")])
        pngs = sorted(in_frames.glob("f_*.png"))
        if not pngs:
            raise RuntimeError(f"No frames extracted from {src}")

        import cv2
        import numpy as np
        import spandrel
        import torch

        from src.img_io import imread_unicode, imwrite_unicode

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        descriptor = spandrel.ModelLoader(device=device).load_from_file(str(model_path))
        model = descriptor.model.eval()
        use_fp16 = device.type == "cuda"
        if use_fp16:
            model = model.half()

        alpha = max(0.0, min(1.0, float(realesrgan_blend)))
        t0 = time.perf_counter()
        with torch.no_grad():
            for idx, p in enumerate(pngs):
                bgr = imread_unicode(p, cv2.IMREAD_COLOR)
                lanczos_1080 = cv2.resize(bgr, (target_width, target_height), interpolation=cv2.INTER_LANCZOS4)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                ten = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
                if use_fp16:
                    ten = ten.half()
                sr_ten = _tiled_forward(model, ten, scale=descriptor.scale, tile=256, pad=16)
                sr_np = (sr_ten.squeeze(0).permute(1, 2, 0).float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                sr_bgr = cv2.cvtColor(sr_np, cv2.COLOR_RGB2BGR)
                sr_1080 = cv2.resize(sr_bgr, (target_width, target_height), interpolation=cv2.INTER_AREA)
                blended = cv2.addWeighted(sr_1080, alpha, lanczos_1080, 1.0 - alpha, 0.0)
                imwrite_unicode(out_frames / f"f_{idx+1:05d}.png", blended)

        del model, descriptor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Sequential CodeFormer face restoration pass on 1080p frames (strict GPU concurrency = 1!)
        cf_faces_total = 0
        cf_applied = False
        if enable_codeformer:
            try:
                from src.face_restore import CodeFormerRestorer

                restorer = CodeFormerRestorer(device=device)
                try:
                    for out_p in sorted(out_frames.glob("f_*.png")):
                        fr_1080 = imread_unicode(out_p, cv2.IMREAD_COLOR)
                        if fr_1080 is None:
                            continue
                        restored, n_f = restorer.restore_frame(
                            fr_1080,
                            fidelity_w=codeformer_w,
                            blend_strength=codeformer_blend,
                            min_face_px=52,
                        )
                        if n_f > 0:
                            imwrite_unicode(out_p, restored)
                            cf_faces_total += n_f
                    cf_applied = True
                finally:
                    restorer.close()
            except Exception as exc:
                print(f"[POSTPROCESS] CodeFormer skipped ({exc}); continuing with RealESRGAN 1080p.")

        vf_final = "eq=contrast=1.04:saturation=0.95:gamma=1.0,noise=alls=3:allf=t,format=yuv420p" if cinema_grade else "format=yuv420p"
        run_ffmpeg(
            [
                "-framerate", str(native_fps),
                "-i", str(out_frames / "f_%05d.png"),
                "-vf", vf_final,
                "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                "-movflags", "+faststart", str(dest),
            ]
        )
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "ok": True,
            "method": f"RealESRGAN_x4plus_blend({alpha:.2f})+CodeFormer(w={codeformer_w:.2f})_cinema_1080p"
            if cf_applied
            else f"RealESRGAN_x4plus_blend({alpha:.2f})_cinema_1080p",
            "model_path": str(model_path),
            "frames": len(pngs),
            "codeformer_applied": cf_applied,
            "codeformer_faces_restored": cf_faces_total,
            "native_res": f"{meta['width']}x{meta['height']}",
            "output_res": f"{target_width}x{target_height}",
            "fps": native_fps,
            "cinema_grade": cinema_grade,
            "duration_sec": elapsed,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _tiled_forward(model, x, *, scale: int = 4, tile: int = 256, pad: int = 16):
    import torch

    b, c, h, w = x.shape
    if h <= tile and w <= tile:
        return model(x)

    out = torch.zeros((b, c, h * scale, w * scale), dtype=x.dtype, device=x.device)
    for y in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1 = min(y + tile, h)
            x1 = min(x0 + tile, w)
            in_y0 = max(y - pad, 0)
            in_y1 = min(y1 + pad, h)
            in_x0 = max(x0 - pad, 0)
            in_x1 = min(x1 + pad, w)

            patch = x[:, :, in_y0:in_y1, in_x0:in_x1]
            pred = model(patch)

            crop_y0 = (y - in_y0) * scale
            crop_y1 = crop_y0 + (y1 - y) * scale
            crop_x0 = (x0 - in_x0) * scale
            crop_x1 = crop_x0 + (x1 - x0) * scale

            out[:, :, y * scale : y1 * scale, x0 * scale : x1 * scale] = pred[:, :, crop_y0:crop_y1, crop_x0:crop_x1]
    return out
