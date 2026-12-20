"""Pure-PyTorch MuseTalk 1.5 lip-sync worker running inside envs/audio (100% ModelScope weights, zero mmcv build).

Uses:
- AI-ModelScope/MuseTalk (musetalkV15/unet.pth + musetalk.json)
- stabilityai/sd-vae-ft-mse (AutoencoderKL)
- openai-mirror/whisper-tiny (WhisperModel + AutoFeatureExtractor)
- ModelScope DWPose WholeBody ONNX (yolox_l + dw-ll_ucoco_384) -> 68-point facial landmarks for exact MuseTalk 1.5 crop & jawline blending.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.env_isolation import configure_project_env
from src.ffmpeg_utils import images_to_mp4, probe_media, run_ffmpeg
from src.img_io import imread_unicode, imwrite_unicode
from src.paths import ensure_within_project, get_project_root


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 384, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


def _extract_whisper_chunks(
    wav_path: Path,
    whisper_dir: Path,
    num_frames: int,
    fps: float,
    device: torch.device,
    dtype: torch.dtype,
    speech_start_sec: float = 0.0,
) -> tuple[list[torch.Tensor], float]:
    import soundfile as sf
    from transformers import AutoFeatureExtractor, WhisperModel

    # Resample audio to 16kHz mono via ffmpeg
    tmp_16k = wav_path.with_name(wav_path.stem + "_16k.wav")
    run_ffmpeg(["-i", str(wav_path), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp_16k)])
    audio, sr = sf.read(str(tmp_16k), dtype="float32")
    tmp_16k.unlink(missing_ok=True)
    audio_dur = len(audio) / 16000.0

    fe = AutoFeatureExtractor.from_pretrained(str(whisper_dir), local_files_only=True)
    whisper = WhisperModel.from_pretrained(str(whisper_dir), local_files_only=True).to(device=device, dtype=dtype).eval()

    inputs = fe(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
    with torch.no_grad():
        enc_out = whisper.encoder(inputs, output_hidden_states=True)
        hidden_layers = enc_out.hidden_states  # 5 layers of (1, T, 384)
        stacked = torch.stack(hidden_layers, dim=2).squeeze(0)  # (T, 5, 384)

    del whisper
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Trim to actual audio duration and zero-pad boundaries (matches official MuseTalk audio_processor)
    actual_len = max(1, min(int(stacked.shape[0]), int(math.ceil(audio_dur * 50.0))))
    stacked = stacked[:actual_len]
    pad = torch.zeros((10, stacked.shape[1], stacked.shape[2]), device=stacked.device, dtype=stacked.dtype)
    padded = torch.cat([pad, stacked, pad], dim=0)
    max_start = padded.shape[0] - 10

    chunks: list[torch.Tensor] = []
    for f_idx in range(num_frames):
        t_audio = (f_idx / max(fps, 1.0)) - speech_start_sec
        center = int(round(t_audio * 50.0)) + 10
        start = max(0, min(max_start, center - 4))
        win = padded[start : start + 10].reshape(-1, 384)  # (50, 384)
        chunks.append(win)
    return chunks, audio_dur


def _detect_speaker_faces_dwpose(
    frames: list[np.ndarray],
) -> tuple[list[tuple[int, int, int, int] | None], list[np.ndarray | None]]:
    """Detect primary speaker exact 68-pt MuseTalk face bounding boxes & facial landmarks via ModelScope DWPose WholeBody ONNX."""
    import onnxruntime as ort
    from src.model_downloader import resolve_model_path

    det_model = resolve_model_path("dwpose_yolox_l_onnx", require_exists=True)
    pose_model = resolve_model_path("dwpose_ucoco_384_onnx", require_exists=True)
    det_sess = ort.InferenceSession(str(det_model), providers=["CPUExecutionProvider"])
    pose_sess = ort.InferenceSession(str(pose_model), providers=["CPUExecutionProvider"])
    det_in_name = det_sess.get_inputs()[0].name
    pose_in_name = pose_sess.get_inputs()[0].name

    # Precompute YOLOX grids once
    grids, expanded_strides = [], []
    for stride in (8, 16, 32):
        gh, gw = 640 // stride, 640 // stride
        xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((1, grid.shape[1], 1), stride))
    grids_cat = np.concatenate(grids, 1)[0]
    strides_cat = np.concatenate(expanded_strides, 1)[0]
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    boxes: list[tuple[int, int, int, int] | None] = []
    landmarks_list: list[np.ndarray | None] = []
    for frame_bgr in frames:
        h, w = frame_bgr.shape[:2]
        r = min(640.0 / h, 640.0 / w)
        resized = cv2.resize(frame_bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        inp = padded.transpose(2, 0, 1)[None, ...].astype(np.float32)

        det_out = det_sess.run(None, {det_in_name: inp})[0][0]
        scores = det_out[:, 4] * det_out[:, 5]
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) < 0.35:
            boxes.append(None)
            landmarks_list.append(None)
            continue

        bxy = (det_out[best_idx, :2] + grids_cat[best_idx]) * strides_cat[best_idx] / r
        bwh = np.exp(det_out[best_idx, 2:4]) * strides_cat[best_idx] / r
        x1 = max(0.0, float(bxy[0] - bwh[0] * 0.6))
        y1 = max(0.0, float(bxy[1] - bwh[1] * 0.6))
        x2 = min(float(w), float(bxy[0] + bwh[0] * 0.6))
        y2 = min(float(h), float(bxy[1] + bwh[1] * 0.6))

        crop_w, crop_h = max(16.0, x2 - x1), max(16.0, y2 - y1)
        scale = min(288.0 / crop_w, 384.0 / crop_h)
        nw, nh = max(1, int(round(crop_w * scale))), max(1, int(round(crop_h * scale)))
        pad_x, pad_y = (288 - nw) // 2, (384 - nh) // 2
        crop = frame_bgr[int(y1) : int(y2), int(x1) : int(x2)]
        pose_canvas = np.zeros((384, 288, 3), dtype=np.uint8)
        pose_canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(crop, (nw, nh))
        rgb = cv2.cvtColor(pose_canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        pinp = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]

        simcc_x, simcc_y = pose_sess.run(None, {pose_in_name: pinp})
        xl = np.argmax(simcc_x[0], axis=-1) / 2.0
        yl = np.argmax(simcc_y[0], axis=-1) / 2.0
        cf = np.minimum(np.max(simcc_x[0], axis=-1), np.max(simcc_y[0], axis=-1))

        # COCO-WholeBody indices 23..90 are exact 68-point iBUG facial landmarks:
        # 0..16 jawline, 17..26 eyebrows, 27..35 nose, 36..47 eyes, 48..67 mouth
        if len(cf) >= 91:
            face_cf = cf[23:91]
            valid_mask = face_cf > 0.25
            if int(valid_mask.sum()) >= 40:
                fx = (xl[23:91] - pad_x) / max(scale, 1e-5) + x1
                fy = (yl[23:91] - pad_y) / max(scale, 1e-5) + y1
                pts68 = np.stack([fx, fy], axis=1).astype(np.float32)
                v_fx = fx[valid_mask]
                v_fy = fy[valid_mask]
                fx0, fx1 = float(v_fx.min()), float(v_fx.max())
                fy0, fy1 = float(v_fy.min()), float(v_fy.max())
                fw_box, fh_box = max(24.0, fx1 - fx0), max(24.0, fy1 - fy0)
                # Exact MuseTalk 1.5 68-pt face crop: aligns subnasale (pt 33) at ~0.52-0.54 so y=128 mask cuts across nose tip
                bx0 = max(0, int(round(fx0 - fw_box * 0.08)))
                bx1 = min(w, int(round(fx1 + fw_box * 0.08)))
                by0 = max(0, int(round(fy0 - fh_box * 0.15)))
                by1 = min(h, int(round(fy1 + fh_box * 0.08)))
                if bx1 - bx0 >= 40 and by1 - by0 >= 40:
                    boxes.append((bx0, by0, bx1, by1))
                    landmarks_list.append(pts68)
                    continue

        boxes.append(None)
        landmarks_list.append(None)
    return boxes, landmarks_list


def _smooth_boxes_and_landmarks(
    filled_boxes: list[tuple[int, int, int, int]],
    filled_lms: list[np.ndarray],
    frame_w: int,
    frame_h: int,
    radius: int = 3,
) -> tuple[list[tuple[int, int, int, int]], list[np.ndarray]]:
    """Bidirectional moving-average smoothing of face boxes & 68-pt landmarks to eliminate jitter."""
    arr = np.array(filled_boxes, dtype=np.float32)
    lm_arr = np.stack(filled_lms, axis=0).astype(np.float32)
    n = len(arr)
    smoothed_boxes: list[tuple[int, int, int, int]] = []
    smoothed_lms: list[np.ndarray] = []
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        avg = arr[lo:hi].mean(axis=0)
        x0 = max(0, min(frame_w - 32, int(round(avg[0]))))
        y0 = max(0, min(frame_h - 32, int(round(avg[1]))))
        x1 = max(x0 + 32, min(frame_w, int(round(avg[2]))))
        y1 = max(y0 + 32, min(frame_h, int(round(avg[3]))))
        smoothed_boxes.append((x0, y0, x1, y1))
        smoothed_lms.append(lm_arr[lo:hi].mean(axis=0))
    return smoothed_boxes, smoothed_lms


def _match_lab_color(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask_01: np.ndarray) -> np.ndarray:
    """Match LAB channel mean/std of MuseTalk lower face strictly inside the skin mask to prevent tone shifts."""
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = mask_01 > 0.25
    if int(sel.sum()) < 32:
        sel = np.ones(mask_01.shape, dtype=bool)
    for c in range(3):
        s_vals = s_lab[:, :, c][sel]
        r_vals = r_lab[:, :, c][sel]
        s_m, s_s = float(s_vals.mean()), max(float(s_vals.std()), 1.0)
        r_m, r_s = float(r_vals.mean()), max(float(r_vals.std()), 1.0)
        scale = min(1.15, max(0.85, r_s / s_s))
        s_lab[:, :, c] = (s_lab[:, :, c] - s_m) * scale + r_m
    return cv2.cvtColor(np.clip(s_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _blend_lower_face(
    orig_bgr: np.ndarray,
    gen_crop_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    pts68: np.ndarray | None = None,
    temporal_alpha: float = 1.0,
) -> np.ndarray:
    if temporal_alpha <= 0.001:
        return orig_bgr
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bw <= 8 or bh <= 8:
        return orig_bgr
    roi_u8 = orig_bgr[y0:y1, x0:x1]
    resized = cv2.resize(gen_crop_bgr, (bw, bh), interpolation=cv2.INTER_LANCZOS4)

    # Construct an exact lower-face jawline+mouth mask so upper face (eyes/nose bridge) & clothes/background stay untouched
    mask = np.zeros((bh, bw), dtype=np.float32)
    if pts68 is not None and pts68.shape == (68, 2):
        # Lower jaw contour (points 3..13) + subnasale/nose-wings line (35, 33, 31) in ROI coordinates
        poly_idx = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 35, 33, 31]
        poly = pts68[poly_idx].copy()
        poly[:, 0] -= float(x0)
        poly[:, 1] -= float(y0)
        # Slightly expand chin bottom (+4% bh) for open mouth movement while keeping upper boundary below nose tip
        poly[3:8, 1] += bh * 0.04
        poly_i = np.round(poly).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(poly_i), 1.0)
        # Erode slightly inside jawline to stay strictly on skin, never bleeding into collar/background
        erode_k = max(3, (min(bw, bh) // 28) | 1)
        mask = cv2.erode(mask, np.ones((erode_k, erode_k), np.uint8), iterations=1)
    else:
        cv2.ellipse(
            mask,
            center=(bw // 2, int(bh * 0.74)),
            axes=(int(bw * 0.34), int(bh * 0.21)),
            angle=0,
            startAngle=0,
            endAngle=360,
            color=1.0,
            thickness=-1,
        )

    # Hard-zero above nose tip (top 50%) so eyes & nose bridge are 100% original pixels
    mask[: int(bh * 0.50), :] = 0.0
    resized = _match_lab_color(resized, roi_u8, mask)

    ksize = max(7, (min(bw, bh) // 14) | 1)
    mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)
    mask = np.clip(mask, 0.0, 1.0) * float(temporal_alpha)
    mask_3 = mask[..., None]

    out = orig_bgr.copy()
    blended = roi_u8.astype(np.float32) * (1.0 - mask_3) + resized.astype(np.float32) * mask_3
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def main() -> int:
    if len(sys.argv) < 6:
        print("Usage: python -m src.lipsync_worker <video.mp4> <audio.wav> <out.mp4> <unet.pth> <musetalk.json> [speech_start_sec] [speech_end_sec]", file=sys.stderr)
        return 2

    configure_project_env(policy="runtime")
    import os

    root = get_project_root()
    src_v = ensure_within_project(sys.argv[1], allow_nonexistent=False)
    src_a = ensure_within_project(sys.argv[2], allow_nonexistent=False)
    dst_v = ensure_within_project(sys.argv[3])
    ext_m = (os.environ.get("NTV_MODELS_DIR") or "").strip()
    unet_path = Path(sys.argv[4]).resolve() if ext_m else ensure_within_project(sys.argv[4], allow_nonexistent=False)
    cfg_path = Path(sys.argv[5]).resolve() if ext_m else ensure_within_project(sys.argv[5], allow_nonexistent=False)
    speech_start_sec = float(sys.argv[6]) if len(sys.argv) >= 7 else 0.0
    speech_end_arg = float(sys.argv[7]) if len(sys.argv) >= 8 else -1.0

    models_base = Path(ext_m).resolve() if (ext_m and Path(ext_m).is_dir()) else (root / "models")
    vae_dir = models_base / "musetalk" / "sd-vae-ft-mse"
    whisper_dir = models_base / "musetalk" / "whisper-tiny"
    if not ext_m:
        vae_dir = ensure_within_project(vae_dir, allow_nonexistent=False)
        whisper_dir = ensure_within_project(whisper_dir, allow_nonexistent=False)

    meta = probe_media(src_v)
    fps = meta["fps"] or 24.0

    in_dir = ensure_within_project(dst_v.parent / f"_ls_in_{dst_v.stem}")
    in_dir.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(["-i", str(src_v), "-q:v", "2", str(in_dir / "f_%05d.png")])
    frames = [imread_unicode(p, cv2.IMREAD_COLOR) for p in sorted(in_dir.glob("f_*.png"))]
    frames = [f for f in frames if f is not None]
    shutil.rmtree(in_dir, ignore_errors=True)
    if not frames:
        print(json.dumps({"ok": False, "error": "No frames decoded"}))
        return 1

    fh, fw = frames[0].shape[:2]

    # Detect exact 68-pt speaker faces across frames via ModelScope DWPose WholeBody ONNX + temporal smoothing
    boxes, lms_list = _detect_speaker_faces_dwpose(frames)
    valid_pairs = [(b, lm) for b, lm in zip(boxes, lms_list) if b is not None and lm is not None]
    if len(valid_pairs) < max(3, len(frames) // 5):
        shutil.copy2(src_v, dst_v)
        print(json.dumps({"ok": True, "applied": False, "reason": "no_clear_frontal_speaker_face_detected", "output": str(dst_v)}))
        return 0

    last_box, last_lm = valid_pairs[0]
    filled_boxes: list[tuple[int, int, int, int]] = []
    filled_lms: list[np.ndarray] = []
    for b, lm in zip(boxes, lms_list):
        if b is not None and lm is not None:
            last_box, last_lm = b, lm
        filled_boxes.append(last_box)
        filled_lms.append(last_lm)
    smoothed_boxes, smoothed_lms = _smooth_boxes_and_landmarks(filled_boxes, filled_lms, fw, fh, radius=3)

    from diffusers import AutoencoderKL, UNet2DConditionModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    audio_chunks, audio_dur = _extract_whisper_chunks(
        src_a, whisper_dir, len(frames), fps, device, dtype, speech_start_sec=speech_start_sec
    )
    speech_end_sec = speech_end_arg if speech_end_arg > speech_start_sec else (speech_start_sec + audio_dur)
    ramp_sec = 0.12

    vae = AutoencoderKL.from_pretrained(str(vae_dir), local_files_only=True, torch_dtype=dtype).to(device).eval()
    unet_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    unet = UNet2DConditionModel(**unet_cfg)
    state_dict = torch.load(str(unet_path), map_location="cpu", weights_only=True)
    unet.load_state_dict(state_dict, strict=True)
    unet = unet.to(device=device, dtype=dtype).eval()
    pe = PositionalEncoding(d_model=384).to(device=device, dtype=dtype)
    timesteps = torch.tensor([0], device=device, dtype=torch.long)

    work_dir = ensure_within_project(dst_v.parent / f"_ls_{dst_v.stem}")
    work_dir.mkdir(parents=True, exist_ok=True)
    active_frames_synced = 0
    try:
        with torch.no_grad():
            for idx, (fr, box, pts68, a_feat) in enumerate(zip(frames, smoothed_boxes, smoothed_lms, audio_chunks)):
                t_sec = idx / max(fps, 1.0)
                # Compute smooth temporal blend alpha: 0 outside speech window, ramp over 0.12s edges
                if t_sec < speech_start_sec - ramp_sec or t_sec > speech_end_sec + ramp_sec:
                    imwrite_unicode(work_dir / f"f_{idx:05d}.png", fr)
                    continue
                if t_sec < speech_start_sec:
                    t_alpha = max(0.0, (t_sec - (speech_start_sec - ramp_sec)) / ramp_sec)
                elif t_sec > speech_end_sec:
                    t_alpha = max(0.0, ((speech_end_sec + ramp_sec) - t_sec) / ramp_sec)
                else:
                    t_alpha = 1.0

                x0, y0, x1, y1 = box
                crop = cv2.resize(fr[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                # Official MuseTalk 1.5 preprocessing: zero lower half in [0, 1] BEFORE normalizing to [-1, 1] (-1.0 black!)
                rgb_01 = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                masked_01 = rgb_01.copy()
                masked_01[128:, :, :] = 0.0
                rgb = (rgb_01 - 0.5) / 0.5
                masked_rgb = (masked_01 - 0.5) / 0.5

                t_ref = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
                t_msk = torch.from_numpy(masked_rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)

                lat_ref = vae.encode(t_ref).latent_dist.mode() * vae.config.scaling_factor
                lat_msk = vae.encode(t_msk).latent_dist.mode() * vae.config.scaling_factor
                lat_in = torch.cat([lat_msk, lat_ref], dim=1)

                audio_cond = pe(a_feat.unsqueeze(0).to(device=device, dtype=dtype))
                pred_lat = unet(lat_in, timesteps, encoder_hidden_states=audio_cond).sample
                dec = vae.decode(pred_lat / vae.config.scaling_factor).sample
                dec_img = ((dec.squeeze(0).permute(1, 2, 0).float().clamp(-1, 1) + 1.0) * 127.5).round().cpu().numpy().astype(np.uint8)
                dec_bgr = cv2.cvtColor(dec_img, cv2.COLOR_RGB2BGR)

                blended = _blend_lower_face(fr, dec_bgr, box, pts68=pts68, temporal_alpha=t_alpha)
                imwrite_unicode(work_dir / f"f_{idx:05d}.png", blended)
                active_frames_synced += 1

        images_to_mp4(str(work_dir / "f_%05d.png"), dst_v, fps=fps, crf=18)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        del unet, vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "ok": True,
                "applied": True,
                "engine": "MuseTalk-1.5-PyTorch-68pt-ExactMask",
                "total_frames": len(frames),
                "active_frames_synced": active_frames_synced,
                "speech_window_sec": [round(speech_start_sec, 3), round(speech_end_sec, 3)],
                "faces_detected_frames": len(valid_pairs),
                "output": str(dst_v),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
