"""DWPose ONNX pose extraction (ModelScope weights) & canonical OpenPose skeleton templates for SDXL ControlNet."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from src.img_io import imread_unicode, imwrite_unicode
from src.model_downloader import resolve_model_path
from src.paths import ensure_within_project

# Standard COCO-18 OpenPose limb pairs & colors (BGR)
LIMB_SEQ = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]

LIMB_COLORS = [
    (0, 0, 255), (0, 85, 255), (0, 170, 255), (0, 255, 255), (0, 255, 170), (0, 255, 85),
    (0, 255, 0), (85, 255, 0), (170, 255, 0), (255, 255, 0), (255, 170, 0), (255, 85, 0),
    (255, 0, 0), (255, 0, 85), (255, 0, 170), (255, 0, 255), (170, 0, 255), (85, 0, 255),
]


def draw_openpose_canvas(
    keypoints_norm: dict[int, tuple[float, float]],
    width: int = 768,
    height: int = 768,
) -> np.ndarray:
    """Render clean OpenPose stick figure on black background (COCO-18 normalized coords in [0, 1])."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    stickwidth = max(3, int(min(width, height) / 140))

    for idx, (a, b) in enumerate(LIMB_SEQ):
        if a not in keypoints_norm or b not in keypoints_norm:
            continue
        x1, y1 = keypoints_norm[a][0] * width, keypoints_norm[a][1] * height
        x2, y2 = keypoints_norm[b][0] * width, keypoints_norm[b][1] * height
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        length = math.hypot(x2 - x1, y2 - y1)
        angle = math.degrees(math.atan2(y1 - y2, x1 - x2))
        poly = cv2.ellipse2Poly(
            (int(mx), int(my)), (max(1, int(length / 2)), stickwidth), int(angle), 0, 360, 1
        )
        cv2.fillConvexPoly(canvas, poly, LIMB_COLORS[idx % len(LIMB_COLORS)])

    for kp_idx, (nx, ny) in keypoints_norm.items():
        cx, cy = int(nx * width), int(ny * height)
        cv2.circle(canvas, (cx, cy), stickwidth + 1, LIMB_COLORS[kp_idx % len(LIMB_COLORS)], -1)
    return canvas


# Curated canonical pose templates (normalized COCO-18) for clean dataset diversity
CANONICAL_POSES: dict[str, dict[int, tuple[float, float]]] = {
    "front_standing": {
        0: (0.50, 0.16), 1: (0.50, 0.27),
        2: (0.41, 0.28), 3: (0.37, 0.43), 4: (0.36, 0.57),
        5: (0.59, 0.28), 6: (0.63, 0.43), 7: (0.64, 0.57),
        8: (0.44, 0.54), 9: (0.44, 0.74), 10: (0.44, 0.92),
        11: (0.56, 0.54), 12: (0.56, 0.74), 13: (0.56, 0.92),
        14: (0.47, 0.14), 15: (0.53, 0.14), 16: (0.44, 0.16), 17: (0.56, 0.16),
    },
    "three_quarter_left": {
        0: (0.47, 0.17), 1: (0.50, 0.28),
        2: (0.43, 0.29), 3: (0.40, 0.44), 4: (0.38, 0.57),
        5: (0.58, 0.29), 6: (0.61, 0.44), 7: (0.56, 0.54),
        8: (0.46, 0.55), 9: (0.45, 0.74), 10: (0.44, 0.92),
        11: (0.55, 0.55), 12: (0.57, 0.74), 13: (0.58, 0.92),
        14: (0.45, 0.15), 15: (0.50, 0.15), 17: (0.54, 0.17),
    },
    "three_quarter_right": {
        0: (0.53, 0.17), 1: (0.50, 0.28),
        2: (0.42, 0.29), 3: (0.39, 0.44), 4: (0.44, 0.54),
        5: (0.57, 0.29), 6: (0.60, 0.44), 7: (0.62, 0.57),
        8: (0.45, 0.55), 9: (0.43, 0.74), 10: (0.42, 0.92),
        11: (0.54, 0.55), 12: (0.55, 0.74), 13: (0.56, 0.92),
        14: (0.50, 0.15), 15: (0.55, 0.15), 16: (0.46, 0.17),
    },
    "medium_portrait_front": {
        0: (0.50, 0.26), 1: (0.50, 0.46),
        2: (0.34, 0.48), 3: (0.28, 0.73), 4: (0.27, 0.94),
        5: (0.66, 0.48), 6: (0.72, 0.73), 7: (0.73, 0.94),
        8: (0.40, 0.92), 11: (0.60, 0.92),
        14: (0.45, 0.22), 15: (0.55, 0.22), 16: (0.40, 0.25), 17: (0.60, 0.25),
    },
    "closeup_smiling": {
        0: (0.50, 0.38), 1: (0.50, 0.68),
        2: (0.26, 0.72), 5: (0.74, 0.72),
        14: (0.43, 0.32), 15: (0.57, 0.32), 16: (0.36, 0.37), 17: (0.64, 0.37),
    },
    "seated_looking_side": {
        0: (0.54, 0.22), 1: (0.51, 0.36),
        2: (0.40, 0.38), 3: (0.36, 0.56), 4: (0.44, 0.66),
        5: (0.62, 0.38), 6: (0.66, 0.56), 7: (0.58, 0.67),
        8: (0.45, 0.68), 9: (0.36, 0.84), 10: (0.35, 0.96),
        11: (0.57, 0.68), 12: (0.50, 0.84), 13: (0.49, 0.96),
        14: (0.51, 0.19), 15: (0.57, 0.20), 16: (0.46, 0.22),
    },
    "holding_cup_right": {
        0: (0.50, 0.24), 1: (0.50, 0.42),
        2: (0.36, 0.44), 3: (0.32, 0.64), 4: (0.44, 0.52),  # right hand raised near chest/lips
        5: (0.64, 0.44), 6: (0.68, 0.66), 7: (0.67, 0.85),
        8: (0.42, 0.82), 11: (0.58, 0.82),
        14: (0.46, 0.20), 15: (0.54, 0.20), 16: (0.41, 0.23), 17: (0.59, 0.23),
    },
    "walking_stride": {
        0: (0.48, 0.16), 1: (0.49, 0.27),
        2: (0.42, 0.28), 3: (0.36, 0.42), 4: (0.33, 0.54),
        5: (0.56, 0.28), 6: (0.63, 0.42), 7: (0.68, 0.53),
        8: (0.45, 0.53), 9: (0.40, 0.73), 10: (0.35, 0.92),
        11: (0.54, 0.53), 12: (0.60, 0.72), 13: (0.65, 0.91),
        14: (0.46, 0.14), 15: (0.51, 0.14), 17: (0.55, 0.16),
    },
}


def save_canonical_pose_image(pose_name: str, out_path: Path, width: int = 768, height: int = 768) -> Path:
    dest = ensure_within_project(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    kps = CANONICAL_POSES.get(pose_name, CANONICAL_POSES["front_standing"])
    img = draw_openpose_canvas(kps, width=width, height=height)
    imwrite_unicode(dest, img)
    return dest


def extract_dwpose_from_image(image_path: Path, out_pose_path: Path) -> dict[str, Any]:
    """Run ModelScope DWPose ONNX (yolox_l + dw-ll_ucoco_384) to detect person keypoints and draw OpenPose map."""
    import onnxruntime as ort

    src = ensure_within_project(image_path, allow_nonexistent=False)
    dest = ensure_within_project(out_pose_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    det_model = resolve_model_path("dwpose_yolox_l_onnx", require_exists=True)
    pose_model = resolve_model_path("dwpose_ucoco_384_onnx", require_exists=True)

    img = imread_unicode(src, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {src}")
    h, w = img.shape[:2]

    providers = ["CPUExecutionProvider"]
    det_sess = ort.InferenceSession(str(det_model), providers=providers)
    pose_sess = ort.InferenceSession(str(pose_model), providers=providers)

    # 1. YOLOX-L person bbox detection (640x640 letterbox)
    r = min(640.0 / h, 640.0 / w)
    resized = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
    padded = np.full((640, 640, 3), 114, dtype=np.uint8)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    inp = padded.transpose(2, 0, 1)[None, ...].astype(np.float32)

    det_out = det_sess.run(None, {det_sess.get_inputs()[0].name: inp})[0][0]
    # Decode YOLOX multi-stride grid (8, 16, 32)
    grids, expanded_strides = [], []
    for stride in (8, 16, 32):
        gh, gw = 640 // stride, 640 // stride
        xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((1, grid.shape[1], 1), stride))
    grids_cat = np.concatenate(grids, 1)[0]
    strides_cat = np.concatenate(expanded_strides, 1)[0]

    boxes_xy = (det_out[:, :2] + grids_cat) * strides_cat
    boxes_wh = np.exp(det_out[:, 2:4]) * strides_cat
    scores = det_out[:, 4] * det_out[:, 5]  # class 0 = person

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if best_score >= 0.35:
        cx, cy = boxes_xy[best_idx] / r
        bw, bh = boxes_wh[best_idx] / r
        x1 = max(0.0, cx - bw * 0.6)
        y1 = max(0.0, cy - bh * 0.6)
        x2 = min(float(w), cx + bw * 0.6)
        y2 = min(float(h), cy + bh * 0.6)
    else:
        x1, y1, x2, y2 = 0.0, 0.0, float(w), float(h)

    # 2. DWPose 288x384 SimCC inference
    crop_w, crop_h = max(16.0, x2 - x1), max(16.0, y2 - y1)
    scale_x, scale_y = 288.0 / crop_w, 384.0 / crop_h
    scale = min(scale_x, scale_y)
    nw, nh = int(round(crop_w * scale)), int(round(crop_h * scale))
    pad_x, pad_y = (288 - nw) // 2, (384 - nh) // 2

    crop = img[int(y1) : int(y2), int(x1) : int(x2)]
    crop_res = cv2.resize(crop, (max(1, nw), max(1, nh)), interpolation=cv2.INTER_LINEAR)
    pose_canvas = np.zeros((384, 288, 3), dtype=np.uint8)
    pose_canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = crop_res

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    rgb = cv2.cvtColor(pose_canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
    pinp = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]

    simcc_x, simcc_y = pose_sess.run(None, {pose_sess.get_inputs()[0].name: pinp})
    x_locs = np.argmax(simcc_x[0], axis=-1) / 2.0
    y_locs = np.argmax(simcc_y[0], axis=-1) / 2.0
    conf = np.minimum(np.max(simcc_x[0], axis=-1), np.max(simcc_y[0], axis=-1))

    # Map COCO-17 -> OpenPose-18
    coco_to_op = {
        0: 0, 1: 15, 2: 14, 3: 17, 4: 16,
        5: 5, 6: 2, 7: 6, 8: 3, 9: 7, 10: 4,
        11: 11, 12: 8, 13: 12, 14: 9, 15: 13, 16: 10,
    }
    kps_norm: dict[int, tuple[float, float]] = {}
    for c_idx, op_idx in coco_to_op.items():
        if c_idx < len(conf) and conf[c_idx] > 0.25:
            orig_x = ((x_locs[c_idx] - pad_x) / max(scale, 1e-5) + x1) / w
            orig_y = ((y_locs[c_idx] - pad_y) / max(scale, 1e-5) + y1) / h
            kps_norm[op_idx] = (float(np.clip(orig_x, 0.0, 1.0)), float(np.clip(orig_y, 0.0, 1.0)))

    # Synthesize neck (1) from shoulders (2, 5)
    if 2 in kps_norm and 5 in kps_norm:
        kps_norm[1] = (
            (kps_norm[2][0] + kps_norm[5][0]) / 2.0,
            (kps_norm[2][1] + kps_norm[5][1]) / 2.0,
        )

    out_img = draw_openpose_canvas(kps_norm, width=w, height=h)
    imwrite_unicode(dest, out_img)
    return {
        "ok": len(kps_norm) >= 5,
        "person_score": round(best_score, 3),
        "keypoints_detected": len(kps_norm),
        "pose_path": str(dest),
    }
