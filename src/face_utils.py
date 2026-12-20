"""Multi-person DWPose WholeBody face detection (ModelScope ONNX), 5-pt alignment helpers, VLM face-audit strips, and SDXL Face Detailer."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from src.comfy_workflows import build_sdxl_keyframe_workflow
from src.img_io import imread_unicode, imwrite_unicode
from src.model_downloader import resolve_model_path
from src.paths import ensure_within_project

# Official FFHQ 512x512 5-point reference landmarks (matches CodeFormer / GFPGAN / facexlib exactly)
FFHQ_512_TEMPLATE = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


def _landmarks68_to_5pt(pts68: np.ndarray) -> np.ndarray:
    """Convert iBUG 68-point facial landmarks to canonical 5-point (left_eye, right_eye, nose, l_mouth, r_mouth)."""
    left_eye = pts68[36:42].mean(axis=0)
    right_eye = pts68[42:48].mean(axis=0)
    nose_tip = pts68[30]
    left_mouth = pts68[48]
    right_mouth = pts68[54]
    return np.stack([left_eye, right_eye, nose_tip, left_mouth, right_mouth], axis=0).astype(np.float32)


class MultiFaceDetector:
    """Reusable ModelScope DWPose WholeBody ONNX multi-person face detector (zero HF / zero external downloads)."""

    def __init__(self) -> None:
        import onnxruntime as ort

        det_model = resolve_model_path("dwpose_yolox_l_onnx", require_exists=True)
        pose_model = resolve_model_path("dwpose_ucoco_384_onnx", require_exists=True)
        self.det_sess = ort.InferenceSession(str(det_model), providers=["CPUExecutionProvider"])
        self.pose_sess = ort.InferenceSession(str(pose_model), providers=["CPUExecutionProvider"])
        self.det_in = self.det_sess.get_inputs()[0].name
        self.pose_in = self.pose_sess.get_inputs()[0].name

        grids, expanded_strides = [], []
        for stride in (8, 16, 32):
            gh, gw = 640 // stride, 640 // stride
            xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
            grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(grid)
            expanded_strides.append(np.full((1, grid.shape[1], 1), stride))
        self.grids_cat = np.concatenate(grids, 1)[0]
        self.strides_cat = np.concatenate(expanded_strides, 1)[0]
        self.mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def detect(
        self,
        frame_bgr: np.ndarray,
        *,
        person_score_thresh: float = 0.30,
        min_face_px: int = 24,
        max_faces: int = 4,
    ) -> list[dict[str, Any]]:
        """Detect all visible faces sorted left-to-right. Each dict has bbox, pts68, pts5, conf, height_ratio."""
        h, w = frame_bgr.shape[:2]
        r = min(640.0 / h, 640.0 / w)
        resized = cv2.resize(frame_bgr, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        inp = padded.transpose(2, 0, 1)[None, ...].astype(np.float32)

        det_out = self.det_sess.run(None, {self.det_in: inp})[0][0]
        scores = det_out[:, 4] * det_out[:, 5]
        mask = scores >= person_score_thresh
        if not np.any(mask):
            return []

        cand = det_out[mask]
        cand_scores = scores[mask]
        cand_grids = self.grids_cat[mask]
        cand_strides = self.strides_cat[mask]

        bxy = (cand[:, :2] + cand_grids) * cand_strides / r
        bwh = np.exp(cand[:, 2:4]) * cand_strides / r
        pboxes = np.stack(
            [
                np.clip(bxy[:, 0] - bwh[:, 0] * 0.55, 0.0, float(w)),
                np.clip(bxy[:, 1] - bwh[:, 1] * 0.55, 0.0, float(h)),
                np.clip(bxy[:, 0] + bwh[:, 0] * 0.55, 0.0, float(w)),
                np.clip(bxy[:, 1] + bwh[:, 1] * 0.55, 0.0, float(h)),
            ],
            axis=1,
        )
        keep = _nms_boxes(pboxes, cand_scores, iou_thresh=0.45)[: max_faces + 2]

        faces: list[dict[str, Any]] = []
        for idx in keep:
            x1, y1, x2, y2 = [float(v) for v in pboxes[idx]]
            crop_w, crop_h = max(16.0, x2 - x1), max(16.0, y2 - y1)
            scale = min(288.0 / crop_w, 384.0 / crop_h)
            nw, nh = max(1, int(round(crop_w * scale))), max(1, int(round(crop_h * scale)))
            pad_x, pad_y = (288 - nw) // 2, (384 - nh) // 2
            crop = frame_bgr[int(y1) : int(y2), int(x1) : int(x2)]
            if crop.size == 0:
                continue
            pose_canvas = np.zeros((384, 288, 3), dtype=np.uint8)
            pose_canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(crop, (nw, nh))
            rgb = cv2.cvtColor(pose_canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
            pinp = ((rgb - self.mean) / self.std).transpose(2, 0, 1)[None, ...]

            simcc_x, simcc_y = self.pose_sess.run(None, {self.pose_in: pinp})
            xl = np.argmax(simcc_x[0], axis=-1) / 2.0
            yl = np.argmax(simcc_y[0], axis=-1) / 2.0
            cf = np.minimum(np.max(simcc_x[0], axis=-1), np.max(simcc_y[0], axis=-1))

            if len(cf) < 91:
                continue
            face_cf = cf[23:91]
            valid = face_cf > 0.22
            if int(valid.sum()) < 34:
                continue

            fx = (xl[23:91] - pad_x) / max(scale, 1e-5) + x1
            fy = (yl[23:91] - pad_y) / max(scale, 1e-5) + y1
            pts68 = np.stack([fx, fy], axis=1).astype(np.float32)

            v_fx, v_fy = fx[valid], fy[valid]
            fx0, fx1 = float(v_fx.min()), float(v_fx.max())
            fy0, fy1 = float(v_fy.min()), float(v_fy.max())
            fw_b, fh_b = fx1 - fx0, fy1 - fy0
            if max(fw_b, fh_b) < min_face_px:
                continue

            # Reject pure back-of-head (eyes & mouth all low confidence)
            eye_mouth_cf = float(np.concatenate([face_cf[36:48], face_cf[48:68]]).mean())
            if eye_mouth_cf < 0.24:
                continue

            bx0 = max(0, int(round(fx0 - fw_b * 0.15)))
            bx1 = min(w, int(round(fx1 + fw_b * 0.15)))
            by0 = max(0, int(round(fy0 - fh_b * 0.28)))
            by1 = min(h, int(round(fy1 + fh_b * 0.14)))
            faces.append(
                {
                    "bbox": (bx0, by0, bx1, by1),
                    "pts68": pts68,
                    "pts5": _landmarks68_to_5pt(pts68),
                    "conf": round(float(face_cf[valid].mean()), 3),
                    "person_score": round(float(cand_scores[idx]), 3),
                    "face_px": int(round(max(fw_b, fh_b))),
                    "height_ratio": round(fh_b / max(h, 1), 3),
                }
            )

        # Deduplicate overlapping face boxes (IoU > 0.4)
        if len(faces) > 1:
            fboxes = np.array([f["bbox"] for f in faces], dtype=np.float32)
            fscores = np.array([f["conf"] for f in faces], dtype=np.float32)
            keep_f = _nms_boxes(fboxes, fscores, iou_thresh=0.4)
            faces = [faces[i] for i in keep_f]

        faces.sort(key=lambda f: f["bbox"][0])
        return faces[:max_faces]


def build_face_audit_strip(
    image_paths: list[Path],
    out_strip_path: Path,
    *,
    detector: Optional[MultiFaceDetector] = None,
    tile_size: int = 256,
) -> Optional[Path]:
    """Crop and magnify all detected faces across 1..N frames into a crisp horizontal strip for VLM dual-audit."""
    det = detector or MultiFaceDetector()
    tiles: list[np.ndarray] = []
    for f_idx, img_p in enumerate(image_paths):
        bgr = imread_unicode(img_p, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        faces = det.detect(bgr, min_face_px=20, max_faces=3)
        for p_idx, f in enumerate(faces):
            x0, y0, x1, y1 = f["bbox"]
            bw, bh = x1 - x0, y1 - y0
            pad = int(round(max(bw, bh) * 0.35))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            half = max(bw, bh) // 2 + pad
            sx0, sy0 = max(0, cx - half), max(0, cy - half)
            sx1, sy1 = min(w, cx + half), min(h, cy + half)
            crop = bgr[sy0:sy1, sx0:sx1]
            if crop.size == 0:
                continue
            tile = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_LANCZOS4)
            cv2.putText(
                tile,
                f"F{f_idx+1}-P{p_idx+1} ({f['face_px']}px)",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            tiles.append(tile)
    if not tiles:
        return None
    strip = np.concatenate(tiles[:6], axis=1)
    dest = ensure_within_project(out_strip_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(dest, strip)
    return dest


def _match_lab_inside_mask(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask_01: np.ndarray) -> np.ndarray:
    s_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = mask_01 > 0.25
    if int(sel.sum()) < 32:
        sel = np.ones(mask_01.shape, dtype=bool)
    for c in range(3):
        sv, rv = s_lab[:, :, c][sel], r_lab[:, :, c][sel]
        sm, ss = float(sv.mean()), max(float(sv.std()), 1.0)
        rm, rs = float(rv.mean()), max(float(rv.std()), 1.0)
        scale = min(1.15, max(0.85, rs / ss))
        s_lab[:, :, c] = (s_lab[:, :, c] - sm) * scale + rm
    return cv2.cvtColor(np.clip(s_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _match_faces_to_characters(
    faces: list[dict[str, Any]],
    cids: list[str],
    positive_prompt: str,
) -> list[Optional[str]]:
    """Assign each left-to-right detected face to a character_id (or None if ambiguous)."""
    if not faces:
        return []
    if len(cids) == 1 and len(faces) == 1:
        return [cids[0]]
    if len(cids) == 1:
        # Pick largest face for the single expected character
        largest = max(range(len(faces)), key=lambda i: faces[i]["face_px"])
        return [cids[0] if i == largest else None for i in range(len(faces))]
    if len(cids) >= 2 and len(faces) >= 2:
        low = positive_prompt.lower()
        # Check explicit left/right mentions or prompt mention order
        pos_map = []
        for cid in cids[:2]:
            token = cid.replace("char_", "")
            idx = low.find(token)
            pos_map.append((idx if idx >= 0 else 999999, cid))
        pos_map.sort(key=lambda t: t[0])
        ordered = [t[1] for t in pos_map]
        out: list[Optional[str]] = []
        for i in range(len(faces)):
            out.append(ordered[i] if i < len(ordered) else None)
        return out
    return [None for _ in faces]


def run_sdxl_face_detailer(
    *,
    client: Any,
    keyframe_path: Path,
    shot: dict[str, Any],
    characters: dict[str, dict[str, Any]],
    uploaded_refs: dict[str, dict[str, str]],
    ckpt_name: str,
    ckpt_cfg: float,
    ckpt_sampler: str,
    work_dir: Path,
    seed: int,
    detector: Optional[MultiFaceDetector] = None,
    max_face_ratio_to_detail: float = 0.42,
    denoise: float = 0.36,
) -> dict[str, Any]:
    """SDXL Face Detailer: crop each small/medium face -> upscale 768x768 -> low-denoise RealVisXL refine -> blend back.

    Fixes small/distant/two-person SDXL keyframe facial distortion before Wan2.2 I2V ever runs.
    """
    src = ensure_within_project(keyframe_path, allow_nonexistent=False)
    bgr = imread_unicode(src, cv2.IMREAD_COLOR)
    if bgr is None:
        return {"ok": False, "refined_faces": 0, "reason": "unreadable_image"}

    h, w = bgr.shape[:2]
    det = detector or MultiFaceDetector()
    faces = det.detect(bgr, min_face_px=24, max_faces=3)
    if not faces:
        return {"ok": True, "refined_faces": 0, "reason": "no_faces_detected"}

    cids = shot.get("character_ids", [])
    assigned_cids = _match_faces_to_characters(faces, cids, str(shot.get("positive_prompt", "")))

    out_bgr = bgr.copy()
    refined = 0
    tmp_dir = ensure_within_project(work_dir / "_face_detailer")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        for f_idx, (face, cid) in enumerate(zip(faces, assigned_cids)):
            # Skip giant closeups that are already high-res unless multi-person shot
            if len(faces) == 1 and face["height_ratio"] > max_face_ratio_to_detail:
                continue

            x0, y0, x1, y1 = face["bbox"]
            bw, bh = x1 - x0, y1 - y0
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            # Generous square context (2.3x face size) so hair, neck, and lighting stay consistent
            half = max(int(round(max(bw, bh) * 1.15)), 72)
            sx0 = max(0, cx - half)
            sy0 = max(0, cy - half)
            sx1 = min(w, cx + half)
            sy1 = min(h, cy + half)
            cw, ch = sx1 - sx0, sy1 - sy0
            if cw < 48 or ch < 48:
                continue

            crop = out_bgr[sy0:sy1, sx0:sx1]
            crop_768 = cv2.resize(crop, (768, 768), interpolation=cv2.INTER_LANCZOS4)
            crop_in_path = tmp_dir / f"in_f{f_idx}.png"
            imwrite_unicode(crop_in_path, crop_768)
            up_crop = client.upload_image(crop_in_path, overwrite=True, upload_name=f"fd_{src.stem}_f{f_idx}.png")

            loras = []
            ipa_face = None
            char_desc = "photorealistic cinematic portrait face, sharp symmetric natural eyes, realistic pupils, natural skin texture, film still"
            if cid and cid in characters:
                cm = characters[cid]
                trigger = cm.get("trigger_word", "")
                # Gentle LoRA + light Face IP-Adapter preserves exact actor identity without overcooking
                loras.append({"comfy_name": cm["lora"]["comfy_name"], "strength": 0.40 if len(faces) == 1 else 0.30})
                if len(faces) == 1:
                    ipa_face = uploaded_refs.get(cid, {}).get("face_crop")
                char_desc = f"{trigger}, {char_desc}"

            neg_fd = (
                "distorted face, asymmetrical eyes, crossed eyes, lazy eye, deformed pupils, blurry eyes, "
                "warped mouth, ugly teeth, uncanny, waxy plastic skin, cgi, 3d render, cartoon, lowres"
            )
            wf = build_sdxl_keyframe_workflow(
                positive_prompt=char_desc,
                negative_prompt=neg_fd,
                width=768,
                height=768,
                steps=20,
                cfg=min(ckpt_cfg, 5.0),
                seed=seed + 131 * (f_idx + 1),
                sampler_name=ckpt_sampler,
                checkpoint_name=ckpt_name,
                loras=loras,
                ipadapter_image=None,
                ipadapter_weight=0.0,
                ipadapter_face_image=ipa_face,
                ipadapter_face_weight=0.32 if ipa_face else 0.0,
                init_image=up_crop,
                denoise=denoise,
                filename_prefix=f"fd_{src.stem}_f{f_idx}",
            )
            res = client.run_workflow(wf, tmp_dir / f"out_f{f_idx}", timeout_sec=180)
            pngs = [Path(p) for p in res["saved_files"] if p.lower().endswith(".png")]
            if not pngs:
                continue

            gen_768 = imread_unicode(pngs[0], cv2.IMREAD_COLOR)
            if gen_768 is None:
                continue
            gen_back = cv2.resize(gen_768, (cw, ch), interpolation=cv2.INTER_AREA)

            # Soft oval mask centered on the actual face inside the context crop
            mask = np.zeros((ch, cw), dtype=np.float32)
            fx_rel = ((x0 + x1) * 0.5) - sx0
            fy_rel = ((y0 + y1) * 0.5) - sy0
            ax_x = max(12, int(round(bw * 0.62)))
            ax_y = max(12, int(round(bh * 0.65)))
            cv2.ellipse(mask, (int(round(fx_rel)), int(round(fy_rel))), (ax_x, ax_y), 0, 0, 360, 1.0, -1)
            ksize = max(15, (min(cw, ch) // 5) | 1)
            mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)
            mask = np.clip(mask, 0.0, 1.0)

            gen_matched = _match_lab_inside_mask(gen_back, crop, mask)
            m3 = mask[..., None]
            blended = crop.astype(np.float32) * (1.0 - m3) + gen_matched.astype(np.float32) * m3
            out_bgr[sy0:sy1, sx0:sx1] = np.clip(blended, 0, 255).astype(np.uint8)
            refined += 1

        if refined > 0:
            imwrite_unicode(src, out_bgr)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {"ok": True, "refined_faces": refined, "total_faces_detected": len(faces)}
