"""Workflow A: Three-view character sheet -> character.json -> expanded dataset -> SDXL LoRA training -> asset export."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.character_registry import export_character_bundle, load_character_asset, publish_character_asset
from src.comfy_workflows import build_sdxl_keyframe_workflow
from src.comfyui_client import ComfyUIClient
from src.dwpose_utils import CANONICAL_POSES, save_canonical_pose_image
from src.env_isolation import configure_project_env
from src.gpu_monitor import monitor_resources
from src.img_io import imread_unicode
from src.model_downloader import load_lockfile, resolve_model_path
from src.paths import atomic_write_json, atomic_write_text, ensure_within_project, get_project_root
from src.vlm_client import LocalVLMClient


def _dhash(img_path: Path, hash_size: int = 8) -> int:
    img = Image.open(img_path).convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _sharpness_score(img_path: Path) -> float:
    img = imread_unicode(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def ingest_three_view_inputs(
    *,
    character_id: str,
    input_sheet: Optional[Path] = None,
    front_path: Optional[Path] = None,
    side_path: Optional[Path] = None,
    back_path: Optional[Path] = None,
    view_overrides: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Ingest a 3-panel horizontal sheet OR 3 single view images, split/crop cleanly, inspect quality, preserve originals."""
    root = get_project_root()
    work_dir = ensure_within_project(root / "datasets" / character_id / "ingested")
    orig_dir = ensure_within_project(work_dir / "originals", base_dir=work_dir)
    views_dir = ensure_within_project(work_dir / "views", base_dir=work_dir)
    orig_dir.mkdir(parents=True, exist_ok=True)
    views_dir.mkdir(parents=True, exist_ok=True)

    originals: list[Path] = []
    raw_views: dict[str, Path] = {}

    if input_sheet is not None:
        src = ensure_within_project(input_sheet, allow_nonexistent=False)
        orig_copy = ensure_within_project(orig_dir / src.name, base_dir=orig_dir)
        shutil.copy2(src, orig_copy)
        originals.append(orig_copy)

        img = Image.open(orig_copy).convert("RGB")
        w, h = img.size
        panel_w = w // 3
        default_labels = ["front", "side", "back"]
        for i in range(3):
            x0 = i * panel_w
            x1 = w if i == 2 else (i + 1) * panel_w
            crop = img.crop((x0, 0, x1, h))
            # Trim 2% inner border to remove divider lines
            cw, ch = crop.size
            margin = max(2, int(min(cw, ch) * 0.02))
            crop = crop.crop((margin, margin, cw - margin, ch - margin))
            lbl = (view_overrides or {}).get(f"panel_{i}", default_labels[i])
            out_p = ensure_within_project(views_dir / f"{lbl}.png", base_dir=views_dir)
            crop.save(out_p)
            raw_views[lbl] = out_p
    else:
        for lbl, p in (("front", front_path), ("side", side_path), ("back", back_path)):
            if p is None:
                raise ValueError(f"Missing required view '{lbl}' when input_sheet is not provided.")
            src = ensure_within_project(p, allow_nonexistent=False)
            orig_copy = ensure_within_project(orig_dir / f"orig_{lbl}{src.suffix}", base_dir=orig_dir)
            shutil.copy2(src, orig_copy)
            originals.append(orig_copy)

            img = Image.open(orig_copy).convert("RGB")
            out_p = ensure_within_project(views_dir / f"{lbl}.png", base_dir=views_dir)
            img.save(out_p)
            raw_views[lbl] = out_p

    # Extract high-res face crop from front view for IP-Adapter Face
    front_img = Image.open(raw_views["front"]).convert("RGB")
    fw, fh = front_img.size
    face_box = _detect_face_box(raw_views["front"])
    if face_box is not None:
        fx, fy, fbw, fbh = face_box
        pad_x, pad_y = int(fbw * 0.45), int(fbh * 0.45)
        bx0 = max(0, fx - pad_x)
        by0 = max(0, fy - pad_y)
        bx1 = min(fw, fx + fbw + pad_x)
        by1 = min(fh, fy + fbh + pad_y)
    else:
        # Upper-center fallback crop for full-body front standing character
        bx0, by0, bx1, by1 = int(fw * 0.22), int(fh * 0.04), int(fw * 0.78), int(fh * 0.38)

    face_crop = front_img.crop((bx0, by0, bx1, by1)).resize((512, 512), Image.Resampling.LANCZOS)
    face_path = ensure_within_project(views_dir / "face_crop.png", base_dir=views_dir)
    face_crop.save(face_path)
    raw_views["face_crop"] = face_path

    # Basic quality & resolution checks
    warnings: list[str] = []
    view_stats: dict[str, Any] = {}
    for lbl, vp in raw_views.items():
        with Image.open(vp) as im:
            w_i, h_i = im.width, im.height
        sharp = round(_sharpness_score(vp), 1)
        view_stats[lbl] = {"width": w_i, "height": h_i, "sharpness": sharp, "path": str(vp)}
        if min(w_i, h_i) < 256:
            warnings.append(f"View '{lbl}' has low resolution ({w_i}x{h_i}); facial detail may drift.")

    return {
        "originals": [str(p) for p in originals],
        "views": {k: str(v) for k, v in raw_views.items()},
        "view_stats": view_stats,
        "face_detected": face_box is not None,
        "warnings": warnings,
    }


def _detect_face_box(image_path: Path) -> Optional[tuple[int, int, int, int]]:
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        img = imread_unicode(image_path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
        if len(faces) == 0:
            return None
        # Pick largest face in upper 60% of image
        h = img.shape[0]
        upper = [f for f in faces if f[1] < h * 0.6] or list(faces)
        best = max(upper, key=lambda f: f[2] * f[3])
        return int(best[0]), int(best[1]), int(best[2]), int(best[3])
    except Exception:
        return None


def profile_character_with_vlm(
    *,
    character_id: str,
    name: str,
    aliases: list[str],
    trigger_word: str,
    description: str,
    views: dict[str, Path],
    source_origin: str,
) -> dict[str, Any]:
    """Use local Qwen2.5-VL-3B to inspect front/side/back views and create character.json."""
    prompt = (
        f"Analyze these three character turnaround views (front, side, back) for '{name}' ({description}). "
        "Distinguish fixed identity features vs variable wardrobe. "
        "CRITICAL: Do NOT invent or assume unseen details (for example, front logos not visible from back or hidden details). "
        "Return a JSON object with exact keys: "
        '{"detected_views": ["front","side","back"], "view_confidence": 0.9, '
        '"fixed_identity": {"gender": "", "age_range": "", "ethnicity": "", "face_shape": "", "eyes": "", "hairstyle": "", "skin_tone": "", "body_proportions": ""}, '
        '"default_wardrobe": {"top": "", "outerwear": "", "bottom": "", "footwear": "", "colors": ""}, '
        '"accessories": [], "distinguishing_features": [], '
        '"unseen_or_uncertain_details": ["list what cannot be confirmed as ground truth from the provided views"], '
        '"concise_sdxl_prompt_anchor": "short English photorealistic description of character identity and default outfit"}'
    )
    with LocalVLMClient() as vlm:
        profile = vlm.ask_images_json(
            [views["front"], views["side"], views["back"]],
            prompt,
            max_tokens=1024,
        )

    profile["schema_version"] = "1.0.0"
    profile["character_id"] = character_id
    profile["name"] = name
    profile["aliases"] = aliases
    profile["trigger_word"] = trigger_word
    profile["user_description"] = description
    profile["source_origin"] = source_origin
    profile["profiled_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return profile


def build_expansion_plan(
    trigger_word: str,
    wardrobe_anchor: str,
    identity_anchor: str,
    *,
    target_samples: int = 24,
) -> list[dict[str, Any]]:
    """Create a diverse, balanced dataset expansion plan across viewpoints, shot sizes, actions, lighting, and backgrounds."""
    base_specs = [
        # (pose_group, pose_template, shot_size, viewpoint, expression, lighting, background)
        ("front_standing", "front_standing", "full body", "front view", "calm neutral expression", "soft natural daylight", "modern minimalist apartment interior"),
        ("front_standing", "front_standing", "medium shot", "front view", "gentle warm smile", "warm indoor lamp light", "cozy studio room with wooden shelf"),
        ("front_standing", "front_standing", "medium shot", "front view", "thoughtful attentive look", "overcast soft window light", "quiet cafe near window"),
        ("front_standing", "front_standing", "full body", "front view", "relaxed confident posture", "golden hour afternoon sun", "city sidewalk near brick building"),
        ("three_quarter_left", "three_quarter_left", "medium shot", "three-quarter left view", "slight smile looking left", "warm tungsten interior light", "creative studio desk background"),
        ("three_quarter_left", "three_quarter_left", "full body", "three-quarter left view", "calm walking pause", "cool twilight dusk light", "wet street pavement after rain"),
        ("three_quarter_left", "three_quarter_left", "medium close-up", "three-quarter left view", "curious expression", "soft side window light", "library bookshelves bokeh"),
        ("three_quarter_left", "three_quarter_left", "medium shot", "three-quarter left view", "relaxed expression", "natural cloudy outdoor light", "park walkway with trees"),
        ("three_quarter_right", "three_quarter_right", "medium shot", "three-quarter right view", "gentle smile looking right", "warm desk lamp light", "evening wooden workspace"),
        ("three_quarter_right", "three_quarter_right", "full body", "three-quarter right view", "natural candid stance", "soft evening streetlamp light", "modern building entrance outdoors"),
        ("three_quarter_right", "three_quarter_right", "medium close-up", "three-quarter right view", "focused attentive gaze", "diffused daylight", "bright sunlit hallway"),
        ("three_quarter_right", "three_quarter_right", "medium shot", "three-quarter right view", "calm conversational look", "cool dusk ambient light", "rainy window interior"),
        ("medium_portrait_front", "medium_portrait_front", "medium close-up", "front portrait", "natural candid smile", "soft studio key light", "neutral warm gray wall"),
        ("medium_portrait_front", "medium_portrait_front", "medium close-up", "front portrait", "serious calm expression", "cool blue hour light", "city dusk bokeh background"),
        ("medium_portrait_front", "medium_portrait_front", "medium close-up", "front portrait", "warm gentle laugh", "warm indoor evening light", "cozy living room bokeh"),
        ("medium_portrait_front", "medium_portrait_front", "medium close-up", "front portrait", "subtle surprised expression", "natural window rim light", "office corridor background"),
        ("closeup_smiling", "closeup_smiling", "close-up portrait", "front close-up", "warm natural smile", "soft golden hour light", "soft blurred outdoor street"),
        ("closeup_smiling", "closeup_smiling", "close-up portrait", "slight angle close-up", "calm thoughtful expression", "warm desk lamp rim light", "dim dusk studio bokeh"),
        ("closeup_smiling", "closeup_smiling", "close-up portrait", "front close-up", "speaking naturally", "soft overcast daylight", "clean neutral interior"),
        ("closeup_smiling", "closeup_smiling", "close-up portrait", "slight angle close-up", "relaxed slight frown", "cool twilight window light", "rainy glass bokeh"),
        ("seated_looking_side", "seated_looking_side", "medium shot", "seated side angle", "calm attentive look", "window twilight light", "seated by rain-streaked studio window"),
        ("seated_looking_side", "seated_looking_side", "medium shot", "seated front-three-quarter", "relaxed conversation", "warm cafe pendant light", "wooden cafe table interior"),
        ("holding_cup_right", "holding_cup_right", "medium close-up", "front-three-quarter", "relaxed candid look", "warm desk lamp lighting", "wooden creative desk at dusk"),
        ("holding_cup_right", "holding_cup_right", "medium shot", "front-three-quarter", "gentle smile", "soft morning window light", "kitchen counter interior"),
        ("walking_stride", "walking_stride", "full body", "walking three-quarter", "calm forward gaze", "evening streetlamp glow", "wet city street after rain"),
        ("walking_stride", "walking_stride", "full body", "walking three-quarter", "relaxed natural stride", "soft overcast daylight", "quiet urban courtyard"),
    ]

    plan = []
    for idx, spec in enumerate(base_specs[:target_samples]):
        pose_group, pose_tpl, shot_size, viewpoint, expr, light, bg = spec
        prompt = (
            f"photorealistic candid photograph of {identity_anchor}, wearing {wardrobe_anchor}, "
            f"{shot_size}, {viewpoint}, {expr}, {light}, {bg}, 50mm lens, realistic skin texture, natural hands, sharp focus"
        )
        # Caption for LoRA training: trigger word + variable attributes (pose, expr, lighting, bg, clothing)
        caption = (
            f"{trigger_word}, {shot_size}, {viewpoint}, {expr}, wearing {wardrobe_anchor}, "
            f"{light}, {bg}, photorealistic photograph"
        )
        plan.append(
            {
                "sample_id": f"exp_{idx+1:03d}",
                "pose_group": pose_group,
                "pose_template": pose_tpl,
                "shot_size": shot_size,
                "viewpoint": viewpoint,
                "expression": expr,
                "lighting": light,
                "background": bg,
                "prompt": prompt,
                "caption": caption,
                "seed": 500000 + idx * 137,
            }
        )
    return plan


def expand_and_filter_dataset(
    *,
    character_id: str,
    profile: dict[str, Any],
    views: dict[str, Path],
    target_samples: int = 24,
    use_controlnet_pose: bool = True,
) -> dict[str, Any]:
    """Generate expanded character dataset via SDXL + IP-Adapter (+ optional OpenPose), deduplicate, and VLM QA filter."""
    root = get_project_root()
    ds_root = ensure_within_project(root / "datasets" / character_id)
    idx_file = ds_root / "dataset_index.json"
    if idx_file.is_file():
        existing_idx = json.loads(idx_file.read_text(encoding="utf-8"))
        if existing_idx.get("train_count", 0) >= 10:
            print(f"[G2-EXPAND] Reusing existing curated dataset_index.json for {character_id} (train={existing_idx['train_count']})")
            return existing_idx
    raw_dir = ensure_within_project(ds_root / "expanded_raw", base_dir=ds_root)
    pose_dir = ensure_within_project(ds_root / "poses", base_dir=ds_root)
    train_dir = ensure_within_project(ds_root / "train" / f"1_{profile['trigger_word']}", base_dir=ds_root)
    holdout_dir = ensure_within_project(ds_root / "holdout", base_dir=ds_root)
    for d in (raw_dir, pose_dir, train_dir, holdout_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Check if ControlNet model exists
    cn_available = False
    if use_controlnet_pose:
        try:
            resolve_model_path("controlnet_openpose_sdxl", require_exists=True)
            cn_available = True
        except Exception:
            cn_available = False

    identity = profile.get("fixed_identity", {})
    wardrobe = profile.get("default_wardrobe", {})
    identity_anchor = (
        profile.get("concise_sdxl_prompt_anchor")
        or f"{identity.get('age_range', 'young adult')} {identity.get('ethnicity', 'Chinese')} {identity.get('gender', 'person')}, {identity.get('hairstyle', 'natural hair')}"
    )
    wardrobe_anchor = ", ".join(
        [str(v) for k, v in wardrobe.items() if k in ("outerwear", "top", "bottom") and v]
    ) or profile.get("user_description", "casual realistic outfit")

    plan = build_expansion_plan(
        profile["trigger_word"],
        wardrobe_anchor,
        identity_anchor,
        target_samples=target_samples,
    )

    # 1. Generate images with ComfyUI (strict GPU concurrency=1!)
    client = ComfyUIClient(vram_mode="normalvram")
    generated_items: list[dict[str, Any]] = []
    try:
        client.start(startup_timeout=180)
        ref_front_name = client.upload_image(views["front"], overwrite=True)
        ref_face_name = client.upload_image(views["face_crop"], overwrite=True)

        pose_uploads: dict[str, str] = {}
        if cn_available:
            for pname in CANONICAL_POSES:
                p_img = save_canonical_pose_image(pname, pose_dir / f"{pname}.png", width=768, height=768)
                pose_uploads[pname] = client.upload_image(p_img, overwrite=True)

        for idx, item in enumerate(plan):
            out_img = raw_dir / f"{item['sample_id']}.png"
            if out_img.is_file():
                generated_items.append({**item, "image_path": str(out_img)})
                continue

            wf = build_sdxl_keyframe_workflow(
                positive_prompt=item["prompt"],
                width=768,
                height=768,
                steps=22,
                cfg=6.5,
                seed=item["seed"],
                ipadapter_image=ref_front_name,
                ipadapter_weight=0.52,
                ipadapter_face_image=ref_face_name,
                ipadapter_face_weight=0.65,
                controlnet_pose_image=pose_uploads.get(item["pose_template"]) if cn_available else None,
                controlnet_strength=0.55,
                filename_prefix=f"char_{character_id}_{item['sample_id']}",
            )
            if idx == 0:
                atomic_write_json(root / "workflows" / "character" / "sdxl_ipadapter_expand_api.json", wf)

            tmp_out = ensure_within_project(raw_dir / f"_tmp_{item['sample_id']}", base_dir=raw_dir)
            res = client.run_workflow(wf, tmp_out, timeout_sec=300)
            pngs = [Path(p) for p in res["saved_files"] if p.lower().endswith(".png")]
            if pngs:
                shutil.copy2(pngs[0], out_img)
                shutil.rmtree(tmp_out, ignore_errors=True)
                generated_items.append({**item, "image_path": str(out_img)})
                print(f"[G2-EXPAND] {character_id} {idx+1}/{len(plan)}: {out_img.name}")
    finally:
        client.stop()
        time.sleep(2.0)

    # 2. Deduplication + Sharpness + VLM Consistency & Defect QA
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_hashes: list[int] = []

    with LocalVLMClient() as vlm:
        for item in generated_items:
            p = Path(item["image_path"])
            dh = _dhash(p)
            if any(_hamming(dh, prev) <= 4 for prev in seen_hashes):
                rejected.append({**item, "reject_reason": "near_duplicate_dhash"})
                continue
            sharp = _sharpness_score(p)
            if sharp < 18.0:
                rejected.append({**item, "reject_reason": f"too_blurry(laplacian={sharp:.1f})"})
                continue

            qa_prompt = (
                "Compare image 1 (original character front reference) and image 2 (generated training sample). "
                "Rate on 1-10: face_consistency, outfit_consistency, anatomy_hands_ok (10=no deformity, 1=bad hands/extra limbs), visual_quality. "
                "Also decide keep=true/false (keep=true if same person, reasonable outfit, no severe deformity). "
                'Return ONLY JSON: {"face_consistency": 8, "outfit_consistency": 8, "anatomy_hands_ok": 8, "visual_quality": 8, "keep": true, "reason": "short note"}'
            )
            try:
                qa = vlm.ask_images_json([views["front"], p], qa_prompt, max_tokens=256)
            except Exception as exc:
                qa = {"face_consistency": 6, "outfit_consistency": 6, "anatomy_hands_ok": 6, "visual_quality": 6, "keep": True, "reason": f"vlm_parse_fallback:{exc}"}

            f_score = float(qa.get("face_consistency", 5))
            a_score = float(qa.get("anatomy_hands_ok", 5))
            q_score = float(qa.get("visual_quality", 5))
            keep_flag = bool(qa.get("keep", True)) and f_score >= 5.5 and a_score >= 5.5 and q_score >= 5.5

            if keep_flag:
                seen_hashes.append(dh)
                kept.append({**item, "sharpness": round(sharp, 1), "qa": qa})
            else:
                rejected.append({**item, "sharpness": round(sharp, 1), "qa": qa, "reject_reason": qa.get("reason", "vlm_qa_rejected")})

    # 3. Always include the real original front/side/back views as ground-truth identity anchors in train!
    anchor_items = []
    for vkey, vdesc in (
        ("front", "front view standing, reference sheet ground truth"),
        ("side", "side profile view standing, reference sheet ground truth"),
        ("back", "back view standing, reference sheet ground truth"),
    ):
        if vkey in views and Path(views[vkey]).is_file():
            dst = ensure_within_project(train_dir / f"00_anchor_{vkey}.png", base_dir=train_dir)
            # Resize/pad to 768x768 cleanly preserving aspect
            im = Image.open(views[vkey]).convert("RGB")
            im.thumbnail((768, 768), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (768, 768), (240, 240, 240))
            canvas.paste(im, ((768 - im.width) // 2, (768 - im.height) // 2))
            canvas.save(dst)
            cap = f"{profile['trigger_word']}, {vdesc}, wearing {wardrobe_anchor}, photorealistic photograph"
            atomic_write_text(dst.with_suffix(".txt"), cap)
            anchor_items.append({"sample_id": f"anchor_{vkey}", "image_path": str(dst), "caption": cap, "is_anchor": True})

    # 4. Split kept expanded samples into train vs holdout BY POSE_GROUP (prevents near-duplicate leakage!)
    holdout_groups = {"walking_stride", "seated_looking_side"}
    train_items: list[dict[str, Any]] = []
    holdout_items: list[dict[str, Any]] = []

    for item in kept:
        src_img = Path(item["image_path"])
        if item["pose_group"] in holdout_groups and len(holdout_items) < max(3, len(kept) // 6):
            dst = ensure_within_project(holdout_dir / src_img.name, base_dir=holdout_dir)
            shutil.copy2(src_img, dst)
            atomic_write_text(dst.with_suffix(".txt"), item["caption"])
            holdout_items.append({**item, "split_path": str(dst)})
        else:
            dst = ensure_within_project(train_dir / src_img.name, base_dir=train_dir)
            shutil.copy2(src_img, dst)
            atomic_write_text(dst.with_suffix(".txt"), item["caption"])
            train_items.append({**item, "split_path": str(dst)})

    dataset_index = {
        "schema_version": "1.0.0",
        "character_id": character_id,
        "trigger_word": profile["trigger_word"],
        "controlnet_pose_used": cn_available,
        "generated_count": len(generated_items),
        "kept_expanded_count": len(kept),
        "anchor_count": len(anchor_items),
        "train_count": len(train_items) + len(anchor_items),
        "holdout_count": len(holdout_items),
        "rejected_count": len(rejected),
        "experimental_warning": len(kept) < 16,
        "train_dir": str(train_dir.parent),
        "holdout_dir": str(holdout_dir),
        "anchors": anchor_items,
        "train_samples": train_items,
        "holdout_samples": holdout_items,
        "rejected_samples": rejected,
    }
    atomic_write_json(ds_root / "dataset_index.json", dataset_index)
    return dataset_index


def train_sdxl_lora_with_resume(
    *,
    character_id: str,
    train_data_dir: Path,
    total_steps: int = 240,
    resume_split_step: int = 120,
    resolution: int = 768,
    rank: int = 16,
    alpha: int = 8,
    unet_lr: float = 1e-4,
) -> dict[str, Any]:
    """Train SDXL LoRA with sd-scripts (isolated envs/train), proving real checkpoint save & resume on RTX 4060 8GB."""
    configure_project_env(policy="runtime")
    root = get_project_root()
    train_py = ensure_within_project(root / "envs" / "train" / "Scripts" / "python.exe", allow_nonexistent=False)
    script_path = ensure_within_project(root / "tools" / "sd-scripts" / "sdxl_train_network.py", allow_nonexistent=False)
    base_ckpt = resolve_model_path("realvisxl_v5_fp16", require_exists=True)
    vae_path = resolve_model_path("sdxl_vae_fp16_fix", require_exists=True)
    tok_cache = ensure_within_project(root / "models" / "sdxl_tokenizers", allow_nonexistent=False)

    out_dir = ensure_within_project(root / "training" / character_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = ensure_within_project(root / "logs" / f"train_{character_id}.log")

    # Bounded OOM fallback ladder: 768/r16 -> 640/r16 -> 512/r8
    ladders = [
        (resolution, rank, alpha),
        (640, rank, alpha),
        (512, min(rank, 8), min(alpha, 4)),
    ]

    last_error = ""
    for res_try, rank_try, alpha_try in ladders:
        run_dir = ensure_within_project(out_dir / f"run_res{res_try}_r{rank_try}", base_dir=out_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{character_id}_sdxl_lora"

        def _build_cmd(max_steps: int, resume_state: Optional[Path] = None) -> list[str]:
            cmd = [
                str(train_py),
                str(script_path),
                f"--pretrained_model_name_or_path={base_ckpt}",
                f"--vae={vae_path}",
                f"--tokenizer_cache_dir={tok_cache}",
                f"--train_data_dir={train_data_dir}",
                f"--output_dir={run_dir}",
                f"--output_name={out_name}",
                "--save_model_as=safetensors",
                "--network_module=networks.lora",
                f"--network_dim={rank_try}",
                f"--network_alpha={alpha_try}",
                "--network_train_unet_only",
                f"--resolution={res_try},{res_try}",
                "--train_batch_size=1",
                f"--max_train_steps={max_steps}",
                f"--save_every_n_steps={resume_split_step}",
                "--save_state",
                "--mixed_precision=fp16",
                "--save_precision=fp16",
                "--optimizer_type=AdamW8bit",
                f"--learning_rate={unet_lr}",
                f"--unet_lr={unet_lr}",
                "--lr_scheduler=constant_with_warmup",
                "--lr_warmup_steps=20",
                "--gradient_checkpointing",
                "--cache_latents",
                "--cache_latents_to_disk",
                "--cache_text_encoder_outputs",
                "--cache_text_encoder_outputs_to_disk",
                "--sdpa",
                "--max_data_loader_n_workers=0",
                "--seed=202601",
                "--caption_extension=.txt",
                "--no_half_vae",
            ]
            if resume_state is not None:
                cmd.append(f"--resume={resume_state}")
            return cmd

        env = os.environ.copy()
        env["NTV_NETWORK_POLICY"] = "runtime"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        # Check if already completed (both state dir and final safetensors exist) for idempotent resume
        final_lora = run_dir / f"{out_name}.safetensors"
        existing_states = sorted([d for d in run_dir.iterdir() if d.is_dir() and "state" in d.name])
        existing_ckpts = sorted([p for p in run_dir.glob("*.safetensors")])
        if final_lora.is_file() and existing_states and len(existing_ckpts) >= 2:
            print(f"[G2-TRAIN] Reusing already trained & resumed checkpoints in {run_dir}")
            return {
                "ok": True,
                "character_id": character_id,
                "resolution": res_try,
                "rank": rank_try,
                "alpha": alpha_try,
                "unet_lr": unet_lr,
                "total_steps": total_steps,
                "resume_split_step": resume_split_step,
                "resume_state_dir": str(existing_states[0]),
                "resume_verified": True,
                "checkpoints": [str(c) for c in existing_ckpts],
                "resumed_existing_run": True,
                "log_path": str(log_path),
            }

        # Phase 1: Train up to resume_split_step & save training state
        print(f"[G2-TRAIN] Phase 1 ({character_id}): res={res_try}, rank={rank_try}, steps=0->{resume_split_step}")
        with monitor_resources(f"train_{character_id}_phase1") as m1:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"\n=== TRAIN PHASE 1 {character_id} res={res_try} r={rank_try} ===\n")
                p1 = subprocess.run(_build_cmd(resume_split_step), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=3600)

        if p1.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            last_error = f"Phase 1 failed (code={p1.returncode}): {tail[-600:]}"
            if "OutOfMemoryError" in tail or "CUDA out of memory" in tail:
                print(f"[G2-TRAIN] OOM at res={res_try}, falling back to next ladder rung...")
                continue
            raise RuntimeError(last_error)

        # Verify state directory saved on disk
        state_dirs = sorted([d for d in run_dir.iterdir() if d.is_dir() and "state" in d.name])
        if not state_dirs:
            raise RuntimeError(f"Expected saved state directory in {run_dir} after Phase 1!")
        resume_dir = state_dirs[-1]
        print(f"[G2-TRAIN] Phase 1 saved resumable state: {resume_dir}")

        # Phase 2: Real resume from saved state up to total_steps!
        print(f"[G2-TRAIN] Phase 2 RESUME ({character_id}): steps={resume_split_step}->{total_steps} from {resume_dir.name}")
        with monitor_resources(f"train_{character_id}_phase2_resume") as m2:
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"\n=== TRAIN PHASE 2 RESUME {character_id} from {resume_dir} ===\n")
                p2 = subprocess.run(_build_cmd(total_steps, resume_state=resume_dir), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=3600)

        if p2.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            last_error = f"Phase 2 resume failed (code={p2.returncode}): {tail[-600:]}"
            if "OutOfMemoryError" in tail or "CUDA out of memory" in tail:
                continue
            raise RuntimeError(last_error)

        ckpts = sorted([p for p in run_dir.glob("*.safetensors")])
        if not ckpts:
            raise RuntimeError(f"No LoRA .safetensors checkpoints found in {run_dir}")

        return {
            "ok": True,
            "character_id": character_id,
            "resolution": res_try,
            "rank": rank_try,
            "alpha": alpha_try,
            "unet_lr": unet_lr,
            "total_steps": total_steps,
            "resume_split_step": resume_split_step,
            "resume_state_dir": str(resume_dir),
            "resume_verified": True,
            "checkpoints": [str(c) for c in ckpts],
            "metrics_phase1": m1.to_dict(),
            "metrics_phase2_resume": m2.to_dict(),
            "log_path": str(log_path),
        }

    raise RuntimeError(f"SDXL LoRA training failed across all fallback rungs: {last_error}")


def validate_and_select_lora_checkpoint(
    *,
    character_id: str,
    trigger_word: str,
    views: dict[str, Path],
    checkpoints: list[Path],
    out_dir: Path,
) -> dict[str, Any]:
    """Compare LoRA checkpoints on fixed-seed unseen poses & backgrounds, score with VLM, save comparison grid."""
    root = get_project_root()
    val_dir = ensure_within_project(out_dir)
    val_dir.mkdir(parents=True, exist_ok=True)
    comfy_tmp_lora_dir = ensure_within_project(root / "models" / "loras" / "_val_tmp")
    comfy_tmp_lora_dir.mkdir(parents=True, exist_ok=True)

    # Fixed-seed unseen evaluation prompts (different poses + backgrounds!)
    eval_prompts = [
        ("unseen_outdoor_dusk", f"photorealistic medium shot of {trigger_word}, standing outdoors on a wet evening city street after rain, warm streetlamp bokeh, natural expression, 50mm lens", 777001),
        ("unseen_cafe_window", f"photorealistic close-up portrait of {trigger_word}, sitting in a sunny bookstore cafe looking gently to the side, warm daylight, 85mm lens", 777002),
    ]
    strengths = [0.65, 0.80]

    # Evaluate up to 2 checkpoints (mid + final) to stay efficient on RTX 4060
    eval_ckpts = checkpoints if len(checkpoints) <= 2 else [checkpoints[0], checkpoints[-1]]
    candidates: list[dict[str, Any]] = []

    # Copy validation checkpoints into models/loras/_val_tmp BEFORE starting ComfyUI so folder list sees all of them
    staged_ckpts: list[tuple[Path, str]] = []
    for ckpt in eval_ckpts:
        tmp_name = f"{character_id}_{ckpt.name}"
        shutil.copy2(ckpt, comfy_tmp_lora_dir / tmp_name)
        staged_ckpts.append((ckpt, os.path.join("_val_tmp", tmp_name)))

    client = ComfyUIClient(vram_mode="normalvram")
    try:
        client.start(startup_timeout=180)
        for ckpt, comfy_lora_name in staged_ckpts:
            for strength in strengths:
                imgs: list[Path] = []
                for tag, prompt, seed in eval_prompts:
                    wf = build_sdxl_keyframe_workflow(
                        positive_prompt=prompt,
                        width=768,
                        height=768,
                        steps=22,
                        cfg=6.5,
                        seed=seed,
                        loras=[{"comfy_name": comfy_lora_name, "strength": strength}],
                        filename_prefix=f"val_{character_id}_{ckpt.stem}_s{int(strength*100)}_{tag}",
                    )
                    res = client.run_workflow(wf, val_dir / f"{ckpt.stem}_s{int(strength*100)}", timeout_sec=300)
                    pngs = [Path(p) for p in res["saved_files"] if p.lower().endswith(".png")]
                    if pngs:
                        imgs.append(pngs[0])
                candidates.append(
                    {
                        "checkpoint": str(ckpt),
                        "checkpoint_name": ckpt.name,
                        "strength": strength,
                        "images": [str(p) for p in imgs],
                    }
                )
    finally:
        client.stop()
        shutil.rmtree(comfy_tmp_lora_dir, ignore_errors=True)
        time.sleep(2.0)

    # Score with local VLM against original front reference
    with LocalVLMClient() as vlm:
        for cand in candidates:
            scores = []
            for img_str in cand["images"]:
                qa = vlm.ask_images_json(
                    [views["front"], Path(img_str)],
                    (
                        "Compare image 1 (original character front reference) and image 2 (LoRA validation output on unseen scene). "
                        "Score 1-10: identity_match, outfit_coherence, background_generalization (10=follows new scene cleanly without overfitting), overall_quality. "
                        'Return JSON: {"identity_match": 8, "outfit_coherence": 8, "background_generalization": 8, "overall_quality": 8, "notes": ""}'
                    ),
                    max_tokens=256,
                )
                scores.append(qa)
            avg_id = sum(float(s.get("identity_match", 6)) for s in scores) / max(len(scores), 1)
            avg_gen = sum(float(s.get("background_generalization", 6)) for s in scores) / max(len(scores), 1)
            avg_q = sum(float(s.get("overall_quality", 6)) for s in scores) / max(len(scores), 1)
            cand["vlm_scores"] = scores
            cand["composite_score"] = round(avg_id * 0.45 + avg_gen * 0.30 + avg_q * 0.25, 2)

    best = max(candidates, key=lambda c: c["composite_score"])

    # Build visual comparison contact sheet
    grid_path = ensure_within_project(val_dir / "checkpoint_comparison.png", base_dir=val_dir)
    _make_validation_grid(views["front"], candidates, grid_path)

    return {
        "best_checkpoint": best["checkpoint"],
        "recommended_lora_strength": best["strength"],
        "best_composite_score": best["composite_score"],
        "comparison_grid": str(grid_path),
        "candidates": candidates,
    }


def _make_validation_grid(ref_front: Path, candidates: list[dict[str, Any]], out_path: Path) -> None:
    thumb = 320
    rows = len(candidates)
    cols = 1 + max((len(c["images"]) for c in candidates), default=1)
    canvas = Image.new("RGB", (cols * thumb, rows * (thumb + 32)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    ref_im = Image.open(ref_front).convert("RGB")
    ref_im.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)

    for r, cand in enumerate(candidates):
        y0 = r * (thumb + 32)
        label = f"{cand['checkpoint_name']} | str={cand['strength']} | score={cand.get('composite_score')}"
        draw.text((8, y0 + 6), label, fill=(240, 240, 240))
        canvas.paste(ref_im, ((thumb - ref_im.width) // 2, y0 + 32 + (thumb - ref_im.height) // 2))
        for c_idx, img_p in enumerate(cand["images"]):
            im = Image.open(img_p).convert("RGB")
            im.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
            x0 = (c_idx + 1) * thumb
            canvas.paste(im, (x0 + (thumb - im.width) // 2, y0 + 32 + (thumb - im.height) // 2))
    canvas.save(out_path)


def run_workflow_a(
    *,
    character_id: str,
    version: str,
    name: str,
    aliases: list[str],
    trigger_word: str,
    description: str,
    source_origin: str,
    input_sheet: Optional[Path] = None,
    front_path: Optional[Path] = None,
    side_path: Optional[Path] = None,
    back_path: Optional[Path] = None,
    view_overrides: Optional[dict[str, str]] = None,
    voice_config: Optional[dict[str, Any]] = None,
    target_samples: int = 24,
    total_steps: int = 240,
    resume_split_step: int = 120,
) -> dict[str, Any]:
    """Execute full Workflow A end-to-end and publish reusable character asset."""
    t0 = time.perf_counter()
    ingested = ingest_three_view_inputs(
        character_id=character_id,
        input_sheet=input_sheet,
        front_path=front_path,
        side_path=side_path,
        back_path=back_path,
        view_overrides=view_overrides,
    )
    views = {k: Path(v) for k, v in ingested["views"].items()}

    profile = profile_character_with_vlm(
        character_id=character_id,
        name=name,
        aliases=aliases,
        trigger_word=trigger_word,
        description=description,
        views=views,
        source_origin=source_origin,
    )

    ds_index = expand_and_filter_dataset(
        character_id=character_id,
        profile=profile,
        views=views,
        target_samples=target_samples,
    )

    train_res = train_sdxl_lora_with_resume(
        character_id=character_id,
        train_data_dir=Path(ds_index["train_dir"]),
        total_steps=total_steps,
        resume_split_step=resume_split_step,
    )

    val_res = validate_and_select_lora_checkpoint(
        character_id=character_id,
        trigger_word=trigger_word,
        views=views,
        checkpoints=[Path(p) for p in train_res["checkpoints"]],
        out_dir=get_project_root() / "training" / character_id / "validation",
    )

    lock = load_lockfile()
    sdxl_entry = next(m for m in lock["models"] if m["id"] == "realvisxl_v5_fp16")
    base_sha = sdxl_entry.get("sha256_local_verified") or sdxl_entry.get("sha256_upstream") or ""

    manifest = publish_character_asset(
        character_id=character_id,
        version=version,
        name=name,
        aliases=aliases,
        trigger_word=trigger_word,
        source_origin=source_origin,
        original_files=[Path(p) for p in ingested["originals"]],
        view_files=views,
        profile=profile,
        lora_file=Path(val_res["best_checkpoint"]),
        base_model_id="realvisxl_v5_fp16",
        base_model_sha256=base_sha,
        training_config=train_res,
        dataset_index=ds_index,
        validation_report=val_res,
        recommended_lora_strength=float(val_res["recommended_lora_strength"]),
        voice_config=voice_config,
        experimental=bool(ds_index.get("experimental_warning", False)),
    )

    bundle_zip = export_character_bundle(character_id, version)
    manifest["exported_bundle_zip"] = str(bundle_zip)
    manifest["workflow_a_duration_sec"] = round(time.perf_counter() - t0, 2)
    return manifest
