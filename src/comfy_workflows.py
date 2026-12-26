"""ComfyUI API workflow builders for SDXL (with LoRA / IP-Adapter / ControlNet) and Wan2.2-TI2V-5B-GGUF.

Compatibility Principle:
- SDXL character LoRA is ONLY loaded into SDXL checkpoint pipelines.
- Keyframes are generated via SDXL first, then passed as start_image into Wan2.2 TI2V 5B.
- SDXL LoRA is NEVER loaded into Wan2.2.
- Wan2.2 5B strictly uses wan2.2_vae.safetensors (NOT 14B wan_2.1_vae).
"""

from __future__ import annotations

import os
from typing import Any, Optional


def build_sdxl_keyframe_workflow(
    *,
    positive_prompt: str,
    negative_prompt: str = "cartoon, anime, 3d render, cgi, waxy skin, plastic skin, deformed hands, extra fingers, blurry, watermark, text, low quality, looking directly at camera, studio backdrop, light stand",
    width: int = 1024,
    height: int = 576,
    steps: int = 26,
    cfg: float = 5.2,
    seed: int = 42,
    sampler_name: str = "dpmpp_2m_sde",
    scheduler: str = "karras",
    checkpoint_name: str = "RealVisXL_V5.0_fp16.safetensors",
    vae_name: str = "sdxl_vae_fp16_fix.safetensors",
    loras: Optional[list[dict[str, Any]]] = None,
    ipadapter_image: Optional[str] = None,
    ipadapter_weight: float = 0.55,
    ipadapter_weight_type: str = "linear",
    ipadapter_start_at: float = 0.0,
    ipadapter_end_at: float = 0.9,
    ipadapter_model: str = "ip-adapter-plus_sdxl_vit-h.safetensors",
    scene_style_image: Optional[str] = None,
    scene_style_weight: float = 0.42,
    scene_style_weight_type: str = "style transfer",
    ipadapter_face_image: Optional[str] = None,
    ipadapter_face_weight: float = 0.45,
    ipadapter_face_model: str = "ip-adapter-plus-face_sdxl_vit-h.safetensors",
    clip_vision_name: str = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors",
    controlnet_pose_image: Optional[str] = None,
    controlnet_model: str = "controlnet-openpose-sdxl.safetensors",
    controlnet_strength: float = 0.75,
    init_image: Optional[str] = None,
    denoise: float = 1.0,
    filename_prefix: str = "sdxl_kf",
) -> dict[str, Any]:
    """Build an executable ComfyUI API graph for SDXL keyframe generation."""
    wf: dict[str, Any] = {}
    nid = 1

    def _add(class_type: str, inputs: dict[str, Any], title: str = "") -> str:
        nonlocal nid
        key = str(nid)
        nid += 1
        node = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        wf[key] = node
        return key

    ckpt_id = _add("CheckpointLoaderSimple", {"ckpt_name": checkpoint_name}, "Load SDXL Base")
    vae_id = _add("VAELoader", {"vae_name": vae_name}, "Load SDXL FP16 Fix VAE")

    model_ref = [ckpt_id, 0]
    clip_ref = [ckpt_id, 1]

    # Optional SDXL Character LoRAs (strictly SDXL-compatible only!)
    for idx, lora in enumerate(loras or []):
        lora_name = lora["comfy_name"].replace("/", os.sep).replace("\\", os.sep)
        strength = float(lora.get("strength", 0.75))
        strength_clip = float(lora.get("strength_clip", strength))
        lid = _add(
            "LoraLoader",
            {
                "model": model_ref,
                "clip": clip_ref,
                "lora_name": lora_name,
                "strength_model": strength,
                "strength_clip": strength_clip,
            },
            f"Load SDXL LoRA {idx+1}",
        )
        model_ref = [lid, 0]
        clip_ref = [lid, 1]

    # Optional IP-Adapter (ViT-H OpenCLIP + Scene Style Transfer / Plus / Plus-Face SDXL)
    clip_vision_id: Optional[str] = None
    if ipadapter_image or scene_style_image or ipadapter_face_image:
        clip_vision_id = _add("CLIPVisionLoader", {"clip_name": clip_vision_name}, "Load OpenCLIP ViT-H")

    if scene_style_image and clip_vision_id and scene_style_weight > 0:
        simg_id = _add("LoadImage", {"image": scene_style_image}, "Load Scene Master Anchor")
        sipa_id = _add("IPAdapterModelLoader", {"ipadapter_file": ipadapter_model}, "Load IP-Adapter Scene Style")
        sapply_id = _add(
            "IPAdapterAdvanced",
            {
                "model": model_ref,
                "ipadapter": [sipa_id, 0],
                "image": [simg_id, 0],
                "weight": float(scene_style_weight),
                "weight_type": scene_style_weight_type,
                "combine_embeds": "concat",
                "start_at": 0.0,
                "end_at": 0.65,
                "embeds_scaling": "V only",
                "clip_vision": [clip_vision_id, 0],
            },
            "Apply Scene Style Anchor",
        )
        model_ref = [sapply_id, 0]

    if ipadapter_image and clip_vision_id and ipadapter_weight > 0:
        img_id = _add("LoadImage", {"image": ipadapter_image}, "Load Reference Image")
        ipa_id = _add("IPAdapterModelLoader", {"ipadapter_file": ipadapter_model}, "Load IP-Adapter Plus SDXL")
        apply_id = _add(
            "IPAdapterAdvanced",
            {
                "model": model_ref,
                "ipadapter": [ipa_id, 0],
                "image": [img_id, 0],
                "weight": float(ipadapter_weight),
                "weight_type": ipadapter_weight_type,
                "combine_embeds": "concat",
                "start_at": float(ipadapter_start_at),
                "end_at": float(ipadapter_end_at),
                "embeds_scaling": "V only",
                "clip_vision": [clip_vision_id, 0],
            },
            "Apply IP-Adapter Plus",
        )
        model_ref = [apply_id, 0]

    if ipadapter_face_image and clip_vision_id and ipadapter_face_weight > 0:
        fimg_id = _add("LoadImage", {"image": ipadapter_face_image}, "Load Face Reference")
        ipaf_id = _add("IPAdapterModelLoader", {"ipadapter_file": ipadapter_face_model}, "Load IP-Adapter Face SDXL")
        apply_f = _add(
            "IPAdapterAdvanced",
            {
                "model": model_ref,
                "ipadapter": [ipaf_id, 0],
                "image": [fimg_id, 0],
                "weight": float(ipadapter_face_weight),
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.05,
                "end_at": 0.72,
                "embeds_scaling": "V only",
                "clip_vision": [clip_vision_id, 0],
            },
            "Apply IP-Adapter Face",
        )
        model_ref = [apply_f, 0]

    pos_id = _add("CLIPTextEncode", {"text": positive_prompt, "clip": clip_ref}, "Positive Prompt")
    neg_id = _add("CLIPTextEncode", {"text": negative_prompt, "clip": clip_ref}, "Negative Prompt")
    pos_ref = [pos_id, 0]
    neg_ref = [neg_id, 0]

    # Optional OpenPose SDXL ControlNet
    if controlnet_pose_image:
        pose_img_id = _add("LoadImage", {"image": controlnet_pose_image}, "Load Pose Image")
        cn_id = _add("ControlNetLoader", {"control_net_name": controlnet_model}, "Load ControlNet OpenPose SDXL")
        cn_apply = _add(
            "ControlNetApplyAdvanced",
            {
                "positive": pos_ref,
                "negative": neg_ref,
                "control_net": [cn_id, 0],
                "image": [pose_img_id, 0],
                "strength": controlnet_strength,
                "start_percent": 0.0,
                "end_percent": 0.85,
            },
            "Apply OpenPose ControlNet",
        )
        pos_ref = [cn_apply, 0]
        neg_ref = [cn_apply, 1]

    if init_image and denoise < 0.99:
        init_img_id = _add("LoadImage", {"image": init_image}, "Load Prev Tail Init Image")
        init_scaled = _add(
            "ImageScale",
            {"image": [init_img_id, 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"},
            "Scale Init Image",
        )
        lat_id = _add("VAEEncode", {"pixels": [init_scaled, 0], "vae": [vae_id, 0]}, "Encode Init Latent")
    else:
        lat_id = _add("EmptyLatentImage", {"width": width, "height": height, "batch_size": 1}, "Empty Latent")

    samp_id = _add(
        "KSampler",
        {
            "model": model_ref,
            "positive": pos_ref,
            "negative": neg_ref,
            "latent_image": [lat_id, 0],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": scheduler,
            "denoise": float(denoise),
        },
        "SDXL KSampler",
    )
    dec_id = _add("VAEDecode", {"samples": [samp_id, 0], "vae": [vae_id, 0]}, "VAE Decode")
    _add("SaveImage", {"images": [dec_id, 0], "filename_prefix": filename_prefix}, "Save Keyframe")
    return wf


def build_wan22_ti2v_5b_workflow(
    *,
    start_image_name: str,
    positive_prompt: str,
    negative_prompt: str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，扭曲的脸部，畸形的五官，翻白眼，斜视，瞳孔模糊，嘴部变形，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    width: int = 512,
    height: int = 288,
    length: int = 33,
    steps: int = 24,
    cfg: float = 5.0,
    shift: float = 6.5,
    seed: int = 42,
    unet_gguf_name: str = "Wan2.2-TI2V-5B-Q5_K_M.gguf",
    clip_name: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    vae_name: str = "wan2.2_vae.safetensors",
    fps: float = 24.0,
    tiled_vae: bool = True,
    filename_prefix: str = "wan22_clip",
) -> dict[str, Any]:
    """Build an executable ComfyUI API graph for Wan2.2-TI2V-5B-GGUF image-to-video.

    Uses Wan22ImageToVideoLatent + wan2.2_vae.safetensors + ModelSamplingSD3(shift) + VAEDecodeTiled + SaveImage frames.
    Frames are saved as lossless PNG sequence and encoded via FFmpeg for deterministic fps/duration/codec control.
    """
    wf: dict[str, Any] = {}
    nid = 1

    def _add(class_type: str, inputs: dict[str, Any], title: str = "") -> str:
        nonlocal nid
        key = str(nid)
        nid += 1
        node = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        wf[key] = node
        return key

    unet_id = _add("UnetLoaderGGUF", {"unet_name": unet_gguf_name}, "Load Wan2.2-TI2V-5B GGUF")
    model_shift_id = _add(
        "ModelSamplingSD3",
        {"model": [unet_id, 0], "shift": float(shift)},
        "Wan2.2 ModelSamplingSD3 Shift",
    )
    clip_id = _add(
        "CLIPLoader",
        {"clip_name": clip_name, "type": "wan", "device": "cpu"},
        "Load UMT5-XXL FP8 (CPU Offload)",
    )
    vae_id = _add("VAELoader", {"vae_name": vae_name}, "Load Wan2.2 5B Dedicated VAE")

    pos_id = _add("CLIPTextEncode", {"text": positive_prompt, "clip": [clip_id, 0]}, "Wan Positive Prompt")
    neg_id = _add("CLIPTextEncode", {"text": negative_prompt, "clip": [clip_id, 0]}, "Wan Negative Prompt")

    img_id = _add("LoadImage", {"image": start_image_name}, "Load Keyframe Start Image")
    resize_id = _add(
        "ImageScale",
        {
            "image": [img_id, 0],
            "upscale_method": "lanczos",
            "width": int(width),
            "height": int(height),
            "crop": "center",
        },
        "Resize Keyframe to Wan Native Res",
    )

    lat_id = _add(
        "Wan22ImageToVideoLatent",
        {
            "vae": [vae_id, 0],
            "width": int(width),
            "height": int(height),
            "length": int(length),
            "batch_size": 1,
            "start_image": [resize_id, 0],
        },
        "Wan2.2 TI2V 5B Latent",
    )

    samp_id = _add(
        "KSampler",
        {
            "model": [model_shift_id, 0],
            "positive": [pos_id, 0],
            "negative": [neg_id, 0],
            "latent_image": [lat_id, 0],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": "uni_pc",
            "scheduler": "simple",
            "denoise": 1.0,
        },
        "Wan2.2 KSampler",
    )

    if tiled_vae:
        dec_id = _add(
            "VAEDecodeTiled",
            {
                "samples": [samp_id, 0],
                "vae": [vae_id, 0],
                "tile_size": 256,
                "overlap": 64,
                "temporal_size": 32,
                "temporal_overlap": 8,
            },
            "Wan2.2 Tiled VAE Decode",
        )
    else:
        dec_id = _add("VAEDecode", {"samples": [samp_id, 0], "vae": [vae_id, 0]}, "Wan2.2 VAE Decode")

    _add("SaveImage", {"images": [dec_id, 0], "filename_prefix": filename_prefix}, "Save Video Frames")
    return wf


def align_minimax_h3_frames(length: int) -> int:
    """Snap frame count up to MiniMax H3's exact 17k + 5 frame grid at 24 fps (e.g. 56, 73, 90, 107, 124)."""
    n = max(5, int(length))
    rem = n % 17
    if rem != 5:
        n += (5 - rem) % 17
    return n


def build_minimax_h3_fl2va_workflow(
    *,
    positive_prompt: str,
    first_frame_name: Optional[str] = None,
    last_frame_name: Optional[str] = None,
    width: int = 1344,
    height: int = 768,
    length: int = 90,
    steps: int = 20,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    seed: int = 42,
    unet_name: str = "minimax_h3_fl2va_bf16.safetensors",
    clip_name: str = "qwen3vl_32b_minimax_h3_bf16.safetensors",
    video_vae_name: str = "minimax_h3_video_vae_fp16.safetensors",
    audio_vae_name: str = "minimax_h3_audio_vae_fp32.safetensors",
    turbo_lora_name: Optional[str] = None,
    turbo_lora_strength: float = 1.0,
    save_native_audio: bool = True,
    filename_prefix: str = "minimax_h3_clip",
) -> dict[str, Any]:
    """Build an executable ComfyUI 0.49+ API graph for full-precision BF16 MiniMax H3 FL2VA (First/Last-Frame to Video+Audio).

    Verified directly against ComfyUI/comfy_extras/nodes_minimax_h3.py and blueprints/Image to Video (MiniMax H3).json.
    Designed for H200 (141GB) / B300 (288GB): runs full unpruned BF16 (61.7GB DiT + 48GB Qwen3-VL-32B + FP16 Video VAE)
    at native 1344x768 @ 24fps with optional 8-step/4-step Turbo LoRA.
    """
    wf: dict[str, Any] = {}
    nid = 1

    def _add(class_type: str, inputs: dict[str, Any], title: str = "") -> str:
        nonlocal nid
        key = str(nid)
        nid += 1
        node = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        wf[key] = node
        return key

    # Canvas must be multiples of 32; frame count must lie on 17k + 5 grid
    w_aligned = max(64, int(round(width / 32.0)) * 32)
    h_aligned = max(64, int(round(height / 32.0)) * 32)
    f_aligned = align_minimax_h3_frames(length)

    unet_id = _add(
        "UNETLoader",
        {"unet_name": unet_name, "weight_dtype": "default"},
        "Load MiniMax H3 FL2VA BF16 DiT",
    )
    model_ref: list[Any] = [unet_id, 0]

    if turbo_lora_name:
        lora_id = _add(
            "LoraLoaderModelOnly",
            {"model": model_ref, "lora_name": turbo_lora_name, "strength_model": float(turbo_lora_strength)},
            "Apply MiniMax H3 Turbo LoRA",
        )
        model_ref = [lora_id, 0]

    shift_id = _add(
        "MiniMaxH3SigmaShift",
        {"model": model_ref, "shift_video": float(shift_video), "shift_audio": float(shift_audio)},
        "MiniMax H3 Video/Audio Sigma Shift",
    )
    model_ref = [shift_id, 0]

    clip_id = _add(
        "CLIPLoader",
        {"clip_name": clip_name, "type": "minimax", "device": "default"},
        "Load Qwen3-VL-32B MiniMax H3 Text Encoder",
    )
    v_vae_id = _add("VAELoader", {"vae_name": video_vae_name}, "Load MiniMax H3 Video VAE")
    a_vae_id = _add("VAELoader", {"vae_name": audio_vae_name}, "Load MiniMax H3 Audio VAE")

    h3_inputs: dict[str, Any] = {
        "clip": [clip_id, 0],
        "vae": [v_vae_id, 0],
        "prompt": positive_prompt,
        "width": w_aligned,
        "height": h_aligned,
        "length": f_aligned,
    }
    if first_frame_name:
        first_id = _add("LoadImage", {"image": first_frame_name}, "Load First Keyframe")
        h3_inputs["first_frame"] = [first_id, 0]
    if last_frame_name:
        last_id = _add("LoadImage", {"image": last_frame_name}, "Load Last Keyframe Anchor")
        h3_inputs["last_frame"] = [last_id, 0]

    cond_id = _add("MiniMaxH3ImageToVideo", h3_inputs, "MiniMax H3 T2VA/FL2VA Conditioning + AV Latent")

    noise_id = _add("RandomNoise", {"noise_seed": int(seed)}, "Random Noise")
    guider_id = _add(
        "BasicGuider",
        {"model": model_ref, "conditioning": [cond_id, 0]},
        "MiniMax H3 Basic Guider",
    )
    sampler_id = _add("KSamplerSelect", {"sampler_name": "res_multistep"}, "Res Multistep Sampler")
    sched_id = _add(
        "BasicScheduler",
        {"model": model_ref, "scheduler": "simple", "steps": int(steps), "denoise": 1.0},
        "MiniMax H3 Simple Scheduler",
    )
    samp_id = _add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [sampler_id, 0],
            "sigmas": [sched_id, 0],
            "latent_image": [cond_id, 1],
        },
        "MiniMax H3 Joint AV Sampler",
    )

    v_dec_id = _add("VAEDecode", {"samples": [samp_id, 0], "vae": [v_vae_id, 0]}, "Decode MiniMax H3 Video Frames")
    _add("SaveImage", {"images": [v_dec_id, 0], "filename_prefix": filename_prefix}, "Save H3 Video Frames")

    if save_native_audio:
        a_dec_id = _add("VAEDecodeAudio", {"samples": [samp_id, 0], "vae": [a_vae_id, 0]}, "Decode MiniMax H3 Stereo Audio")
        _add("SaveAudio", {"audio": [a_dec_id, 0], "filename_prefix": f"{filename_prefix}_audio"}, "Save H3 Native Audio")

    return wf


def build_minimax_h3_ref2va_workflow(
    *,
    ref_image_names: list[str],
    positive_prompt: str,
    width: int = 1344,
    height: int = 768,
    length: int = 90,
    steps: int = 20,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    seed: int = 42,
    ref_image_size: str = "match",
    unet_name: str = "minimax_h3_ref2va_bf16.safetensors",
    clip_name: str = "qwen3vl_32b_minimax_h3_bf16.safetensors",
    video_vae_name: str = "minimax_h3_video_vae_fp16.safetensors",
    audio_vae_name: str = "minimax_h3_audio_vae_fp32.safetensors",
    turbo_lora_name: Optional[str] = None,
    turbo_lora_strength: float = 1.0,
    save_native_audio: bool = True,
    filename_prefix: str = "minimax_h3_ref2va_clip",
) -> dict[str, Any]:
    """Build an executable ComfyUI 0.49+ API graph for full-precision BF16 MiniMax H3 REF2VA (Multi-Reference to Video+Audio).

    Pass up to 9 character/scene reference images; refer to them in positive_prompt as <Picture 1>, <Picture 2>, etc.
    """
    wf: dict[str, Any] = {}
    nid = 1

    def _add(class_type: str, inputs: dict[str, Any], title: str = "") -> str:
        nonlocal nid
        key = str(nid)
        nid += 1
        node = {"class_type": class_type, "inputs": inputs}
        if title:
            node["_meta"] = {"title": title}
        wf[key] = node
        return key

    w_aligned = max(64, int(round(width / 32.0)) * 32)
    h_aligned = max(64, int(round(height / 32.0)) * 32)
    f_aligned = align_minimax_h3_frames(length)

    unet_id = _add(
        "UNETLoader",
        {"unet_name": unet_name, "weight_dtype": "default"},
        "Load MiniMax H3 REF2VA BF16 DiT",
    )
    model_ref: list[Any] = [unet_id, 0]

    if turbo_lora_name:
        lora_id = _add(
            "LoraLoaderModelOnly",
            {"model": model_ref, "lora_name": turbo_lora_name, "strength_model": float(turbo_lora_strength)},
            "Apply MiniMax H3 REF2V Turbo LoRA",
        )
        model_ref = [lora_id, 0]

    shift_id = _add(
        "MiniMaxH3SigmaShift",
        {"model": model_ref, "shift_video": float(shift_video), "shift_audio": float(shift_audio)},
        "MiniMax H3 Video/Audio Sigma Shift",
    )
    model_ref = [shift_id, 0]

    clip_id = _add(
        "CLIPLoader",
        {"clip_name": clip_name, "type": "minimax", "device": "default"},
        "Load Qwen3-VL-32B MiniMax H3 Text Encoder",
    )
    v_vae_id = _add("VAELoader", {"vae_name": video_vae_name}, "Load MiniMax H3 Video VAE")
    a_vae_id = _add("VAELoader", {"vae_name": audio_vae_name}, "Load MiniMax H3 Audio VAE")

    ref_inputs: dict[str, Any] = {
        "clip": [clip_id, 0],
        "vae": [v_vae_id, 0],
        "audio_vae": [a_vae_id, 0],
        "prompt": positive_prompt,
        "width": w_aligned,
        "height": h_aligned,
        "length": f_aligned,
        "ref_image_size": ref_image_size,
    }
    for idx, img_name in enumerate(ref_image_names[:9], start=1):
        img_id = _add("LoadImage", {"image": img_name}, f"Load Reference Picture {idx}")
        ref_inputs[f"ref_image_{idx}"] = [img_id, 0]

    cond_id = _add("MiniMaxH3ReferenceToVideo", ref_inputs, "MiniMax H3 ReferenceToVideo Conditioning + AV Latent")

    noise_id = _add("RandomNoise", {"noise_seed": int(seed)}, "Random Noise")
    guider_id = _add("BasicGuider", {"model": model_ref, "conditioning": [cond_id, 0]}, "MiniMax H3 Basic Guider")
    sampler_id = _add("KSamplerSelect", {"sampler_name": "res_multistep"}, "Res Multistep Sampler")
    sched_id = _add(
        "BasicScheduler",
        {"model": model_ref, "scheduler": "simple", "steps": int(steps), "denoise": 1.0},
        "MiniMax H3 Simple Scheduler",
    )
    samp_id = _add(
        "SamplerCustomAdvanced",
        {
            "noise": [noise_id, 0],
            "guider": [guider_id, 0],
            "sampler": [sampler_id, 0],
            "sigmas": [sched_id, 0],
            "latent_image": [cond_id, 1],
        },
        "MiniMax H3 Joint AV Sampler",
    )

    v_dec_id = _add("VAEDecode", {"samples": [samp_id, 0], "vae": [v_vae_id, 0]}, "Decode MiniMax H3 Video Frames")
    _add("SaveImage", {"images": [v_dec_id, 0], "filename_prefix": filename_prefix}, "Save H3 REF2VA Frames")

    if save_native_audio:
        a_dec_id = _add("VAEDecodeAudio", {"samples": [samp_id, 0], "vae": [a_vae_id, 0]}, "Decode MiniMax H3 Stereo Audio")
        _add("SaveAudio", {"audio": [a_dec_id, 0], "filename_prefix": f"{filename_prefix}_audio"}, "Save H3 Native Audio")

    return wf
