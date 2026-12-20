"""Character asset registry, versioning, manifest loading, and self-contained bundle export (Workflow A <-> Workflow B)."""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

from src.model_downloader import sha256_file
from src.paths import atomic_write_json, ensure_within_project, get_project_root


def get_characters_root() -> Path:
    p = ensure_within_project(get_project_root() / "assets" / "characters")
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_character_assets() -> list[dict[str, Any]]:
    root = get_characters_root()
    results: list[dict[str, Any]] = []
    for char_dir in sorted(root.iterdir()):
        if not char_dir.is_dir():
            continue
        versions = sorted([v.name for v in char_dir.iterdir() if v.is_dir() and (v / "manifest.json").is_file()])
        if not versions:
            continue
        latest = versions[-1]
        manifest = json.loads((char_dir / latest / "manifest.json").read_text(encoding="utf-8"))
        results.append(
            {
                "character_id": char_dir.name,
                "name": manifest.get("name", char_dir.name),
                "aliases": manifest.get("aliases", []),
                "latest_version": latest,
                "versions": versions,
                "trigger_word": manifest.get("trigger_word"),
                "recommended_lora_strength": manifest.get("recommended_lora_strength", 0.75),
                "experimental": manifest.get("experimental", False),
                "source_origin": manifest.get("source_origin", "unknown"),
                "voice": manifest.get("voice", {}),
            }
        )
    return results


def load_character_asset(character_id: str, version: str = "latest") -> dict[str, Any]:
    """Load a published character asset by ID (and optional version) in any fresh process."""
    char_dir = ensure_within_project(get_characters_root() / character_id)
    if not char_dir.is_dir():
        raise FileNotFoundError(f"Character asset ID '{character_id}' not found under {get_characters_root()}")

    if version == "latest":
        versions = sorted([v.name for v in char_dir.iterdir() if v.is_dir() and (v / "manifest.json").is_file()])
        if not versions:
            raise FileNotFoundError(f"No published versions found for character '{character_id}'")
        version = versions[-1]

    ver_dir = ensure_within_project(char_dir / version, base_dir=char_dir)
    manifest_path = ensure_within_project(ver_dir / "manifest.json", base_dir=ver_dir)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Character manifest missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["_asset_dir"] = str(ver_dir)

    # Resolve absolute in-project paths for key files
    root = get_project_root()
    if manifest.get("lora", {}).get("relpath"):
        manifest["_lora_abs"] = str(ensure_within_project(root / manifest["lora"]["relpath"]))
    if manifest.get("lora", {}).get("comfy_lora_relpath"):
        manifest["_comfy_lora_abs"] = str(ensure_within_project(root / manifest["lora"]["comfy_lora_relpath"]))
    if manifest.get("lora", {}).get("comfy_name"):
        cname = str(manifest["lora"]["comfy_name"])
        manifest["lora"]["comfy_name"] = cname.replace("\\", "/") if os.sep == "/" else cname.replace("/", "\\")
    refs_abs = {}
    for k, rel in manifest.get("references", {}).items():
        if rel:
            refs_abs[k] = str(ensure_within_project(root / rel))
    manifest["_references_abs"] = refs_abs

    profile_rel = manifest.get("profile_relpath")
    if profile_rel:
        prof_path = ensure_within_project(root / profile_rel)
        if prof_path.is_file():
            manifest["profile"] = json.loads(prof_path.read_text(encoding="utf-8"))

    return manifest


def publish_character_asset(
    *,
    character_id: str,
    version: str,
    name: str,
    aliases: list[str],
    trigger_word: str,
    source_origin: str,
    original_files: list[Path],
    view_files: dict[str, Path],
    profile: dict[str, Any],
    lora_file: Path,
    base_model_id: str,
    base_model_sha256: str,
    training_config: dict[str, Any],
    dataset_index: dict[str, Any],
    validation_report: dict[str, Any],
    recommended_lora_strength: float,
    voice_config: Optional[dict[str, Any]] = None,
    experimental: bool = False,
) -> dict[str, Any]:
    """Publish an immutable versioned character asset directory and mirror LoRA into models/loras for ComfyUI."""
    root = get_project_root()
    ver_dir = ensure_within_project(get_characters_root() / character_id / version)
    for sub in ("originals", "views", "references", "lora", "validation"):
        (ver_dir / sub).mkdir(parents=True, exist_ok=True)

    orig_rels: list[str] = []
    for src in original_files:
        s = ensure_within_project(src, allow_nonexistent=False)
        dst = ensure_within_project(ver_dir / "originals" / s.name, base_dir=ver_dir)
        if s.resolve() != dst.resolve():
            shutil.copy2(s, dst)
        orig_rels.append(str(dst.relative_to(root)).replace("\\", "/"))

    ref_rels: dict[str, str] = {}
    for view_key, src in view_files.items():
        s = ensure_within_project(src, allow_nonexistent=False)
        dst_view = ensure_within_project(ver_dir / "views" / f"{view_key}{s.suffix}", base_dir=ver_dir)
        if s.resolve() != dst_view.resolve():
            shutil.copy2(s, dst_view)
        dst_ref = ensure_within_project(ver_dir / "references" / f"{view_key}{s.suffix}", base_dir=ver_dir)
        shutil.copy2(dst_view, dst_ref)
        ref_rels[view_key] = str(dst_ref.relative_to(root)).replace("\\", "/")

    # Copy LoRA into asset directory AND into models/loras/characters/<id>_<version>.safetensors for ComfyUI
    src_lora = ensure_within_project(lora_file, allow_nonexistent=False)
    lora_name = f"{character_id}_{version}.safetensors"
    dst_lora = ensure_within_project(ver_dir / "lora" / lora_name, base_dir=ver_dir)
    if src_lora.resolve() != dst_lora.resolve():
        shutil.copy2(src_lora, dst_lora)
    lora_sha = sha256_file(dst_lora)

    comfy_lora_dir = ensure_within_project(root / "models" / "loras" / "characters")
    comfy_lora_dir.mkdir(parents=True, exist_ok=True)
    comfy_lora_dst = ensure_within_project(comfy_lora_dir / lora_name, base_dir=comfy_lora_dir)
    shutil.copy2(dst_lora, comfy_lora_dst)

    # Save profile, training config, dataset index, validation report, voice config
    profile_path = atomic_write_json(ver_dir / "character.json", profile)
    train_cfg_path = atomic_write_json(ver_dir / "training_config.json", training_config)
    ds_idx_path = atomic_write_json(ver_dir / "dataset_index.json", dataset_index)
    val_path = atomic_write_json(ver_dir / "validation" / "validation_report.json", validation_report)
    voice_cfg = voice_config or {"engine": "Qwen3-TTS-12Hz-0.6B-CustomVoice", "speaker": "Vivian", "language": "Chinese"}
    voice_path = atomic_write_json(ver_dir / "voice.json", voice_cfg)

    manifest = {
        "schema_version": "1.0.0",
        "character_id": character_id,
        "version": version,
        "name": name,
        "aliases": aliases,
        "trigger_word": trigger_word,
        "source_origin": source_origin,
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "experimental": experimental,
        "recommended_lora_strength": recommended_lora_strength,
        "originals": orig_rels,
        "references": ref_rels,
        "profile_relpath": str(profile_path.relative_to(root)).replace("\\", "/"),
        "training_config_relpath": str(train_cfg_path.relative_to(root)).replace("\\", "/"),
        "dataset_index_relpath": str(ds_idx_path.relative_to(root)).replace("\\", "/"),
        "validation_report_relpath": str(val_path.relative_to(root)).replace("\\", "/"),
        "voice_relpath": str(voice_path.relative_to(root)).replace("\\", "/"),
        "voice": voice_cfg,
        "lora": {
            "filename": lora_name,
            "comfy_name": f"characters\\{lora_name}" if shutil.os.name == "nt" else f"characters/{lora_name}",
            "relpath": str(dst_lora.relative_to(root)).replace("\\", "/"),
            "comfy_lora_relpath": str(comfy_lora_dst.relative_to(root)).replace("\\", "/"),
            "size_bytes": dst_lora.stat().st_size,
            "sha256": lora_sha,
            "base_model_id": base_model_id,
            "base_model_sha256": base_model_sha256,
            "architecture": "SDXL-1.0-LoRA",
            "compatible_with_wan": False,
        },
    }
    atomic_write_json(ver_dir / "manifest.json", manifest)
    return load_character_asset(character_id, version)


def export_character_bundle(character_id: str, version: str = "latest", out_zip: Optional[Path] = None) -> Path:
    """Export a self-contained ZIP package of the character asset inside PROJECT_ROOT/outputs/exports."""
    asset = load_character_asset(character_id, version)
    ver = asset["version"]
    ver_dir = Path(asset["_asset_dir"])
    root = get_project_root()
    if out_zip is None:
        out_zip = ensure_within_project(root / "outputs" / "exports" / f"{character_id}_{ver}_bundle.zip")
    else:
        out_zip = ensure_within_project(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    tmp_zip = out_zip.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(ver_dir.rglob("*")):
                if item.is_file():
                    arcname = f"{character_id}/{ver}/" + str(item.relative_to(ver_dir)).replace("\\", "/")
                    zf.write(item, arcname)
        tmp_zip.replace(out_zip)
    finally:
        tmp_zip.unlink(missing_ok=True)
    return out_zip
