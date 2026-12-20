"""Fast resumable ModelScope downloader for RunPod Multi-GPU (H200/B300/A100/5090/4090) MiniMax-H3 + support models.

Automatically downloads into NTV_MODELS_DIR (/workspace-global/models in Dual-Volume mode)
or ${PROJECT_ROOT}/models (single Network Volume mode), using 16-connection aria2c resume + SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
EXT_MODELS = (os.environ.get("NTV_MODELS_DIR") or "").strip()
MODELS_TARGET = Path(EXT_MODELS).resolve() if EXT_MODELS else (ROOT / "models")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def modelscope_resolve_url(repo_id: str, revision: str, repo_path: str) -> str:
    encoded = urllib.parse.quote(repo_path, safe="/")
    return f"https://www.modelscope.cn/models/{repo_id}/resolve/{revision}/{encoded}"


def detect_gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return 0


def resolve_auto_groups() -> set[str]:
    vram = detect_gpu_vram_mib()
    if vram >= 70000:
        print(f"[H200-DL] Auto-detected {vram} MiB GPU -> selecting full BF16 MiniMax-H3 (h200_core,support)")
        return {"h200_core", "support"}
    if vram >= 30000:
        print(f"[H200-DL] Auto-detected {vram} MiB GPU -> selecting pruned FP8 MiniMax-H3 (gpu_32g,h200_turbo,support)")
        return {"gpu_32g", "h200_turbo", "support"}
    if vram >= 20000:
        print(f"[H200-DL] Auto-detected {vram} MiB GPU -> selecting pruned W6A8 MiniMax-H3 (gpu_24g,h200_turbo,support)")
        return {"gpu_24g", "h200_turbo", "support"}
    print(f"[H200-DL] Auto-detected {vram} MiB GPU -> selecting Wan2.2 + support models")
    return {"support", "wan22"}


def download_with_aria2(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    aria2 = shutil.which("aria2c")
    if aria2:
        cmd = [
            aria2,
            "-x", "16",
            "-s", "16",
            "-k", "8M",
            "-c",
            "--file-allocation=none",
            "--summary-interval=10",
            "--dir", str(dst.parent),
            "--out", dst.name,
            url,
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0:
            return
        print(f"[WARN] aria2c exited with {res.returncode}, falling back to curl -C -")
    cmd = ["curl", "-L", "-C", "-", "--retry", "5", "-o", str(dst), url]
    subprocess.run(cmd, check=True)


def load_entries(selected_groups: set[str]) -> list[dict]:
    seen: set[str] = set()
    entries: list[dict] = []
    h200_lock = ROOT / "configs" / "models_h200_minimax_h3.lock.json"
    base_lock = ROOT / "configs" / "models.lock.json"

    if h200_lock.is_file():
        data = json.loads(h200_lock.read_text(encoding="utf-8"))
        for m in data.get("models", []):
            groups = set(m.get("groups", [])) | {m.get("group", "")}
            if "all" in selected_groups or (groups & selected_groups):
                if m["id"] not in seen:
                    seen.add(m["id"])
                    entries.append(m)
            # Ensure audio VAE + 8step turbo LoRA are included when gpu_32g or gpu_24g is requested
            if ({"gpu_32g", "gpu_24g"} & selected_groups) and m["id"] in (
                "minimax_h3_audio_vae_fp32",
                "minimax_h3_fl2v_turbo_8step_lora",
            ):
                if m["id"] not in seen:
                    seen.add(m["id"])
                    entries.append(m)

    if ("support" in selected_groups or "all" in selected_groups) and base_lock.is_file():
        data = json.loads(base_lock.read_text(encoding="utf-8"))
        skip_wan = {"wan22_ti2v_5b_q5_k_m", "wan22_umt5_xxl_fp8", "wan22_5b_vae"}
        for m in data.get("models", []):
            if m["id"] in skip_wan and "wan22" not in selected_groups:
                continue
            if m["id"] not in seen:
                seen.add(m["id"])
                entries.append(m)
    return entries


def target_path_for(relpath: str) -> Path:
    norm = relpath.replace("\\", "/")
    if norm.startswith("models/"):
        return MODELS_TARGET / norm[len("models/") :]
    return ROOT / norm


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MiniMax-H3 (H200 BF16 / 5090 FP8 / 4090 W6A8) + support models from ModelScope.")
    parser.add_argument(
        "--groups",
        default="auto",
        help="Groups: auto (detect GPU VRAM), h200_core (~117GB BF16), gpu_32g (~39GB FP8+NVFP4), gpu_24g (~34GB W6A8+NVFP4), h200_ref2v (+62GB REF2VA BF16), support (~18GB RealVisXL/TTS/CodeFormer/DWPose/MuseTalk), all",
    )
    parser.add_argument("--skip-sha256", action="store_true", help="Skip SHA-256 verification on existing matching-size files")
    args = parser.parse_args()

    raw_groups = {g.strip() for g in args.groups.split(",") if g.strip()}
    selected = resolve_auto_groups() if "auto" in raw_groups else raw_groups
    entries = load_entries(selected)
    total_gb = sum(int(e.get("size_bytes", 0)) for e in entries) / (1024**3)
    print(f"[H200-DL] PROJECT_ROOT  = {ROOT}")
    print(f"[H200-DL] MODELS_TARGET = {MODELS_TARGET}")
    print(f"[H200-DL] Selected {len(entries)} files (~{total_gb:.1f} GB total) for groups={sorted(selected)}")

    for idx, m in enumerate(entries, start=1):
        dst = target_path_for(m["target_relpath"])
        expected_sz = int(m.get("size_bytes", 0))
        expected_sha = m.get("sha256_upstream") or ""
        if dst.is_file() and (expected_sz == 0 or dst.stat().st_size == expected_sz):
            if args.skip_sha256 or not expected_sha:
                print(f"[{idx}/{len(entries)}] SKIP (present, size OK): {m['id']}")
                continue
            if sha256_file(dst) == expected_sha:
                print(f"[{idx}/{len(entries)}] SKIP (SHA-256 verified): {m['id']}")
                continue
            print(f"[{idx}/{len(entries)}] Re-downloading mismatched file: {m['id']}")

        url = modelscope_resolve_url(m["repo_id"], m.get("revision", "master"), m["repo_path"])
        print(f"[{idx}/{len(entries)}] Downloading {m['id']} ({expected_sz / (1024**3):.2f} GB) -> {dst}")
        download_with_aria2(url, dst)
        if expected_sha and not args.skip_sha256:
            got = sha256_file(dst)
            if got != expected_sha:
                raise RuntimeError(f"SHA-256 mismatch for {m['id']}: got {got}, expected {expected_sha}")
            print(f"    [VERIFIED] {m['id']} sha256={got[:16]}...")

    print(f"[H200-DL] All selected models are ready in {MODELS_TARGET}!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
