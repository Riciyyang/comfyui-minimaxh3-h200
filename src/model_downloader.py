"""Unified ModelScope-only model downloader and lockfile verifier.

Strictly downloads ONLY from ModelScope official API endpoints:
  https://www.modelscope.cn/api/v1/models/<repo_id>/repo?Revision=<revision>&FilePath=<repo_path>
Supports resumable downloads, SHA-256 verification (distinguishing upstream vs local checksums),
atomic placement into PROJECT_ROOT/models, and strict fail-fast with ZERO fallback sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional

from src.env_isolation import configure_project_env
from src.network_guard import set_network_policy
from src.paths import atomic_write_json, ensure_within_project, get_project_root

MODELSCOPE_API_FILE_TMPL = (
    "https://www.modelscope.cn/api/v1/models/{repo_id}/repo?Revision={revision}&FilePath={file_path}"
)
MODELSCOPE_USER_AGENT = "modelscope/1.22.0 NovelToVideo-Downloader/1.0"
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB


class ModelMissingError(FileNotFoundError):
    """Raised when a required model entry or local file is missing (no fallback permitted)."""


class SourcePolicyError(PermissionError):
    """Raised when a lock entry violates the ModelScope-only source rule."""


class ChecksumMismatchError(RuntimeError):
    """Raised when downloaded or existing file SHA-256 does not match the lockfile."""


def get_lockfile_path() -> Path:
    return ensure_within_project(get_project_root() / "configs" / "models.lock.json")


def load_lockfile(lock_path: Optional[Path] = None) -> dict[str, Any]:
    path = lock_path or get_lockfile_path()
    if not path.exists():
        raise ModelMissingError(f"Model lockfile not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_lockfile(data: dict[str, Any], lock_path: Optional[Path] = None) -> None:
    path = lock_path or get_lockfile_path()
    # Merge updated entries onto latest on-disk lockfile to prevent overwriting concurrent additions
    if path.exists():
        try:
            disk = json.loads(path.read_text(encoding="utf-8"))
            by_id = {m["id"]: m for m in data.get("models", [])}
            merged_models = []
            seen = set()
            for m in disk.get("models", []):
                mid = m["id"]
                merged_models.append(by_id.get(mid, m))
                seen.add(mid)
            for m in data.get("models", []):
                if m["id"] not in seen:
                    merged_models.append(m)
            disk["models"] = merged_models
            data = disk
        except Exception:
            pass
    atomic_write_json(path, data, indent=2)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_entry_source(entry: dict[str, Any]) -> None:
    src = str(entry.get("source", "")).strip().lower()
    page = str(entry.get("modelscope_page", "")).strip()
    repo_id = str(entry.get("repo_id", "")).strip()
    if src != "modelscope":
        raise SourcePolicyError(f"Entry {entry.get('id')} has forbidden source={src!r}; only 'modelscope' allowed.")
    if not (page.startswith("https://www.modelscope.cn/models/") or page.startswith("https://modelscope.cn/models/")):
        raise SourcePolicyError(f"Entry {entry.get('id')} has invalid ModelScope page URL: {page!r}")
    if "/" not in repo_id or "huggingface" in repo_id.lower():
        raise SourcePolicyError(f"Entry {entry.get('id')} has invalid ModelScope repo_id: {repo_id!r}")


def _build_download_url(repo_id: str, revision: str, repo_path: str) -> str:
    return MODELSCOPE_API_FILE_TMPL.format(
        repo_id=repo_id,
        revision=urllib.parse.quote(revision, safe=""),
        file_path=urllib.parse.quote(repo_path, safe="/"),
    )


def resolve_model_path(model_id: str, *, require_exists: bool = True, lock_path: Optional[Path] = None) -> Path:
    """Resolve a locked model's local path. Never triggers network download or fallback."""
    lock = load_lockfile(lock_path)
    entries = {e["id"]: e for e in lock.get("models", [])}
    if model_id not in entries:
        raise ModelMissingError(
            f"Model ID '{model_id}' is not registered in configs/models.lock.json. Fallback download is prohibited."
        )
    entry = entries[model_id]
    _validate_entry_source(entry)
    rel_path = str(entry["target_relpath"]).replace("\\", "/")
    # Support RunPod Dual-Volume mode: read-only shared Global Volume models dir (NTV_MODELS_DIR=/workspace-global/models)
    ext_models_dir = (os.environ.get("NTV_MODELS_DIR") or "").strip()
    if ext_models_dir and rel_path.startswith("models/"):
        ext_candidate = Path(ext_models_dir).resolve() / rel_path[len("models/") :]
        if ext_candidate.is_file():
            return ext_candidate
    target = ensure_within_project(get_project_root() / rel_path)
    if require_exists and not target.is_file():
        raise ModelMissingError(
            f"Required model weight '{model_id}' is missing at {target}. "
            f"Run ModelScope downloader explicitly; fallback sources are prohibited."
        )
    return target


def download_entry(
    entry: dict[str, Any],
    *,
    force: bool = False,
    max_retries: int = 4,
    timeout: int = 60,
) -> dict[str, Any]:
    """Download and verify a single locked ModelScope file with resume and atomic placement."""
    _validate_entry_source(entry)
    root = get_project_root()
    target = ensure_within_project(root / entry["target_relpath"])
    target.parent.mkdir(parents=True, exist_ok=True)

    expected_size = entry.get("size_bytes")
    expected_sha = (entry.get("sha256_upstream") or "").strip().lower()

    # Check if already present and valid
    if target.is_file() and not force:
        actual_size = target.stat().st_size
        if expected_size and actual_size == expected_size:
            actual_sha = sha256_file(target)
            if not expected_sha or actual_sha == expected_sha:
                entry["sha256_local_verified"] = actual_sha
                entry["verification_status"] = "verified_upstream_sha256" if expected_sha else "verified_local_sha256"
                entry["verified_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                print(f"[SKIP-VERIFIED] {entry['id']} -> {entry['target_relpath']} ({actual_size:,} bytes)")
                return entry

    part_dir = ensure_within_project(root / "downloads")
    part_dir.mkdir(parents=True, exist_ok=True)
    safe_part_name = entry["id"].replace("/", "_").replace("\\", "_") + ".part"
    part_path = ensure_within_project(part_dir / safe_part_name, base_dir=part_dir)

    url = _build_download_url(entry["repo_id"], entry["revision"], entry["repo_path"])
    prev_policy = set_network_policy("modelscope_download")
    try:
        attempt = 0
        while attempt < max_retries:
            attempt += 1
            existing_bytes = part_path.stat().st_size if part_path.exists() else 0
            if expected_size and existing_bytes > expected_size:
                part_path.unlink(missing_ok=True)
                existing_bytes = 0

            headers = {"User-Agent": MODELSCOPE_USER_AGENT}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"

            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = resp.status
                    if existing_bytes > 0 and status == 200:
                        # Server ignored Range header; restart from 0
                        existing_bytes = 0
                    mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
                    total_header = resp.headers.get("Content-Length")
                    total_bytes = (
                        existing_bytes + int(total_header)
                        if total_header and status == 206
                        else (int(total_header) if total_header else expected_size or 0)
                    )
                    downloaded = existing_bytes
                    last_report = time.time()
                    print(
                        f"[DOWNLOAD] {entry['id']} from ModelScope ({entry['repo_id']} @ {entry['revision'][:12]}) "
                        f"resume={existing_bytes:,} / total={total_bytes:,} bytes"
                    )
                    with open(part_path, mode) as out_f:
                        while True:
                            chunk = resp.read(CHUNK_SIZE)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            downloaded += len(chunk)
                            now = time.time()
                            if now - last_report >= 5.0:
                                elapsed = max(now - t0, 0.001)
                                speed_mb = (downloaded - existing_bytes) / (1024 * 1024) / elapsed
                                pct = (downloaded / total_bytes * 100.0) if total_bytes else 0.0
                                print(
                                    f"  ... {entry['id']}: {downloaded / (1024*1024):.1f} MiB "
                                    f"({pct:.1f}%) @ {speed_mb:.1f} MiB/s",
                                    flush=True,
                                )
                                last_report = now
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                print(f"[WARN] Download attempt {attempt}/{max_retries} failed for {entry['id']}: {exc}")
                if attempt >= max_retries:
                    raise ModelMissingError(
                        f"Failed to download {entry['id']} from ModelScope after {max_retries} attempts: {exc}. "
                        f"No fallback source is permitted."
                    ) from exc
                time.sleep(min(2 * attempt, 10))
    finally:
        set_network_policy(prev_policy)

    actual_size = part_path.stat().st_size
    if expected_size and actual_size != expected_size:
        raise ChecksumMismatchError(
            f"Size mismatch for {entry['id']}: expected {expected_size}, got {actual_size}"
        )

    actual_sha = sha256_file(part_path)
    if expected_sha and actual_sha != expected_sha:
        part_path.unlink(missing_ok=True)
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {entry['id']}: expected upstream {expected_sha}, got {actual_sha}"
        )

    os.replace(part_path, target)
    entry["size_bytes"] = actual_size
    entry["sha256_local_verified"] = actual_sha
    if expected_sha:
        entry["verification_status"] = "verified_upstream_sha256"
    else:
        entry["sha256_local_first"] = actual_sha
        entry["verification_status"] = "verified_local_first_sha256"
    entry["verified_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[VERIFIED] {entry['id']} -> {entry['target_relpath']} (sha256={actual_sha[:16]}...)")
    return entry


def download_models(
    *,
    group: Optional[str] = None,
    model_ids: Optional[list[str]] = None,
    verify_only: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    configure_project_env()
    lock = load_lockfile()
    models = lock.get("models", [])
    selected = []
    for entry in models:
        if model_ids and entry["id"] not in model_ids:
            continue
        if group and entry.get("group") != group and group not in entry.get("groups", []):
            continue
        selected.append(entry)

    if model_ids:
        found_ids = {e["id"] for e in selected}
        missing = [mid for mid in model_ids if mid not in found_ids]
        if missing:
            raise ModelMissingError(f"Unknown model IDs not in lockfile: {missing}")

    summary = {"verified": [], "missing": [], "downloaded": []}
    for entry in selected:
        _validate_entry_source(entry)
        if verify_only:
            p = resolve_model_path(entry["id"], require_exists=True)
            sha = sha256_file(p)
            exp = (entry.get("sha256_upstream") or "").strip().lower()
            if exp and sha != exp:
                raise ChecksumMismatchError(f"{entry['id']} hash mismatch: {sha} != {exp}")
            summary["verified"].append(entry["id"])
        else:
            download_entry(entry, force=force)
            summary["downloaded"].append(entry["id"])
            save_lockfile(lock)

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="ModelScope-only model downloader & lockfile verifier")
    parser.add_argument("--group", help="Download/verify models in group (e.g. g1_minimal, g2_character, g4_audio)")
    parser.add_argument("--id", dest="ids", action="append", help="Specific model ID(s) from models.lock.json")
    parser.add_argument("--verify-only", action="store_true", help="Verify local files strictly offline (no download)")
    parser.add_argument("--force", action="store_true", help="Force re-download from ModelScope")
    args = parser.parse_args()

    res = download_models(group=args.group, model_ids=args.ids, verify_only=args.verify_only, force=args.force)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
