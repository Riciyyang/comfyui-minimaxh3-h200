"""Strict project-root path confinement, reparse-point checks, and atomic I/O."""

from __future__ import annotations

import json
import os
import shutil
import stat
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Union

FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


class PathEscapeError(PermissionError):
    """Raised when a path attempts to escape PROJECT_ROOT via traversal, absolute path, symlink, or junction."""


def get_project_root() -> Path:
    env_root = os.environ.get("PROJECT_ROOT")
    if env_root:
        root = Path(env_root).resolve()
    else:
        root = Path(__file__).resolve().parent.parent
    return root


def _is_reparse_or_symlink(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)


def ensure_within_project(
    target: Union[str, Path],
    *,
    base_dir: Union[str, Path, None] = None,
    allow_nonexistent: bool = True,
    reject_reparse_points: bool = True,
) -> Path:
    """Resolve `target` and verify it stays strictly within PROJECT_ROOT (or NTV_MODELS_DIR in cloud dual-volume mode)."""
    root = get_project_root()
    root_real = Path(os.path.realpath(root))
    allowed_roots: list[Path] = [root_real]
    ext_models = (os.environ.get("NTV_MODELS_DIR") or "").strip()
    if base_dir is None and ext_models:
        ext_real = Path(os.path.realpath(ext_models))
        if ext_real not in allowed_roots:
            allowed_roots.append(ext_real)

    base = root_real if base_dir is None else Path(os.path.realpath(base_dir))

    try:
        common_base = Path(os.path.commonpath([str(root_real), str(base)]))
    except ValueError as exc:
        raise PathEscapeError(f"Base directory on different drive: {base}") from exc
    if common_base != root_real:
        raise PathEscapeError(f"Base directory outside PROJECT_ROOT: {base}")

    raw = Path(target)
    if raw.is_absolute():
        candidate = raw
    else:
        candidate = base / raw

    def _match_root(p: Path) -> Path | None:
        for ar in allowed_roots:
            try:
                if os.path.commonpath([str(ar).lower(), str(p).lower()]) == str(ar).lower():
                    return ar
            except ValueError:
                continue
        return None

    # Reject any symlink or Windows directory junction along the candidate path inside allowed roots
    if reject_reparse_points:
        norm_cand = Path(os.path.normpath(str(candidate)))
        matched_ar = _match_root(norm_cand)
        if matched_ar is None:
            raise PathEscapeError(f"Path escapes PROJECT_ROOT: {target} -> {norm_cand}")
        try:
            rel_parts = norm_cand.relative_to(matched_ar).parts
        except ValueError:
            rel_str = str(norm_cand)[len(str(matched_ar)):].lstrip("\\/")
            rel_parts = Path(rel_str).parts if rel_str else ()

        cur = matched_ar
        for part in rel_parts:
            cur = cur / part
            if cur.exists() or os.path.lexists(cur):
                if _is_reparse_or_symlink(cur):
                    raise PathEscapeError(f"Symlink or Windows junction forbidden inside PROJECT_ROOT: {cur}")

    resolved = Path(os.path.realpath(candidate))
    if _match_root(resolved) is None:
        raise PathEscapeError(f"Resolved path escapes PROJECT_ROOT: {target} -> {resolved}")

    if base != root_real:
        try:
            common_sub = Path(os.path.commonpath([str(base), str(resolved)]))
        except ValueError as exc:
            raise PathEscapeError(f"Resolved path escapes base_dir {base}: {resolved}") from exc
        if common_sub != base:
            raise PathEscapeError(f"Resolved path escapes base_dir {base}: {resolved}")

    if not allow_nonexistent and not resolved.exists():
        raise FileNotFoundError(f"Required project path does not exist: {resolved}")

    return resolved


def resolve_in_project(*parts: Union[str, Path]) -> Path:
    root = get_project_root()
    joined = root.joinpath(*parts)
    return ensure_within_project(joined)


def import_external_file_readonly(external_src: Union[str, Path], dest_rel_path: Union[str, Path]) -> Path:
    """Copy an external user-selected file read-only into PROJECT_ROOT via atomic write."""
    src_path = Path(external_src).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"External source file not found: {src_path}")
    dest = ensure_within_project(dest_rel_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".import_", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def safe_extract_zip(zip_path: Union[str, Path], dest_dir: Union[str, Path]) -> list[Path]:
    """Extract a ZIP archive safely into dest_dir, blocking Zip-Slip and symlinks."""
    dest = ensure_within_project(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            # Reject Unix symlinks stored in zip
            unix_mode = info.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise PathEscapeError(f"ZIP contains forbidden symlink member: {info.filename}")
            member_path = Path(info.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise PathEscapeError(f"ZIP member attempts path traversal: {info.filename}")
            target = ensure_within_project(dest / member_path, base_dir=dest)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f:
                    data = src_f.read()
                atomic_write_bytes(target, data)
                extracted.append(target)
    return extracted


def safe_extract_tar(tar_path: Union[str, Path], dest_dir: Union[str, Path]) -> list[Path]:
    """Extract a TAR archive safely into dest_dir, blocking traversal and links."""
    dest = ensure_within_project(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise PathEscapeError(f"TAR contains forbidden link member: {member.name}")
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise PathEscapeError(f"TAR member attempts path traversal: {member.name}")
            target = ensure_within_project(dest / member_path, base_dir=dest)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                f = tf.extractfile(member)
                if f is not None:
                    atomic_write_bytes(target, f.read())
                    extracted.append(target)
    return extracted


def atomic_write_bytes(path: Union[str, Path], content: bytes) -> Path:
    dest = ensure_within_project(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def atomic_write_text(path: Union[str, Path], text: str, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Union[str, Path], data: Any, indent: int = 2) -> Path:
    text = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
    return atomic_write_text(path, text, encoding="utf-8")
