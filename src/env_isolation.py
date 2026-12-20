"""Project-internal environment isolation bootstrap and verification."""

from __future__ import annotations

import os
from pathlib import Path

from src.network_guard import install_network_guard
from src.paths import ensure_within_project, get_project_root

REQUIRED_DIR_ENV_VARS = {
    "TEMP": "temp",
    "TMP": "temp",
    "TMPDIR": "temp",
    "PIP_CACHE_DIR": "cache/pip",
    "UV_CACHE_DIR": "cache/uv",
    "XDG_CACHE_HOME": "cache/xdg",
    "MODELSCOPE_CACHE": "cache/modelscope",
    "TORCH_HOME": "cache/torch",
    "TORCH_EXTENSIONS_DIR": "cache/torch_extensions",
    "TORCHINDUCTOR_CACHE_DIR": "cache/torchinductor",
    "TRITON_CACHE_DIR": "cache/triton",
    "CUDA_CACHE_PATH": "cache/cuda",
    "PYTHONPYCACHEPREFIX": "cache/pycache",
    "HF_HOME": "cache/hf_disabled",
    "MPLCONFIGDIR": "cache/matplotlib",
}

REQUIRED_FLAG_ENV_VARS = {
    "PYTHONNOUSERSITE": "1",
    "PIP_NO_USER": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "DIFFUSERS_OFFLINE": "1",
}


def configure_project_env(policy: str | None = None) -> dict[str, str]:
    """Ensure all required isolation env vars are set inside PROJECT_ROOT and network guard is active."""
    root = get_project_root()
    os.environ["PROJECT_ROOT"] = str(root)
    applied: dict[str, str] = {"PROJECT_ROOT": str(root)}

    for key, rel in REQUIRED_DIR_ENV_VARS.items():
        p = ensure_within_project(root / rel)
        p.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(p)
        applied[key] = str(p)

    for key, val in REQUIRED_FLAG_ENV_VARS.items():
        os.environ[key] = val
        applied[key] = val

    install_network_guard(policy=policy)
    return applied


def verify_isolation() -> dict:
    """Verify all required environment variables point strictly inside PROJECT_ROOT."""
    root = get_project_root()
    errors: list[str] = []
    checked_dirs: dict[str, str] = {}
    checked_flags: dict[str, str] = {}

    for key in REQUIRED_DIR_ENV_VARS:
        val = os.environ.get(key)
        if not val:
            errors.append(f"Missing env var: {key}")
            continue
        try:
            resolved = ensure_within_project(val)
            checked_dirs[key] = str(resolved)
        except Exception as exc:
            errors.append(f"Env var {key}={val} escapes PROJECT_ROOT: {exc}")

    for key, expected in REQUIRED_FLAG_ENV_VARS.items():
        val = os.environ.get(key)
        checked_flags[key] = str(val)
        if val != expected:
            errors.append(f"Env var {key}={val!r}, expected {expected!r}")

    return {
        "ok": len(errors) == 0,
        "project_root": str(root),
        "checked_dirs": checked_dirs,
        "checked_flags": checked_flags,
        "errors": errors,
    }


def write_venv_sitecustomize(venv_dir: Path) -> Path:
    """Install sitecustomize.py inside a project venv so EVERY Python subprocess enforces isolation."""
    site_packages = ensure_within_project(venv_dir / "Lib" / "site-packages")
    site_packages.mkdir(parents=True, exist_ok=True)
    root = get_project_root()
    code = f'''"""Auto-loaded by project venv to enforce directory isolation and ModelScope-only network guard."""
import os
import sys

_PROJECT_ROOT = r"{root}"
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

os.environ.setdefault("PROJECT_ROOT", _PROJECT_ROOT)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

try:
    from src.network_guard import install_network_guard
    install_network_guard()
except Exception as _exc:
    sys.stderr.write(f"[sitecustomize] WARNING: failed to install network guard: {{_exc}}\\n")
'''
    target = ensure_within_project(site_packages / "sitecustomize.py")
    target.write_text(code, encoding="utf-8")
    return target
