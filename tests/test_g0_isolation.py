"""G0 Acceptance Tests: directory isolation, escape protection, ModelScope-only lock, and no-fallback."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env_isolation import configure_project_env, verify_isolation
from src.model_downloader import (
    ModelMissingError,
    SourcePolicyError,
    _validate_entry_source,
    load_lockfile,
    resolve_model_path,
)
from src.network_guard import NetworkPolicyError, read_audit_events, set_network_policy
from src.paths import PathEscapeError, ensure_within_project, get_project_root, safe_extract_zip


class TestG0IsolationAndModelPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_project_env(policy="runtime")

    def test_01_env_isolation_all_inside_project(self) -> None:
        report = verify_isolation()
        self.assertTrue(report["ok"], msg=f"Isolation check failed: {report['errors']}")
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")
        self.assertEqual(os.environ.get("PYTHONNOUSERSITE"), "1")

    def test_02_path_traversal_and_absolute_escape_blocked(self) -> None:
        with self.assertRaises(PathEscapeError):
            ensure_within_project("../outside_escape.txt")
        with self.assertRaises(PathEscapeError):
            ensure_within_project(r"C:\Windows\Temp\escape.txt")
        with self.assertRaises(PathEscapeError):
            ensure_within_project(get_project_root().parent / "sibling_escape.txt")

    def test_03_windows_junction_escape_blocked(self) -> None:
        temp_dir = ensure_within_project("temp")
        junc = temp_dir / "_g0_test_junction"
        if junc.exists() or os.path.lexists(junc):
            subprocess.run(["cmd", "/c", "rmdir", str(junc)], check=False)
        # Create a Windows directory junction pointing OUTSIDE PROJECT_ROOT
        outside_target = Path(r"C:\Windows\System32")
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(outside_target)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=f"Failed to create test junction: {res.stderr}")
        try:
            with self.assertRaises(PathEscapeError):
                ensure_within_project(junc / "drivers")
        finally:
            subprocess.run(["cmd", "/c", "rmdir", str(junc)], check=False)

    def test_04_zip_slip_blocked(self) -> None:
        temp_dir = ensure_within_project("temp")
        bad_zip = temp_dir / "_g0_zip_slip.zip"
        extract_dir = temp_dir / "_g0_zip_extract"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../../evil_escape.txt", "blocked")
        try:
            with self.assertRaises(PathEscapeError):
                safe_extract_zip(bad_zip, extract_dir)
        finally:
            bad_zip.unlink(missing_ok=True)

    def test_05_huggingface_hard_blocked_in_all_modes(self) -> None:
        for mode in ("runtime", "modelscope_download", "install"):
            prev = set_network_policy(mode)
            try:
                for forbidden_host in ("huggingface.co", "cdn-lfs.huggingface.co", "hf-mirror.com", "civitai.com"):
                    with self.assertRaises(NetworkPolicyError, msg=f"{forbidden_host} must be blocked in {mode}"):
                        socket.getaddrinfo(forbidden_host, 443)
            finally:
                set_network_policy(prev)

        with self.assertRaises(NetworkPolicyError):
            urllib.request.urlopen("https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0", timeout=2)

    def test_06_lockfile_strictly_modelscope(self) -> None:
        lock = load_lockfile()
        self.assertEqual(lock["policy"]["allowed_source"], "modelscope")
        self.assertGreaterEqual(len(lock["models"]), 10)
        for entry in lock["models"]:
            _validate_entry_source(entry)
            ensure_within_project(entry["target_relpath"])

        # Fake HuggingFace entry must fail policy check
        with self.assertRaises(SourcePolicyError):
            _validate_entry_source(
                {
                    "id": "evil_hf",
                    "source": "huggingface",
                    "repo_id": "stabilityai/sdxl",
                    "modelscope_page": "https://huggingface.co/stabilityai/sdxl",
                }
            )

    def test_07_missing_model_fails_explicitly_without_network_fallback(self) -> None:
        prev = set_network_policy("runtime")
        before_events = len(read_audit_events())
        try:
            with self.assertRaises(ModelMissingError):
                resolve_model_path("nonexistent_test_model_xyz", require_exists=True)
            # Also test a registered model whose local file is intentionally absent (using temporary lockfile)
            tmp_lock = ensure_within_project(get_project_root() / "temp" / "_g0_missing_lock.json")
            tmp_lock.write_text(
                '{"policy":{"allowed_source":"modelscope"},"models":[{"id":"deliberately_missing_weight",'
                '"source":"modelscope","repo_id":"stabilityai/stable-diffusion-xl-base-1.0",'
                '"modelscope_page":"https://www.modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0",'
                '"target_relpath":"models/checkpoints/_does_not_exist_weight.safetensors"}]}',
                encoding="utf-8",
            )
            try:
                with self.assertRaises(ModelMissingError):
                    resolve_model_path("deliberately_missing_weight", require_exists=True, lock_path=tmp_lock)
            finally:
                tmp_lock.unlink(missing_ok=True)
            after_events = read_audit_events(since_count=before_events)
            self.assertEqual(
                len(after_events),
                0,
                msg=f"Missing model check must NOT trigger any outbound network request; got: {after_events}",
            )
        finally:
            set_network_policy(prev)


if __name__ == "__main__":
    unittest.main(verbosity=2)
