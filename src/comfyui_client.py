"""ComfyUI local server lifecycle manager and HTTP API client (strictly 127.0.0.1 & project-internal)."""

from __future__ import annotations

import json
import mimetypes
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

from src.env_isolation import configure_project_env
from src.gpu_monitor import query_gpu_stats
from src.paths import atomic_write_bytes, ensure_within_project, get_project_root


class ComfyUIError(RuntimeError):
    """Raised when ComfyUI fails to start or execute a workflow."""


class ComfyUIOOMError(ComfyUIError):
    """Raised specifically when ComfyUI reports CUDA Out-of-Memory."""


def _find_free_port(host: str = "127.0.0.1", preferred: int = 18188) -> int:
    for port in (preferred, 18189, 18191, 28188, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((host, port))
                return int(s.getsockname()[1])
        except OSError:
            continue
    raise ComfyUIError("Could not bind any free loopback port for ComfyUI")


class ComfyUIClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18188,
        vram_mode: str = "normalvram",
        extra_args: Optional[list[str]] = None,
    ) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError(f"ComfyUI must bind only to loopback, got {host!r}")
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self.vram_mode = vram_mode
        self.extra_args = extra_args or []
        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None
        self.root = get_project_root()

    def is_alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/system_stats", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def start(self, startup_timeout: int = 120) -> dict[str, Any]:
        configure_project_env(policy="runtime")
        if self.is_alive():
            return self.get_system_stats()

        self.port = _find_free_port(self.host, self.port)
        self.base_url = f"http://{self.host}:{self.port}"

        venv_win = self.root / "envs" / "comfyui" / "Scripts" / "python.exe"
        venv_lin = self.root / "envs" / "comfyui" / "bin" / "python"
        docker_py = Path("/opt/venv_comfyui/bin/python")
        if venv_win.is_file():
            venv_py = ensure_within_project(venv_win)
        elif venv_lin.is_file():
            venv_py = ensure_within_project(venv_lin)
        elif docker_py.is_file():
            venv_py = docker_py
        else:
            venv_py = Path(sys.executable)
        comfy_main = ensure_within_project(self.root / "ComfyUI" / "main.py")
        extra_yaml = ensure_within_project(self.root / "configs" / "comfyui_extra_model_paths.yaml")
        in_dir = ensure_within_project(self.root / "temp" / "comfy_input")
        out_dir = ensure_within_project(self.root / "outputs" / "comfy_raw")
        tmp_dir = ensure_within_project(self.root / "temp" / "comfy_temp")
        user_dir = ensure_within_project(self.root / "configs" / "comfy_user")
        log_path = ensure_within_project(self.root / "logs" / "comfyui_server.log")

        for d in (in_dir, out_dir, tmp_dir, user_dir, log_path.parent):
            d.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(venv_py),
            str(comfy_main),
            "--listen", self.host,
            "--port", str(self.port),
            "--models-directory", str(ensure_within_project(self.root / "models")),
            "--extra-model-paths-config", str(extra_yaml),
            "--input-directory", str(in_dir),
            "--output-directory", str(out_dir),
            "--temp-directory", str(tmp_dir),
            "--user-directory", str(user_dir),
            "--disable-auto-launch",
            "--offline",
            "--disable-api-nodes",
            "--disable-partner-nodes",
            "--max-concurrent-workflows", "1",
        ]
        eff_vram = (self.vram_mode or "").strip().lower()
        gpu_vram = query_gpu_stats().get("vram_total_mib", 0.0)
        if eff_vram in ("", "auto") or (gpu_vram >= 110000 and eff_vram == "normalvram"):
            eff_vram = "highvram" if gpu_vram >= 110000 else "normalvram"
        if eff_vram in ("lowvram", "novram", "highvram", "gpu-only", "cpu"):
            cmd.append(f"--{eff_vram}")
        on_cloud_volume = bool((os.environ.get("NTV_MODELS_DIR") or "").strip()) or os.path.isdir("/workspace-global")
        if eff_vram in ("highvram", "gpu-only") or on_cloud_volume:
            cmd.append("--disable-dynamic-vram")
        # Cloud Global Volume / FUSE filesystems thrash catastrophically under safetensors mmap random page-faults
        if on_cloud_volume:
            cmd.append("--disable-mmap")
        cmd.extend(self.extra_args)

        env = os.environ.copy()
        env["NTV_NETWORK_POLICY"] = "runtime"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTHONUTF8"] = "1"

        self._log_file = open(log_path, "a", encoding="utf-8")
        self._log_file.write(f"\n=== Launching ComfyUI at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        self._log_file.flush()

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.root / "ComfyUI"),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
        )

        deadline = time.time() + startup_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise ComfyUIError(
                    f"ComfyUI exited prematurely with code {self._proc.returncode}. See {log_path}"
                )
            if self.is_alive():
                return self.get_system_stats()
            time.sleep(1.0)

        self.stop()
        raise ComfyUIError(f"ComfyUI did not become ready within {startup_timeout}s. See {log_path}")

    def stop(self) -> None:
        if self.is_alive():
            try:
                self.free_vram()
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=15)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
                except Exception:
                    pass
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def free_vram(self) -> None:
        """Ask ComfyUI to unload models and free GPU VRAM + cache."""
        payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/free",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()

    def get_system_stats(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/system_stats", timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    def get_object_info(self, node_class: Optional[str] = None) -> dict[str, Any]:
        url = f"{self.base_url}/object_info"
        if node_class:
            url += "/" + urllib.parse.quote(node_class, safe="")
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def upload_image(
        self,
        image_path: Path,
        *,
        overwrite: bool = True,
        subfolder: str = "",
        upload_name: Optional[str] = None,
    ) -> str:
        src = ensure_within_project(image_path, allow_nonexistent=False)
        boundary = f"----NTVBoundary{uuid.uuid4().hex}"
        mime = mimetypes.guess_type(str(src))[0] or "image/png"
        data = src.read_bytes()
        fname = upload_name or src.name

        parts: list[bytes] = []
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{fname}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
            f"{'true' if overwrite else 'false'}\r\n".encode("utf-8")
        )
        if subfolder:
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="subfolder"\r\n\r\n'
                f"{subfolder}\r\n".encode("utf-8")
            )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        req = urllib.request.Request(
            f"{self.base_url}/upload/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            res = json.loads(r.read().decode("utf-8"))
        name = res.get("name", src.name)
        sub = res.get("subfolder", "")
        return f"{sub}/{name}" if sub else name

    def queue_prompt(self, workflow_api: dict[str, Any], client_id: Optional[str] = None) -> str:
        cid = client_id or uuid.uuid4().hex
        payload = json.dumps({"prompt": workflow_api, "client_id": cid}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/prompt",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                res = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise ComfyUIError(f"ComfyUI /prompt HTTP {exc.code}: {err_body}") from exc
        if res.get("node_errors"):
            raise ComfyUIError(f"ComfyUI node validation errors: {json.dumps(res['node_errors'], ensure_ascii=False)}")
        return res["prompt_id"]

    def wait_for_prompt(self, prompt_id: str, timeout_sec: int = 1200, poll_sec: float = 1.0) -> dict[str, Any]:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise ComfyUIError(f"ComfyUI crashed during execution (exit={self._proc.returncode})")
            try:
                with urllib.request.urlopen(f"{self.base_url}/history/{prompt_id}", timeout=15) as r:
                    hist = json.loads(r.read().decode("utf-8"))
            except Exception:
                time.sleep(poll_sec)
                continue

            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                status_str = status.get("status_str", "")
                messages = status.get("messages", [])
                if status_str == "error":
                    msg_text = json.dumps(messages, ensure_ascii=False)
                    if "OutOfMemoryError" in msg_text or "CUDA out of memory" in msg_text:
                        raise ComfyUIOOMError(f"ComfyUI CUDA OOM on prompt {prompt_id}: {msg_text}")
                    raise ComfyUIError(f"ComfyUI execution error on prompt {prompt_id}: {msg_text}")
                if status.get("completed", False) or entry.get("outputs"):
                    return entry
            time.sleep(poll_sec)

        raise ComfyUIError(f"ComfyUI prompt {prompt_id} timed out after {timeout_sec}s")

    def download_output_file(
        self,
        filename: str,
        dest_path: Path,
        *,
        subfolder: str = "",
        file_type: str = "output",
    ) -> Path:
        params = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder, "type": file_type})
        with urllib.request.urlopen(f"{self.base_url}/view?{params}", timeout=60) as r:
            raw = r.read()
        return atomic_write_bytes(dest_path, raw)

    def run_workflow(
        self,
        workflow_api: dict[str, Any],
        output_dir: Path,
        *,
        timeout_sec: int = 1200,
    ) -> dict[str, Any]:
        """Queue workflow, wait for completion, and save all output images/videos into output_dir."""
        out_root = ensure_within_project(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        prompt_id = self.queue_prompt(workflow_api)
        entry = self.wait_for_prompt(prompt_id, timeout_sec=timeout_sec)

        saved_files: list[str] = []
        outputs = entry.get("outputs", {})
        for node_id, node_out in outputs.items():
            for media_key in ("images", "videos", "gifs", "audio"):
                for item in node_out.get(media_key, []):
                    fname = item["filename"]
                    sub = item.get("subfolder", "")
                    ftype = item.get("type", "output")
                    dest = ensure_within_project(out_root / fname, base_dir=out_root)
                    self.download_output_file(fname, dest, subfolder=sub, file_type=ftype)
                    saved_files.append(str(dest))

        return {
            "prompt_id": prompt_id,
            "saved_files": saved_files,
            "outputs": outputs,
            "status": entry.get("status", {}),
        }
