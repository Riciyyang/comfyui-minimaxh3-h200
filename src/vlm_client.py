"""Local Qwen2.5-VL-3B-Instruct-GGUF vision-language client using portable llama-server inside PROJECT_ROOT.

Strictly enforces GPU concurrency=1 by starting on demand and stopping to release VRAM immediately after use.
All traffic is loopback-only (127.0.0.1).
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

from src.env_isolation import configure_project_env
from src.model_downloader import resolve_model_path
from src.paths import ensure_within_project, get_project_root


class VLMError(RuntimeError):
    """Raised when local VLM server fails to start or infer."""


class LocalVLMClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18190,
        ctx_size: int = 4096,
        n_gpu_layers: int = 99,
    ) -> None:
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.root = get_project_root()
        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None

    def _find_llama_server(self) -> Path:
        runtime_dir = ensure_within_project(self.root / "runtime" / "llama_cpp")
        for pat in ("llama-server.exe", "llama-server"):
            candidates = list(runtime_dir.rglob(pat))
            if candidates:
                return ensure_within_project(candidates[0])
        for sys_cand in (Path("/opt/llama_cpp/llama-server"), Path("/usr/local/bin/llama-server")):
            if sys_cand.is_file():
                return sys_cand
        raise VLMError(f"llama-server not found under {runtime_dir} or /opt/llama_cpp.")

    @classmethod
    def is_binary_available(cls) -> bool:
        try:
            cls()._find_llama_server()
            return True
        except Exception:
            return False

    def is_alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=3) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    return data.get("status") == "ok"
        except Exception:
            return False
        return False

    def start(self, startup_timeout: int = 90) -> None:
        configure_project_env(policy="runtime")
        if self.is_alive():
            return

        for p_try in (self.port, 18192, 28190, 0):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind((self.host, p_try))
                    self.port = int(s.getsockname()[1])
                    self.base_url = f"http://{self.host}:{self.port}"
                    break
            except OSError:
                continue

        exe = self._find_llama_server()
        model_path = resolve_model_path("qwen25_vl_3b_q4_k_m", require_exists=True)
        mmproj_path = resolve_model_path("qwen25_vl_3b_mmproj_q8_0", require_exists=True)
        log_path = ensure_within_project(self.root / "logs" / "vlm_server.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(exe),
            "-m", str(model_path),
            "--mmproj", str(mmproj_path),
            "--host", self.host,
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-ngl", str(self.n_gpu_layers),
            "--no-webui",
        ]

        env = os.environ.copy()
        self._log_file = open(log_path, "a", encoding="utf-8")
        self._log_file.write(f"\n=== Launching llama-server VLM at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        self._log_file.flush()

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(exe.parent),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
        )

        deadline = time.time() + startup_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise VLMError(f"llama-server exited prematurely (code={self._proc.returncode}). See {log_path}")
            if self.is_alive():
                return
            time.sleep(1.0)

        self.stop()
        raise VLMError(f"llama-server did not become healthy within {startup_timeout}s. See {log_path}")

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=10)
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

    def __enter__(self) -> "LocalVLMClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def ask_images(
        self,
        image_paths: list[Path],
        prompt: str,
        *,
        system_prompt: str = "You are a precise visual analyst. Follow instructions strictly and do not hallucinate unseen details.",
        max_tokens: int = 768,
        temperature: float = 0.1,
    ) -> str:
        if not self.is_alive():
            self.start()

        content: list[dict[str, Any]] = []
        for img_p in image_paths:
            p = ensure_within_project(img_p, allow_nonexistent=False)
            ext = p.suffix.lower().lstrip(".")
            mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        content.append({"type": "text", "text": prompt})

        body = {
            "model": "qwen2.5-vl-3b",
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.loads(r.read().decode("utf-8"))
        return res["choices"][0]["message"]["content"].strip()

    def ask_images_json(
        self,
        image_paths: list[Path],
        prompt: str,
        *,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        raw = self.ask_images(
            image_paths,
            prompt + "\nReturn ONLY a valid JSON object without markdown code fences.",
            max_tokens=max_tokens,
            temperature=0.05,
        )
        s = raw.strip()
        if s.startswith("```"):
            lines = s.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            s = "\n".join(lines).strip()
        start = s.find("{")
        end = s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise VLMError(f"VLM did not return a JSON object: {raw[:300]}")
        return json.loads(s[start : end + 1])
