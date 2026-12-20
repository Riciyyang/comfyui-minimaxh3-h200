"""Process-level outbound network guard and audit logger.

Hard-blocks Hugging Face, hf-mirror, Civitai, and unauthorized model hosts in ALL modes.
In 'runtime' mode, allows only loopback (127.0.0.1/localhost/::1) and the authorized MiniMax API host.
In 'modelscope_download' mode, allows loopback + ModelScope official domains.
In 'install' mode, allows software package indices while still hard-blocking Hugging Face & other model hosts.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

from src.paths import ensure_within_project, get_project_root

HARD_BLOCKED_SUFFIXES = (
    "huggingface.co",
    "hf.co",
    "hf-mirror.com",
    "civitai.com",
    "modeldownload.com",
)

LOOPBACK_HOSTS = {
    "127.0.0.1",
    "localhost",
    "::1",
    "0.0.0.0",
}

MODELSCOPE_ALLOWED_SUFFIXES = (
    "modelscope.cn",
    "aliyuncs.com",
)

DEFAULT_LLM_API_HOSTS = {
    "api.deepseek.com",
    "dashscope.aliyuncs.com",
    "api.minimax.chat",
    "api.minimaxi.com",
    "api.minimax.io",
}

_INSTALLED = False
_LOCK = threading.Lock()
_ORIG_GETADDRINFO = socket.getaddrinfo
_ORIG_CREATE_CONN = socket.create_connection
_ORIG_HTTP_CONNECT = http.client.HTTPConnection.connect
_ORIG_HTTPS_CONNECT = http.client.HTTPSConnection.connect
_ORIG_HTTP_SET_TUNNEL = http.client.HTTPConnection.set_tunnel
_ORIG_HTTP_REQUEST = http.client.HTTPConnection.request
_ORIG_OPENER_OPEN = urllib.request.OpenerDirector.open


class NetworkPolicyError(RuntimeError):
    """Raised when an outbound connection violates the ModelScope-only / offline policy."""


def _normalize_host(host: Optional[str]) -> str:
    if not host:
        return ""
    h = str(host).strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    return h


def _matches_suffix(host: str, suffixes: tuple[str, ...]) -> bool:
    for s in suffixes:
        if host == s or host.endswith("." + s):
            return True
    return False


def _allowed_llm_hosts() -> set[str]:
    hosts = set(DEFAULT_LLM_API_HOSTS)
    for var_name in ("LLM_BASE_URL", "DEEPSEEK_BASE_URL", "MINIMAX_BASE_URL"):
        base_url = os.environ.get(var_name, "").strip()
        if base_url:
            parsed = urllib.parse.urlparse(base_url)
            if parsed.hostname:
                hosts.add(parsed.hostname.lower())
    return hosts


def _audit_log(host: str, port: object, policy: str, allowed: bool, reason: str) -> None:
    try:
        log_path = ensure_within_project(get_project_root() / "logs" / "network_audit.jsonl")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pid": os.getpid(),
            "policy": policy,
            "host": host,
            "port": port,
            "allowed": allowed,
            "reason": reason,
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with _LOCK:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line)
    except Exception:
        pass


def check_host_allowed(host: Optional[str], port: object = None, policy: Optional[str] = None) -> None:
    h = _normalize_host(host)
    active_policy = (policy or os.environ.get("NTV_NETWORK_POLICY", "runtime")).strip().lower()

    if not h or h in LOOPBACK_HOSTS:
        return

    # Hard block applies in EVERY mode including install and modelscope_download
    if _matches_suffix(h, HARD_BLOCKED_SUFFIXES):
        _audit_log(h, port, active_policy, False, "hard_blocked_model_host")
        raise NetworkPolicyError(
            f"Outbound access to forbidden model host '{h}' is strictly blocked (ModelScope-only policy)."
        )

    if active_policy == "install":
        _audit_log(h, port, active_policy, True, "install_mode_software_source")
        return

    if active_policy == "modelscope_download":
        if _matches_suffix(h, MODELSCOPE_ALLOWED_SUFFIXES):
            _audit_log(h, port, active_policy, True, "modelscope_official")
            return
        _audit_log(h, port, active_policy, False, "blocked_non_modelscope_host")
        raise NetworkPolicyError(
            f"Outbound access to '{h}' blocked in modelscope_download mode. Only ModelScope domains are permitted."
        )

    # Default: 'runtime' mode (strictly offline except loopback + authorized Director LLM API)
    if h in _allowed_llm_hosts():
        _audit_log(h, port, active_policy, True, "authorized_director_llm_api")
        return

    _audit_log(h, port, active_policy, False, "blocked_in_runtime_offline_mode")
    raise NetworkPolicyError(
        f"Outbound access to '{h}' blocked in runtime mode (offline inference; only loopback & authorized Director LLM API allowed)."
    )


def _guarded_getaddrinfo(host, port, *args, **kwargs):
    if host is not None:
        check_host_allowed(str(host), port)
    return _ORIG_GETADDRINFO(host, port, *args, **kwargs)


def _guarded_create_connection(address, *args, **kwargs):
    if isinstance(address, tuple) and len(address) >= 1:
        check_host_allowed(str(address[0]), address[1] if len(address) > 1 else None)
    return _ORIG_CREATE_CONN(address, *args, **kwargs)


def _guarded_http_connect(self):
    tunnel_host = getattr(self, "_tunnel_host", None)
    if tunnel_host:
        check_host_allowed(tunnel_host, getattr(self, "_tunnel_port", None))
    check_host_allowed(self.host, self.port)
    return _ORIG_HTTP_CONNECT(self)


def _guarded_https_connect(self):
    tunnel_host = getattr(self, "_tunnel_host", None)
    if tunnel_host:
        check_host_allowed(tunnel_host, getattr(self, "_tunnel_port", None))
    check_host_allowed(self.host, self.port)
    return _ORIG_HTTPS_CONNECT(self)


def _guarded_set_tunnel(self, host, port=None, headers=None):
    check_host_allowed(host, port)
    return _ORIG_HTTP_SET_TUNNEL(self, host, port=port, headers=headers)


def _guarded_http_request(self, method, url, *args, **kwargs):
    if isinstance(url, str) and (url.startswith("http://") or url.startswith("https://")):
        parsed = urllib.parse.urlparse(url)
        if parsed.hostname:
            check_host_allowed(parsed.hostname, parsed.port)
    tunnel_host = getattr(self, "_tunnel_host", None)
    if tunnel_host:
        check_host_allowed(tunnel_host, getattr(self, "_tunnel_port", None))
    check_host_allowed(self.host, self.port)
    return _ORIG_HTTP_REQUEST(self, method, url, *args, **kwargs)


def _guarded_opener_open(self, fullurl, *args, **kwargs):
    raw_url = fullurl.full_url if hasattr(fullurl, "full_url") else str(fullurl)
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.hostname:
        check_host_allowed(parsed.hostname, parsed.port)
    return _ORIG_OPENER_OPEN(self, fullurl, *args, **kwargs)


def install_network_guard(policy: Optional[str] = None) -> None:
    """Install process-wide network hooks and enforce offline Hugging Face env vars."""
    global _INSTALLED
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DIFFUSERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if policy is not None:
        os.environ["NTV_NETWORK_POLICY"] = policy

    with _LOCK:
        if _INSTALLED:
            return
        socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]
        socket.create_connection = _guarded_create_connection  # type: ignore[assignment]
        http.client.HTTPConnection.connect = _guarded_http_connect  # type: ignore[assignment]
        http.client.HTTPSConnection.connect = _guarded_https_connect  # type: ignore[assignment]
        http.client.HTTPConnection.set_tunnel = _guarded_set_tunnel  # type: ignore[assignment]
        http.client.HTTPConnection.request = _guarded_http_request  # type: ignore[assignment]
        urllib.request.OpenerDirector.open = _guarded_opener_open  # type: ignore[assignment]
        _INSTALLED = True


def set_network_policy(policy: str) -> str:
    prev = os.environ.get("NTV_NETWORK_POLICY", "runtime")
    os.environ["NTV_NETWORK_POLICY"] = policy
    return prev


def read_audit_events(since_count: int = 0) -> list[dict]:
    log_path = ensure_within_project(get_project_root() / "logs" / "network_audit.jsonl")
    if not log_path.exists():
        return []
    events: list[dict] = []
    with open(log_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < since_count:
                continue
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return events
