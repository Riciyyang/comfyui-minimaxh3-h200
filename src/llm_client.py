"""Unified Director LLM client defaulting to DeepSeek (OpenAI-compatible, env-injected key, zero secret leakage).

Supported providers:
- deepseek (default): DEEPSEEK_API_KEY / LLM_API_KEY, https://api.deepseek.com/v1, model=deepseek-chat (or deepseek-reasoner)
- dashscope:          DASHSCOPE_API_KEY, https://dashscope.aliyuncs.com/compatible-mode/v1, model=qwen-max
- minimax:            MINIMAX_API_KEY, https://api.minimaxi.com/v1, model=MiniMax-M3
- custom:             LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Optional

from src.env_isolation import configure_project_env
from src.paths import atomic_write_json, ensure_within_project, get_project_root

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "display_name": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "model_env": "DEEPSEEK_MODEL",
    },
    "dashscope": {
        "display_name": "阿里百炼 Qwen (DashScope)",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-max",
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url_env": "DASHSCOPE_BASE_URL",
        "model_env": "DASHSCOPE_MODEL",
    },
    "minimax": {
        "display_name": "MiniMax-M3",
        "base_url": "https://api.minimaxi.com/v1",
        "model": "MiniMax-M3",
        "api_key_env": "MINIMAX_API_KEY",
        "base_url_env": "MINIMAX_BASE_URL",
        "model_env": "MINIMAX_MODEL",
    },
    "custom": {
        "display_name": "自定义 OpenAI 兼容接口",
        "base_url": "",
        "model": "",
        "api_key_env": "LLM_API_KEY",
        "base_url_env": "LLM_BASE_URL",
        "model_env": "LLM_MODEL",
    },
}


class LLMAuthError(RuntimeError):
    """Raised when the selected LLM provider API key is missing or unauthorized."""


class LLMAPIError(RuntimeError):
    """Raised when the Director LLM API returns an HTTP/parse error."""


class DirectorLLMClient:
    """OpenAI-compatible chat/JSON client for NovelToVideo Director (DeepSeek default)."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 180,
    ) -> None:
        prov = (provider or os.environ.get("LLM_PROVIDER") or "deepseek").strip().lower()
        if prov not in PROVIDER_PRESETS:
            prov = "custom"
        self.provider = prov
        preset = PROVIDER_PRESETS[prov]

        env_key = os.environ.get(preset["api_key_env"], "").strip() or os.environ.get("LLM_API_KEY", "").strip()
        self._api_key = (api_key if api_key is not None else env_key).strip()

        env_base = os.environ.get(preset["base_url_env"], "").strip() or os.environ.get("LLM_BASE_URL", "").strip()
        self.base_url = (base_url or env_base or preset["base_url"]).rstrip("/")

        env_model = os.environ.get(preset["model_env"], "").strip() or os.environ.get("LLM_MODEL", "").strip()
        self.model = (model or env_model or preset["model"]).strip()

        self.api_key_env_name = preset["api_key_env"]
        self.timeout_sec = timeout_sec

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self.base_url and self.model)

    def _require_key(self) -> str:
        if not self._api_key:
            raise LLMAuthError(
                f"{self.api_key_env_name}（或 LLM_API_KEY）未配置。严禁伪造导演响应。"
                f"请在启动前通过环境变量注入：$env:{self.api_key_env_name} = '你的密钥'。"
            )
        if not self.base_url:
            raise LLMAuthError("LLM_BASE_URL 未配置。")
        return self._api_key

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Submit text-only novel/script context to configured Director LLM and return parsed JSON."""
        key = self._require_key()
        configure_project_env(policy="runtime")

        endpoint = f"{self.base_url}/chat/completions"
        is_reasoner = "reasoner" in self.model.lower()
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # DeepSeek reasoner does not accept temperature/response_format in some versions; chat models support both
        if not is_reasoner:
            body["temperature"] = temperature
            body["response_format"] = {"type": "json_object"}

        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMAPIError(f"{self.provider} ({self.model}) HTTP {exc.code}: {err_text}") from exc
        except Exception as exc:
            raise LLMAPIError(f"{self.provider} ({self.model}) request failed: {exc}") from exc

        elapsed = round(time.perf_counter() - t0, 2)
        choices = raw.get("choices") or []
        if not choices:
            raise LLMAPIError(f"{self.provider} returned empty choices: {list(raw.keys())}")
        content = choices[0].get("message", {}).get("content", "")
        parsed = extract_json_object(content)
        return {
            "provider": self.provider,
            "model_returned": raw.get("model", self.model),
            "usage": raw.get("usage", {}),
            "latency_sec": elapsed,
            "data": parsed,
        }

    def probe(self) -> dict[str, Any]:
        """Verify live connectivity, model ID, structured JSON output, and token usage."""
        res = self.chat_json(
            "You are a concise JSON verification responder. Reply ONLY with a valid JSON object.",
            f'Return {{"ok": true, "provider": "{self.provider}", "echo": "preflight_ok"}}',
            temperature=0.0,
            max_tokens=128,
        )
        report = {
            "ok": bool(res["data"].get("ok")),
            "provider": self.provider,
            "requested_model": self.model,
            "returned_model": res["model_returned"],
            "base_url": self.base_url,
            "latency_sec": res["latency_sec"],
            "usage": res["usage"],
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        out_path = ensure_within_project(get_project_root() / "reports" / "llm_probe.json")
        atomic_write_json(out_path, report)
        return report


def extract_json_object(text: str) -> dict[str, Any]:
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise LLMAPIError(f"LLM response did not contain valid JSON object: {s[:200]}")
        obj = json.loads(s[start : end + 1])
    if not isinstance(obj, dict):
        raise LLMAPIError(f"Expected JSON object from LLM, got {type(obj).__name__}")
    return obj


def get_providers_status() -> dict[str, Any]:
    """Return configuration status (never exposing key values!) for all supported providers."""
    out = {}
    for key, preset in PROVIDER_PRESETS.items():
        cli = DirectorLLMClient(provider=key)
        out[key] = {
            "display_name": preset["display_name"],
            "configured": cli.is_configured,
            "api_key_env": preset["api_key_env"],
            "base_url": cli.base_url,
            "model": cli.model,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Director LLM connectivity probe (DeepSeek default)")
    parser.add_argument("--provider", default=None, help="deepseek | dashscope | minimax | custom")
    parser.add_argument("--model", default=None, help="Override model ID (e.g. deepseek-chat, deepseek-reasoner)")
    parser.add_argument("--probe", action="store_true", help="Run live API probe")
    args = parser.parse_args()

    client = DirectorLLMClient(provider=args.provider, model=args.model)
    if args.probe:
        try:
            rep = client.probe()
            print(json.dumps(rep, ensure_ascii=False, indent=2))
            return 0
        except LLMAuthError as exc:
            print(f"[BLOCKED] {exc}", file=sys.stderr)
            return 2
    print(json.dumps({"active_provider": client.provider, "configured": client.is_configured, "model": client.model, "base_url": client.base_url, "providers": get_providers_status()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
