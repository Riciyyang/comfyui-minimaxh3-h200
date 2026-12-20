"""Backward-compatible MiniMax-M3 wrapper over unified DirectorLLMClient (DeepSeek default in llm_client.py)."""

from __future__ import annotations

from typing import Optional

from src.llm_client import DirectorLLMClient, LLMAPIError, LLMAuthError, main

MiniMaxAuthError = LLMAuthError
MiniMaxAPIError = LLMAPIError


class MiniMaxM3Client(DirectorLLMClient):
    DEFAULT_BASE_URL = "https://api.minimaxi.com/v1"
    DEFAULT_MODEL = "MiniMax-M3"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 120,
    ) -> None:
        super().__init__(
            provider="minimax",
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout_sec=timeout_sec,
        )


if __name__ == "__main__":
    import sys

    sys.exit(main())

