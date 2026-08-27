"""
agent/llm_client.py — OpenRouter/OpenAI-compatible LLM client.

Security note: API keys are read only from environment variables. Never hardcode
keys in source files or reports.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import config


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str


class LLMClient:
    """Small OpenAI-compatible client for grounded answer synthesis."""

    def __init__(self):
        self.provider = config.LLM_PROVIDER.lower()
        self.enabled = bool(config.USE_LLM_SYNTHESIS)
        self.model = config.OPENROUTER_MODEL if self.provider == "openrouter" else config.OPENAI_MODEL

    def is_available(self) -> bool:
        if not self.enabled:
            return False
        if self.provider == "openrouter":
            return bool(os.environ.get("OPENROUTER_API_KEY"))
        if self.provider == "openai":
            return bool(os.environ.get("OPENAI_API_KEY"))
        return False

    def generate(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 700) -> LLMResponse:
        if not self.is_available():
            raise RuntimeError("LLM synthesis is not available. Set USE_LLM_SYNTHESIS=1 and provider API key.")

        from openai import OpenAI

        if self.provider == "openrouter":
            client = OpenAI(
                api_key=os.environ["OPENROUTER_API_KEY"],
                base_url=config.OPENROUTER_BASE_URL,
                default_headers={
                    "HTTP-Referer": os.environ.get("OPENROUTER_SITE_URL", "http://localhost"),
                    "X-Title": os.environ.get("OPENROUTER_APP_NAME", "Medical Multimodal RAG Agent"),
                },
            )
            model = config.OPENROUTER_MODEL
        elif self.provider == "openai":
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            model = config.OPENAI_MODEL
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER={self.provider!r}")

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = response.choices[0].message.content or ""
        return LLMResponse(text=text.strip(), model=model, provider=self.provider)
