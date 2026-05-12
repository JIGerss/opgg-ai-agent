from __future__ import annotations

import json
from typing import Any, Protocol

import httpx


class AnswerGenerator(Protocol):
    def generate(self, question: str, context: dict[str, Any], fallback_answer: str) -> str:
        ...


class OpenAICompatibleChatGenerator:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.chat_completions_url = (
            self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        )
        self.client = client or httpx.Client(timeout=30)

    def generate(self, question: str, context: dict[str, Any], fallback_answer: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You answer League of Legends meta questions from supplied local data only. "
                        "Always mention patch/source/freshness when available. "
                        "If data is missing, say what is missing instead of guessing."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{question}\n\n"
                        f"Local data JSON:\n{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
                        f"Deterministic fallback answer:\n{fallback_answer}"
                    ),
                },
            ],
        }
        try:
            response = self.client.post(
                self.chat_completions_url,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            return str(content).strip() or fallback_answer
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
            return fallback_answer
