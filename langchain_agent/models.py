from __future__ import annotations

from config import Settings


def normalize_openai_base_url(base_url: str | None) -> str:
    normalized = (base_url or "https://api.openai.com/v1").rstrip("/")
    suffix = "/chat/completions"
    if normalized.endswith(suffix):
        return normalized[: -len(suffix)]
    return normalized


def build_langchain_chat_model(settings: Settings):
    if not settings.openai_api_key or not settings.openai_model:
        return None

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        api_key=settings.openai_api_key,
        base_url=normalize_openai_base_url(settings.openai_base_url),
        model=settings.openai_model,
        temperature=0.2,
        timeout=30,
    )
