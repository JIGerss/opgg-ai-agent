from __future__ import annotations

from config import Settings


def normalize_openai_base_url(base_url: str | None) -> str:
    normalized = (base_url or "https://api.openai.com/v1").rstrip("/")
    for suffix in ("/chat/completions", "/embeddings"):
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized


def build_langchain_chat_model(settings: Settings):
    if not settings.openai_api_key or not settings.openai_model:
        return None

    from langchain_openai import ChatOpenAI

    kwargs = {}
    extra_body = _chat_extra_body(settings.openai_base_url, settings.openai_model)
    if extra_body:
        kwargs["extra_body"] = extra_body

    return ChatOpenAI(
        api_key=settings.openai_api_key,
        base_url=normalize_openai_base_url(settings.openai_base_url),
        model=settings.openai_model,
        temperature=0.2,
        timeout=30,
        model_kwargs={"stream": False},
        **kwargs,
    )


def build_langchain_embeddings(settings: Settings):
    if not settings.openai_embedding_base_url or not settings.openai_embedding_model:
        return None

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        api_key=settings.openai_embedding_api_key or "dummy",
        base_url=normalize_openai_base_url(settings.openai_embedding_base_url),
        model=settings.openai_embedding_model,
        timeout=30,
    )


def _chat_extra_body(base_url: str | None, model: str | None) -> dict | None:
    normalized_url = normalize_openai_base_url(base_url).lower()
    normalized_model = (model or "").lower()
    if "deepseek.com" in normalized_url and normalized_model.startswith("deepseek-v4"):
        return {"thinking": {"type": "disabled"}}
    return None
