from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class HttpReranker:
    base_url: str | None
    model: str | None
    timeout_seconds: float = 10.0

    @property
    def is_enabled(self) -> bool:
        return bool(self.base_url and self.model)

    def rerank(self, query: str, chunks: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
        if not self.is_enabled or not chunks:
            return chunks

        try:
            requested_top_n = max(1, top_n)
            response = httpx.post(
                self._endpoint(),
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [chunk.get("text", "") for chunk in chunks],
                    "top_n": requested_top_n,
                },
                timeout=max(0.1, self.timeout_seconds),
            )
            response.raise_for_status()
            return self._parse_response(response.json(), chunks)[:requested_top_n]
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError):
            return chunks

    def _endpoint(self) -> str:
        assert self.base_url is not None
        return f"{self.base_url.rstrip('/')}/rerank"

    def _parse_response(self, data: Any, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = data["results"]
        if not isinstance(results, list) or not results:
            raise ValueError("rerank response missing results")

        ranked = []
        for item in results:
            index = item["index"]
            score = float(item["relevance_score"])
            if not isinstance(index, int) or index < 0 or index >= len(chunks):
                raise ValueError("rerank response index out of range")
            payload = {**chunks[index], "metadata": dict(chunks[index].get("metadata", {}))}
            metadata = payload["metadata"]
            metadata["rrf_score"] = float(metadata.get("rrf_score", metadata.get("score", 0.0)))
            metadata["rerank_score"] = score
            metadata["score"] = score
            ranked.append(payload)
        return ranked
