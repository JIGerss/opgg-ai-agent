from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from ingestion.chunker import build_chunks_for_snapshot
from ingestion.models import ChampionSnapshot, DocumentChunk


class LocalVectorIndex:
    """Small local retrieval index that can be replaced by Chroma without changing callers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def upsert_chunks_from_snapshot(self, snapshot: ChampionSnapshot) -> list[DocumentChunk]:
        chunks = build_chunks_for_snapshot(snapshot)
        self.upsert(chunks)
        return chunks

    def upsert(self, chunks: list[DocumentChunk]) -> None:
        existing = {chunk["id"]: chunk for chunk in self._load_raw()}
        for chunk in chunks:
            existing[chunk.id] = chunk.to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(list(existing.values()), indent=2, ensure_ascii=False), encoding="utf-8")

    def search(self, query: str, filters: dict[str, str] | None = None, limit: int = 5, expand_terms: list[str] | None = None) -> list[DocumentChunk]:
        filters = filters or {}
        terms = [*_tokenize(query), *[term.lower() for term in (expand_terms or [])]]
        query_vector = Counter(terms)
        scored: list[tuple[float, DocumentChunk]] = []
        for raw in self._load_raw():
            chunk = DocumentChunk(id=raw["id"], text=raw["text"], metadata=dict(raw["metadata"]))
            if not _metadata_matches(chunk.metadata, filters):
                continue
            score = _cosine(query_vector, Counter(_tokenize(chunk.text)))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:limit]]

    def _load_raw(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))


def _metadata_matches(metadata: dict[str, str], filters: dict[str, str]) -> bool:
    return all(str(metadata.get(key)) == str(value) for key, value in filters.items())


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9']+", text.lower())


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[token] * right[token] for token in left.keys() & right.keys())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0
