from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ingestion.chunker import build_chunks_for_snapshot
from ingestion.models import ChampionSnapshot, DocumentChunk


class LocalVectorIndex:
    """LangChain Chroma vector index with a local lexical fallback."""

    def __init__(
        self,
        path: str | Path,
        chroma_dir: str | Path | None = None,
        collection_name: str = "lol_meta_chunks",
        embeddings: Any | None = None,
    ) -> None:
        self.path = Path(path)
        self.chroma_dir = Path(chroma_dir) if chroma_dir else None
        self.collection_name = collection_name
        self.embeddings = embeddings
        self._chroma = None

    def upsert_chunks_from_snapshot(
        self,
        snapshot: ChampionSnapshot,
        champion_label: str | None = None,
        aliases: list[str] | None = None,
    ) -> list[DocumentChunk]:
        chunks = build_chunks_for_snapshot(snapshot, champion_label=champion_label, aliases=aliases)
        self.upsert(chunks)
        return chunks

    def upsert(self, chunks: list[DocumentChunk]) -> None:
        existing = {chunk["id"]: chunk for chunk in self._load_raw()}
        for chunk in chunks:
            existing[chunk.id] = chunk.to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(list(existing.values()), indent=2, ensure_ascii=False), encoding="utf-8")
        self._upsert_chroma(chunks)

    def rebuild_chroma(self, chunks: list[DocumentChunk]) -> dict[str, Any]:
        chroma = self._get_chroma()
        if chroma is None:
            return {
                "indexed_chunks": 0,
                "collection": self.collection_name,
                "error": "Chroma embedding is not configured. Set OPENAI_EMBEDDING_BASE_URL and OPENAI_EMBEDDING_MODEL.",
            }
        try:
            self._reset_chroma_collection(chroma)
            self._add_chunks_to_chroma(chroma, chunks)
        except Exception as exc:  # noqa: BLE001 - expose vector rebuild failures to the caller.
            return {"indexed_chunks": 0, "collection": self.collection_name, "error": str(exc)}
        return {"indexed_chunks": len(chunks), "collection": self.collection_name}

    def search(self, query: str, filters: dict[str, str] | None = None, limit: int = 5, expand_terms: list[str] | None = None) -> list[DocumentChunk]:
        chroma_results = self._search_chroma(query, filters=filters, limit=limit, expand_terms=expand_terms)
        if chroma_results:
            return chroma_results
        return self._search_local(query, filters=filters, limit=limit, expand_terms=expand_terms)

    def _search_local(
        self,
        query: str,
        filters: dict[str, str] | None = None,
        limit: int = 5,
        expand_terms: list[str] | None = None,
    ) -> list[DocumentChunk]:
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
                chunk.metadata["retrieval"] = "vector"
                chunk.metadata["score"] = score
                scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in scored[:limit]]

    def _load_raw(self) -> list[dict]:
        if not self.path.exists():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _get_chroma(self):
        if self.embeddings is None or self.chroma_dir is None:
            return None
        if self._chroma is not None:
            return self._chroma
        try:
            from langchain_chroma import Chroma
        except Exception:
            return None
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._chroma = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.chroma_dir),
        )
        return self._chroma

    def _upsert_chroma(self, chunks: list[DocumentChunk]) -> None:
        chroma = self._get_chroma()
        if chroma is None or not chunks:
            return
        try:
            ids = [chunk.id for chunk in chunks]
            try:
                chroma.delete(ids=ids)
            except Exception:
                pass
            self._add_chunks_to_chroma(chroma, chunks)
        except Exception:
            return

    def _reset_chroma_collection(self, chroma: Any) -> None:
        try:
            ids = chroma.get().get("ids", [])
        except Exception:
            ids = []
        if ids:
            chroma.delete(ids=ids)

    def _add_chunks_to_chroma(self, chroma: Any, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        from langchain_core.documents import Document

        chroma.add_documents(
            [
                Document(
                    page_content=chunk.text,
                    metadata={**chunk.metadata, "chunk_id": chunk.id},
                )
                for chunk in chunks
            ],
            ids=[chunk.id for chunk in chunks],
        )

    def _search_chroma(
        self,
        query: str,
        filters: dict[str, str] | None = None,
        limit: int = 5,
        expand_terms: list[str] | None = None,
    ) -> list[DocumentChunk]:
        chroma = self._get_chroma()
        if chroma is None:
            return []
        expanded_query = " ".join([query, *(expand_terms or [])])
        try:
            docs = chroma.similarity_search_with_relevance_scores(
                expanded_query,
                k=limit,
                filter=filters or None,
            )
        except Exception:
            return []
        chunks: list[DocumentChunk] = []
        for document, score in docs:
            metadata = dict(document.metadata)
            chunk_id = str(metadata.pop("chunk_id", metadata.get("id", "")))
            metadata["retrieval"] = "vector"
            metadata["score"] = float(score)
            chunks.append(DocumentChunk(id=chunk_id, text=document.page_content, metadata=metadata))
        return chunks


def _metadata_matches(metadata: dict[str, str], filters: dict[str, str]) -> bool:
    return all(str(metadata.get(key)) == str(value) for key, value in filters.items())


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in re.finditer(r"[a-zA-Z0-9']+|[\u4e00-\u9fff]+", text.lower()):
        value = match.group(0)
        if re.fullmatch(r"[\u4e00-\u9fff]+", value):
            tokens.extend(_cjk_ngrams(value))
        else:
            tokens.append(value)
    return tokens


def _cjk_ngrams(value: str) -> list[str]:
    tokens = list(value)
    for size in (2, 3, 4):
        tokens.extend(value[index : index + size] for index in range(0, max(len(value) - size + 1, 0)))
    if len(value) > 1:
        tokens.append(value)
    return tokens


def _cosine(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(left[token] * right[token] for token in left.keys() & right.keys())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0
