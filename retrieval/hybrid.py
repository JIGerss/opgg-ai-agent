from __future__ import annotations

from typing import Any

from ingestion.models import normalize_role
from storage.sqlite_store import SQLiteStore, snapshot_metadata
from storage.vector_index import LocalVectorIndex

from .bm25 import BM25Retriever
from .query_parser import parse_question


class HybridRetriever:
    def __init__(self, store: SQLiteStore, vector_index: LocalVectorIndex) -> None:
        self.store = store
        self.vector_index = vector_index
        self.bm25 = BM25Retriever(store)

    def answer_structured(self, question: str) -> dict[str, Any] | None:
        parsed = parse_question(question, resolver=self.store.champion_alias_resolver())
        if parsed.wants_top_list:
            champions = self.store.list_top_champions(role=parsed.role, patch=parsed.patch)
            if not champions:
                return None
            return {"type": "top_champions", "champions": champions, **snapshot_metadata(champions[0])}
        if parsed.champion and parsed.opponent and parsed.role:
            matchup = self.store.get_matchup(parsed.champion, parsed.opponent, parsed.role, patch=parsed.patch)
            if matchup:
                return matchup
        if parsed.champion:
            snapshot = self.store.latest_snapshot(champion=parsed.champion, role=parsed.role, patch=parsed.patch)
            if snapshot:
                return {
                    "champion": snapshot["champion"],
                    "role": snapshot["role"],
                    **snapshot_metadata(snapshot),
                    "stats": snapshot["stats"],
                    "builds": snapshot["builds"],
                    "runes": snapshot["runes"],
                    "skills": snapshot["skills"],
                }
        return None

    def search(self, query: str, filters: dict[str, str] | None = None, limit: int = 5) -> list[dict[str, Any]]:
        parsed = parse_question(query, resolver=self.store.champion_alias_resolver())
        metadata_filter = dict(filters or {})
        if parsed.champion:
            metadata_filter.setdefault("champion_id", self.store.canonical_champion_id(parsed.champion))
        if parsed.role:
            metadata_filter.setdefault("role", normalize_role(parsed.role) or parsed.role)
        if parsed.patch:
            metadata_filter.setdefault("patch", parsed.patch)
        if parsed.opponent:
            metadata_filter.setdefault("opponent_id", self.store.canonical_champion_id(parsed.opponent))
        if parsed.wants_build and parsed.role and parsed.champion and not parsed.opponent:
            metadata_filter.setdefault("section", "build")
        elif parsed.wants_matchup and not parsed.wants_build:
            metadata_filter.setdefault("section", "matchup")
        expand_terms = []
        if parsed.champion:
            expand_terms = [edge["target_id"] for edge in self.store.graph_neighbors("champion", self.store.canonical_champion_id(parsed.champion), limit=10)]
        bm25_results = self.bm25.search(query, filters=metadata_filter, limit=limit * 2, expand_terms=expand_terms)
        vector_results = [
            chunk.to_dict()
            for chunk in self.vector_index.search(query, filters=metadata_filter, limit=limit * 2, expand_terms=expand_terms)
        ]
        fused = _fuse_results([("bm25", bm25_results, 0.55), ("vector", vector_results, 0.45)], limit=limit)
        if fused:
            return fused
        return _metadata_fallback(self.store.search_chunks(metadata_filter, limit=limit))

    def latest_metadata(self) -> dict[str, str] | None:
        snapshot = self.store.latest_snapshot()
        return snapshot_metadata(snapshot) if snapshot else None


def _fuse_results(result_sets: list[tuple[str, list[dict[str, Any]], float]], limit: int) -> list[dict[str, Any]]:
    fused: dict[str, dict[str, Any]] = {}
    for source, results, weight in result_sets:
        max_score = max((float(result.get("metadata", {}).get("score", 0.0)) for result in results), default=0.0)
        for rank, result in enumerate(results):
            metadata = dict(result.get("metadata", {}))
            raw_score = float(metadata.get("score", 0.0))
            normalized = raw_score / max_score if max_score else 0.0
            rank_bonus = 1 / (rank + 1)
            weighted_score = weight * normalized + 0.1 * rank_bonus
            existing = fused.get(result["id"])
            if existing is None:
                payload = {**result, "metadata": metadata}
                payload["metadata"]["retrieval"] = source
                payload["metadata"]["retrieval_sources"] = [source]
                payload["metadata"]["score"] = weighted_score
                payload["metadata"]["_best_source_score"] = weighted_score
                fused[result["id"]] = payload
                continue

            existing_metadata = existing["metadata"]
            sources = list(existing_metadata.get("retrieval_sources", []))
            if source not in sources:
                sources.append(source)
            existing_metadata["retrieval_sources"] = sources
            existing_metadata["score"] = float(existing_metadata.get("score", 0.0)) + weighted_score
            if weighted_score > float(existing_metadata.get("_best_source_score", -1.0)):
                existing_metadata["retrieval"] = source
                existing_metadata["_best_source_score"] = weighted_score

    ranked = sorted(fused.values(), key=lambda result: float(result["metadata"].get("score", 0.0)), reverse=True)
    for result in ranked:
        result["metadata"].pop("_best_source_score", None)
    return ranked[:limit]


def _metadata_fallback(chunks) -> list[dict[str, Any]]:
    results = []
    for chunk in chunks:
        payload = chunk.to_dict()
        payload["metadata"]["retrieval"] = "metadata"
        payload["metadata"]["retrieval_sources"] = ["metadata"]
        payload["metadata"]["score"] = 0.0
        results.append(payload)
    return results
