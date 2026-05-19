from __future__ import annotations

from typing import Any, Protocol

from ingestion.models import normalize_role, role_label
from storage.sqlite_store import SQLiteStore, snapshot_metadata
from storage.vector_index import LocalVectorIndex

from .bm25 import BM25Retriever
from .query_parser import parse_question


DEFAULT_RAG_CANDIDATE_LIMIT = 30
DEFAULT_RAG_FINAL_LIMIT = 8
DEFAULT_RAG_RRF_K = 60
DEFAULT_RAG_BM25_WEIGHT = 1.0
DEFAULT_RAG_VECTOR_WEIGHT = 1.0


class Reranker(Protocol):
    @property
    def is_enabled(self) -> bool:
        ...

    def rerank(self, query: str, chunks: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
        ...


class HybridRetriever:
    def __init__(
        self,
        store: SQLiteStore,
        vector_index: LocalVectorIndex,
        candidate_limit: int = DEFAULT_RAG_CANDIDATE_LIMIT,
        final_limit: int = DEFAULT_RAG_FINAL_LIMIT,
        rrf_k: int = DEFAULT_RAG_RRF_K,
        bm25_weight: float = DEFAULT_RAG_BM25_WEIGHT,
        vector_weight: float = DEFAULT_RAG_VECTOR_WEIGHT,
        reranker: Reranker | None = None,
        rerank_top_n: int | None = None,
    ) -> None:
        self.store = store
        self.vector_index = vector_index
        self.bm25 = BM25Retriever(store)
        self.candidate_limit = max(1, candidate_limit)
        self.final_limit = max(1, final_limit)
        self.rrf_k = max(1, rrf_k)
        self.bm25_weight = max(0.0, bm25_weight)
        self.vector_weight = max(0.0, vector_weight)
        self.reranker = reranker
        self.rerank_top_n = max(1, rerank_top_n) if rerank_top_n is not None else None

    def answer_structured(self, question: str) -> dict[str, Any] | None:
        parsed = parse_question(question, resolver=self.store.champion_alias_resolver())
        if parsed.wants_top_list:
            champions = self.store.list_top_champions(role=parsed.role, patch=parsed.patch)
            if not champions:
                return None
            return {"type": "top_champions", "champions": champions, **snapshot_metadata(champions[0])}
        if parsed.champion and parsed.opponent:
            matchups = self.store.find_matchups(parsed.champion, parsed.opponent, role=parsed.role, patch=parsed.patch)
            if matchups:
                primary = matchups[0]
                champion_snapshot = self.store.latest_snapshot(
                    champion=parsed.champion,
                    role=primary["role"],
                    patch=primary["patch"],
                )
                opponent_snapshot = self.store.latest_snapshot(
                    champion=parsed.opponent,
                    role=primary["role"],
                    patch=primary["patch"],
                )
                return {
                    "type": "matchup_analysis",
                    **snapshot_metadata(primary),
                    "champion": primary["champion"],
                    "champion_id": primary["champion_id"],
                    "opponent": primary["opponent"],
                    "opponent_id": primary["opponent_id"],
                    "opponent_label": primary["opponent_label"],
                    "role": primary["role"],
                    "role_label": primary["role_label"],
                    "matchups": matchups,
                    "champion_snapshot": champion_snapshot,
                    "opponent_snapshot": opponent_snapshot,
                }
            matchup_context = self._missing_matchup_context(parsed.champion, parsed.opponent, role=parsed.role, patch=parsed.patch)
            if matchup_context:
                return matchup_context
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

    def search(self, query: str, filters: dict[str, str] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        metadata_filter = dict(filters or {})
        final_limit = max(1, limit or self.final_limit)
        candidate_limit = max(self.candidate_limit, final_limit)
        bm25_results = self.bm25.search(query, filters=metadata_filter, limit=candidate_limit, expand_terms=[])
        vector_results = [
            chunk.to_dict()
            for chunk in self.vector_index.search(query, filters=metadata_filter, limit=candidate_limit, expand_terms=[])
        ]
        fused = _fuse_results(
            [("bm25", bm25_results, self.bm25_weight), ("vector", vector_results, self.vector_weight)],
            limit=candidate_limit,
            rrf_k=self.rrf_k,
        )
        if fused:
            return self._rerank_if_enabled(query, fused, final_limit)
        return _metadata_fallback(self.store.search_chunks(metadata_filter, limit=final_limit))

    def _search_matchup_context(self, query: str, limit: int) -> list[dict[str, Any]]:
        parsed = parse_question(query, resolver=self.store.champion_alias_resolver())
        if not parsed.champion or not parsed.opponent:
            return []

        champion_id = self.store.canonical_champion_id(parsed.champion)
        opponent_id = self.store.canonical_champion_id(parsed.opponent)
        matchups = self.store.find_matchups(parsed.champion, parsed.opponent, role=parsed.role, patch=parsed.patch)
        roles = [parsed.role] if parsed.role else [matchup["role"] for matchup in matchups]
        if not roles:
            roles = self._candidate_roles(parsed.champion, parsed.opponent, parsed.role, parsed.patch)
        roles = list(dict.fromkeys(role for role in roles if role))

        direct_filter = {"champion_id": champion_id, "opponent_id": opponent_id, "section": "matchup"}
        if parsed.patch:
            direct_filter["patch"] = parsed.patch
        if parsed.role:
            direct_filter["role"] = normalize_role(parsed.role) or parsed.role

        results = self._ranked_search(query, direct_filter, limit=limit * 2)
        if not results:
            results.extend(_metadata_fallback(self.store.search_chunks(direct_filter, limit=limit)))

        for role in roles[:2]:
            role_filter = {"champion_id": champion_id, "role": role}
            opponent_filter = {"champion_id": opponent_id, "role": role}
            if parsed.patch:
                role_filter["patch"] = parsed.patch
                opponent_filter["patch"] = parsed.patch
            results.extend(
                _metadata_fallback(
                    [
                        chunk
                        for chunk in self.store.search_chunks(role_filter, limit=20)
                        if chunk.metadata.get("section") in {"stats", "build", "runes", "skills"}
                    ][:4]
                )
            )
            results.extend(
                _metadata_fallback(
                    [
                        chunk
                        for chunk in self.store.search_chunks(opponent_filter, limit=20)
                        if chunk.metadata.get("section") in {"stats", "build"}
                    ][:2]
                )
            )
        return _dedupe_results(results)[:limit]

    def _missing_matchup_context(
        self,
        champion: str,
        opponent: str,
        role: str | None = None,
        patch: str | None = None,
    ) -> dict[str, Any] | None:
        champion_snapshot = self.store.latest_snapshot(champion=champion, role=role, patch=patch)
        inferred_role = role or (champion_snapshot["role"] if champion_snapshot else None)
        opponent_snapshot = self.store.latest_snapshot(champion=opponent, role=inferred_role, patch=patch)
        if opponent_snapshot is None:
            opponent_snapshot = self.store.latest_snapshot(champion=opponent, role=role, patch=patch)
        if champion_snapshot is None and opponent_snapshot is None:
            return None

        primary = champion_snapshot or opponent_snapshot
        assert primary is not None
        role_value = inferred_role or primary["role"]
        champion_id = self.store.canonical_champion_id(champion)
        opponent_id = self.store.canonical_champion_id(opponent)
        champion_display = (
            champion_snapshot["champion"]
            if champion_snapshot
            else self.store.champion_display_name(champion_id) or champion_id
        )
        opponent_display = (
            opponent_snapshot["champion"]
            if opponent_snapshot
            else self.store.champion_display_name(opponent_id) or opponent_id
        )
        return {
            "type": "matchup_analysis",
            **snapshot_metadata(primary),
            "champion": champion_display,
            "champion_id": champion_id,
            "opponent": opponent_display,
            "opponent_id": opponent_id,
            "opponent_label": opponent_display,
            "role": role_value,
            "role_label": role_label(role_value) or role_value,
            "matchups": [],
            "missing_direct_matchup": True,
            "champion_snapshot": champion_snapshot,
            "opponent_snapshot": opponent_snapshot,
        }

    def _candidate_roles(self, champion: str, opponent: str, role: str | None, patch: str | None) -> list[str]:
        if role:
            return [normalize_role(role) or role]
        roles: list[str] = []
        champion_snapshot = self.store.latest_snapshot(champion=champion, patch=patch)
        opponent_snapshot = None
        if champion_snapshot:
            roles.append(champion_snapshot["role"])
            opponent_snapshot = self.store.latest_snapshot(champion=opponent, role=champion_snapshot["role"], patch=patch)
        if opponent_snapshot is None:
            opponent_snapshot = self.store.latest_snapshot(champion=opponent, patch=patch)
        if opponent_snapshot:
            roles.append(opponent_snapshot["role"])
        return roles

    def _ranked_search(self, query: str, filters: dict[str, str], limit: int) -> list[dict[str, Any]]:
        final_limit = max(1, limit)
        candidate_limit = max(self.candidate_limit, final_limit)
        bm25_results = self.bm25.search(query, filters=filters, limit=candidate_limit)
        vector_results = [
            chunk.to_dict()
            for chunk in self.vector_index.search(query, filters=filters, limit=candidate_limit)
        ]
        return _fuse_results(
            [("bm25", bm25_results, self.bm25_weight), ("vector", vector_results, self.vector_weight)],
            limit=final_limit,
            rrf_k=self.rrf_k,
        )

    def latest_metadata(self) -> dict[str, str] | None:
        snapshot = self.store.latest_snapshot()
        return snapshot_metadata(snapshot) if snapshot else None

    def _rerank_if_enabled(self, query: str, candidates: list[dict[str, Any]], final_limit: int) -> list[dict[str, Any]]:
        if self.reranker is None or not self.reranker.is_enabled:
            return candidates[:final_limit]
        top_n = self.rerank_top_n or final_limit
        return self.reranker.rerank(query, candidates, top_n=top_n)[:final_limit]


def _fuse_results(
    result_sets: list[tuple[str, list[dict[str, Any]], float]],
    limit: int,
    rrf_k: int = DEFAULT_RAG_RRF_K,
) -> list[dict[str, Any]]:
    fused: dict[str, dict[str, Any]] = {}
    for source, results, weight in result_sets:
        if weight <= 0:
            continue
        for rank, result in enumerate(results, start=1):
            metadata = dict(result.get("metadata", {}))
            weighted_score = weight / (max(1, rrf_k) + rank)
            existing = fused.get(result["id"])
            if existing is None:
                payload = {**result, "metadata": metadata}
                payload["metadata"]["retrieval"] = source
                payload["metadata"]["retrieval_sources"] = [source]
                payload["metadata"]["score"] = weighted_score
                payload["metadata"]["rrf_score"] = weighted_score
                payload["metadata"]["_best_source_score"] = weighted_score
                fused[result["id"]] = payload
                continue

            existing_metadata = existing["metadata"]
            sources = list(existing_metadata.get("retrieval_sources", []))
            if source not in sources:
                sources.append(source)
            existing_metadata["retrieval_sources"] = sources
            existing_metadata["score"] = float(existing_metadata.get("score", 0.0)) + weighted_score
            existing_metadata["rrf_score"] = existing_metadata["score"]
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


def _dedupe_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[str, dict[str, Any]] = {}
    for result in results:
        if result["id"] not in deduped:
            deduped[result["id"]] = result
    return list(deduped.values())
