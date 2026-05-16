from __future__ import annotations

from typing import Any

from ingestion.models import normalize_role, role_label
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

    def search(self, query: str, filters: dict[str, str] | None = None, limit: int = 5) -> list[dict[str, Any]]:
        parsed = parse_question(query, resolver=self.store.champion_alias_resolver())
        if parsed.champion and parsed.opponent and not filters:
            return self._search_matchup_context(query, limit)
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
        bm25_results = self.bm25.search(query, filters=filters, limit=limit)
        vector_results = [
            chunk.to_dict()
            for chunk in self.vector_index.search(query, filters=filters, limit=limit)
        ]
        return _fuse_results([("bm25", bm25_results, 0.55), ("vector", vector_results, 0.45)], limit=limit)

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


def _dedupe_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[str, dict[str, Any]] = {}
    for result in results:
        if result["id"] not in deduped:
            deduped[result["id"]] = result
    return list(deduped.values())
