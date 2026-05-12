from __future__ import annotations

from typing import Any

from ingestion.models import normalize_role
from storage.sqlite_store import SQLiteStore, snapshot_metadata
from storage.vector_index import LocalVectorIndex

from .query_parser import parse_question


class HybridRetriever:
    def __init__(self, store: SQLiteStore, vector_index: LocalVectorIndex) -> None:
        self.store = store
        self.vector_index = vector_index

    def answer_structured(self, question: str) -> dict[str, Any] | None:
        parsed = parse_question(question)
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
        parsed = parse_question(query)
        metadata_filter = dict(filters or {})
        if parsed.champion:
            metadata_filter.setdefault("champion", parsed.champion)
        if parsed.role:
            metadata_filter.setdefault("role", normalize_role(parsed.role) or parsed.role)
        if parsed.patch:
            metadata_filter.setdefault("patch", parsed.patch)
        expand_terms = []
        if parsed.champion:
            expand_terms = [edge["target_id"] for edge in self.store.graph_neighbors("champion", parsed.champion, limit=10)]
        chunks = self.vector_index.search(query, filters=metadata_filter, limit=limit, expand_terms=expand_terms)
        if len(chunks) < limit:
            known_ids = {chunk.id for chunk in chunks}
            for chunk in self.store.search_chunks(metadata_filter, limit=limit):
                if chunk.id not in known_ids:
                    chunks.append(chunk)
                if len(chunks) >= limit:
                    break
        return [chunk.to_dict() for chunk in chunks[:limit]]

    def latest_metadata(self) -> dict[str, str] | None:
        snapshot = self.store.latest_snapshot()
        return snapshot_metadata(snapshot) if snapshot else None
