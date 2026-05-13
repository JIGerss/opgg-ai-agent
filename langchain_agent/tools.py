from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool

from retrieval.hybrid import HybridRetriever
from storage.sqlite_store import SQLiteStore, snapshot_metadata


def create_lol_langchain_tools(
    store: SQLiteStore,
    retriever: HybridRetriever,
    rebuild_vector_index: Any | None = None,
) -> list[StructuredTool]:
    def get_champion_stats(champion: str, role: str | None = None, patch: str | None = None) -> dict[str, Any]:
        """Get local OP.GG champion win rate, pick rate, ban rate, patch, source, and freshness."""
        snapshot = store.latest_snapshot(champion=champion, role=role, patch=patch)
        if not snapshot:
            return _not_found("champion_stats", champion=champion, role=role, patch=patch)
        return {
            "champion": snapshot["champion"],
            "role": snapshot["role"],
            **snapshot_metadata(snapshot),
            "stats": snapshot["stats"],
        }

    def get_build_recommendation(champion: str, role: str, patch: str | None = None) -> dict[str, Any]:
        """Get local OP.GG item build, rune page, skill order, patch, source, and freshness."""
        snapshot = store.latest_snapshot(champion=champion, role=role, patch=patch)
        if not snapshot:
            return _not_found("build_recommendation", champion=champion, role=role, patch=patch)
        return {
            "champion": snapshot["champion"],
            "role": snapshot["role"],
            **snapshot_metadata(snapshot),
            "builds": snapshot["builds"],
            "runes": snapshot["runes"],
            "skills": snapshot["skills"],
        }

    def get_matchup(champion: str, opponent: str, role: str, patch: str | None = None) -> dict[str, Any]:
        """Get local OP.GG matchup stats for a champion versus an opponent in a role."""
        matchup = store.get_matchup(champion=champion, opponent=opponent, role=role, patch=patch)
        if not matchup:
            return _not_found("matchup", champion=champion, opponent=opponent, role=role, patch=patch)
        return matchup

    def search_lol_knowledge(query: str) -> dict[str, Any]:
        """Search local LoL knowledge chunks with hybrid retrieval and graph expansion."""
        return {"query": query, "chunks": retriever.search(query)}

    def rebuild_vector_index_tool() -> dict[str, Any]:
        """Rebuild the local Chroma vector index from SQLite document chunks."""
        if rebuild_vector_index is None:
            return {"error": "not_available", "message": "Vector index rebuild is not available in this context."}
        return rebuild_vector_index()

    return [
        StructuredTool.from_function(get_champion_stats),
        StructuredTool.from_function(get_build_recommendation),
        StructuredTool.from_function(get_matchup),
        StructuredTool.from_function(search_lol_knowledge),
        StructuredTool.from_function(rebuild_vector_index_tool, name="rebuild_vector_index"),
    ]


def _not_found(kind: str, **kwargs: Any) -> dict[str, Any]:
    return {
        "error": "not_found",
        "kind": kind,
        "query": kwargs,
        "message": "No matching local snapshot is available. Run refresh_data or loosen filters.",
    }
