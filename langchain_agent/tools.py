from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool

from retrieval.entity_aliases import DEFAULT_CHAMPION_ALIAS_OVERLAY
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

    def find_matchups(champion: str, opponent: str, role: str | None = None, patch: str | None = None) -> dict[str, Any]:
        """Find local OP.GG matchup context for two champions. Role is optional."""
        matchups = store.find_matchups(champion=champion, opponent=opponent, role=role, patch=patch)
        if matchups:
            return {"champion": champion, "opponent": opponent, "role": role, "patch": patch, "matchups": matchups}
        structured = retriever.answer_structured(f"{champion} {role or ''} 打 {opponent} {patch or ''}".strip())
        if structured and structured.get("type") == "matchup_analysis":
            return structured
        return _not_found("matchup", champion=champion, opponent=opponent, role=role, patch=patch)

    def search_champion_entities(query: str, limit: int = 8) -> dict[str, Any]:
        """Search Chinese champion aliases and display names by partial user text."""
        candidates = _search_champion_entities(store, query, limit=limit)
        return {"query": query, "candidates": candidates}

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
        StructuredTool.from_function(find_matchups),
        StructuredTool.from_function(search_champion_entities),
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


def _search_champion_entities(store: SQLiteStore, query: str, limit: int) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        return []
    aliases: dict[tuple[str, str], str] = {}
    for alias, champion_id in DEFAULT_CHAMPION_ALIAS_OVERLAY.items():
        if _contains_cjk(alias):
            aliases[(alias, champion_id)] = "overlay"
    for alias in store.list_entity_aliases("champion"):
        if _contains_cjk(alias.alias):
            aliases[(alias.alias, alias.canonical_id)] = alias.source

    scored: list[tuple[int, str, str, str]] = []
    for (alias, champion_id), source in aliases.items():
        if alias == query:
            score = 0
        elif alias in query:
            score = 1
        elif query in alias:
            score = 2
        else:
            continue
        scored.append((score, alias, champion_id, source))

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for _score, alias, champion_id, source in sorted(scored, key=lambda item: (item[0], len(item[1]), item[1])):
        if champion_id in seen:
            continue
        seen.add(champion_id)
        results.append(
            {
                "champion_id": champion_id,
                "display_name": store.champion_display_name(champion_id) or alias,
                "matched_alias": alias,
                "source": source,
            }
        )
        if len(results) >= limit:
            break
    return results


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)
