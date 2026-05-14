from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from .tools import LolTools

mcp = FastMCP("OPGG LoL Meta Agent")
_tools: LolTools | None = None


def get_tools() -> LolTools:
    global _tools
    if _tools is None:
        _tools = LolTools()
    return _tools


@mcp.tool()
def refresh_data(source: str = "all", mode: str | None = None, limit: int | None = None) -> dict[str, Any]:
    """Refresh local Riot/Data Dragon and OP.GG data. Mode: manual, popular, or all. Limit caps OP.GG targets."""
    return get_tools().refresh_data(source, mode=mode, limit=limit)


@mcp.tool()
def refresh_status() -> dict[str, Any]:
    """Return recent OP.GG batch refresh attempts and success/failure summary."""
    return get_tools().refresh_status()


@mcp.tool()
def rebuild_vector_index() -> dict[str, Any]:
    """Rebuild the local Chroma vector index from SQLite document chunks."""
    return get_tools().rebuild_vector_index()


@mcp.tool()
def get_champion_stats(champion: str, role: str | None = None, patch: str | None = None) -> dict[str, Any]:
    """Return structured Global Emerald+ champion stats from the local OP.GG snapshot."""
    return get_tools().get_champion_stats(champion, role=role, patch=patch)


@mcp.tool()
def get_build_recommendation(champion: str, role: str, patch: str | None = None) -> dict[str, Any]:
    """Return build, rune, and skill recommendations for a champion and role."""
    return get_tools().get_build_recommendation(champion, role=role, patch=patch)


@mcp.tool()
def get_matchup(champion: str, opponent: str, role: str, patch: str | None = None) -> dict[str, Any]:
    """Return local matchup stats for a champion versus an opponent in a role."""
    return get_tools().get_matchup(champion, opponent=opponent, role=role, patch=patch)


@mcp.tool()
def ask_lol_meta(question: str) -> dict[str, Any]:
    """Answer a League meta question using structured stats first, then hybrid retrieval."""
    return get_tools().ask_lol_meta(question)


@mcp.tool()
def search_lol_knowledge(query: str, filters: dict[str, str] | None = None) -> dict[str, Any]:
    """Search local League knowledge chunks with optional metadata filters."""
    return get_tools().search_lol_knowledge(query, filters=filters)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
