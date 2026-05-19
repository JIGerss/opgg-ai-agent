from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
from typing import Any

from langchain_core.tools import StructuredTool

from retrieval.hybrid import HybridRetriever
from storage.sqlite_store import SQLiteStore, snapshot_metadata

_TOOL_CALL_COUNTS: ContextVar[dict[str, int] | None] = ContextVar("lol_tool_call_counts", default=None)
_TOOL_CALL_LIMIT: ContextVar[int | None] = ContextVar("lol_tool_call_limit", default=None)


@contextmanager
def tool_call_limit_scope(limit: int | None) -> Iterator[None]:
    counts_token = _TOOL_CALL_COUNTS.set({})
    limit_token = _TOOL_CALL_LIMIT.set(max(0, limit) if limit is not None else None)
    try:
        yield
    finally:
        _TOOL_CALL_LIMIT.reset(limit_token)
        _TOOL_CALL_COUNTS.reset(counts_token)


def create_lol_langchain_tools(
    store: SQLiteStore,
    retriever: HybridRetriever,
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

    def search_lol_knowledge(query: str) -> dict[str, Any]:
        """Search local LoL knowledge chunks with hybrid retrieval."""
        return {"query": query, "chunks": retriever.search(query)}

    return [
        StructuredTool.from_function(_limit_tool_calls("get_champion_stats", get_champion_stats), name="get_champion_stats"),
        StructuredTool.from_function(_limit_tool_calls("search_lol_knowledge", search_lol_knowledge), name="search_lol_knowledge"),
    ]


def _limit_tool_calls(name: str, func: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    def wrapped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        limit = _TOOL_CALL_LIMIT.get()
        counts = _TOOL_CALL_COUNTS.get()
        if limit is None or counts is None:
            return func(*args, **kwargs)

        current = counts.get(name, 0)
        if current >= limit:
            return {
                "error": "tool_call_limit_exceeded",
                "tool": name,
                "limit": limit,
                "message": f"{name} reached the per-turn tool call limit of {limit}.",
            }
        counts[name] = current + 1
        return func(*args, **kwargs)

    wrapped.__name__ = name
    wrapped.__doc__ = func.__doc__
    wrapped.__annotations__ = dict(getattr(func, "__annotations__", {}))
    wrapped.__signature__ = inspect.signature(func)  # type: ignore[attr-defined]
    return wrapped


def _not_found(kind: str, **kwargs: Any) -> dict[str, Any]:
    return {
        "error": "not_found",
        "kind": kind,
        "query": kwargs,
        "message": "No matching local snapshot is available. Run /refresh locally or loosen filters.",
    }
