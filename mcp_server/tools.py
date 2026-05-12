from __future__ import annotations

from typing import Any

from config import Settings
from ingestion.pipeline import RefreshPipeline
from rag.answerer import Answerer
from rag.llm import OpenAICompatibleChatGenerator
from retrieval.hybrid import HybridRetriever
from storage.sqlite_store import SQLiteStore, snapshot_metadata
from storage.vector_index import LocalVectorIndex


class LolTools:
    def __init__(
        self,
        store: SQLiteStore | None = None,
        vector_index: LocalVectorIndex | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.store = store or SQLiteStore(self.settings.sqlite_path)
        self.vector_index = vector_index or LocalVectorIndex(self.settings.vector_index_path)
        self.store.initialize()
        self.retriever = HybridRetriever(self.store, self.vector_index)
        self.answerer = Answerer(self.retriever, generator=self._build_generator())

    def refresh_data(self, source: str = "all") -> dict[str, Any]:
        pipeline = RefreshPipeline(self.settings, self.store, self.vector_index)
        result = pipeline.refresh(source=source)
        payload = result.to_dict()
        payload["freshness_policy"] = "Old successful snapshots are retained when a refresh source fails."
        return payload

    def get_champion_stats(self, champion: str, role: str | None = None, patch: str | None = None) -> dict[str, Any]:
        snapshot = self.store.latest_snapshot(champion=champion, role=role, patch=patch)
        if not snapshot:
            return _not_found("champion_stats", champion=champion, role=role, patch=patch)
        return {
            "champion": snapshot["champion"],
            "role": snapshot["role"],
            **snapshot_metadata(snapshot),
            "stats": snapshot["stats"],
        }

    def get_build_recommendation(self, champion: str, role: str, patch: str | None = None) -> dict[str, Any]:
        snapshot = self.store.latest_snapshot(champion=champion, role=role, patch=patch)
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

    def get_matchup(self, champion: str, opponent: str, role: str, patch: str | None = None) -> dict[str, Any]:
        matchup = self.store.get_matchup(champion=champion, opponent=opponent, role=role, patch=patch)
        if not matchup:
            return _not_found("matchup", champion=champion, opponent=opponent, role=role, patch=patch)
        return matchup

    def ask_lol_meta(self, question: str) -> dict[str, Any]:
        return self.answerer.ask(question)

    def search_lol_knowledge(self, query: str, filters: dict[str, str] | None = None) -> dict[str, Any]:
        return {"query": query, "filters": filters or {}, "chunks": self.retriever.search(query, filters=filters)}

    def _build_generator(self) -> OpenAICompatibleChatGenerator | None:
        if not self.settings.openai_api_key or not self.settings.openai_model:
            return None
        return OpenAICompatibleChatGenerator(
            api_key=self.settings.openai_api_key,
            model=self.settings.openai_model,
            base_url=self.settings.openai_base_url,
        )


def _not_found(kind: str, **kwargs: Any) -> dict[str, Any]:
    return {
        "error": "not_found",
        "kind": kind,
        "query": kwargs,
        "message": "No matching local snapshot is available. Run refresh_data or loosen filters.",
    }
