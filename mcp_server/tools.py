from __future__ import annotations

from datetime import datetime
from typing import Any

from config import Settings
from ingestion.chunker import build_chunks_for_snapshot
from ingestion.models import Build, ChampionSnapshot, ChampionStats, Matchup, RuneSet, SkillOrder
from ingestion.pipeline import RefreshPipeline
from ingestion.riot import DataDragonAdapter
from langchain_agent.models import build_langchain_chat_model, build_langchain_embeddings
from langchain_agent.tools import create_lol_langchain_tools
from langchain_agent.workflow import LangChainLolWorkflow
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import HttpReranker
from storage.sqlite_store import SQLiteStore, snapshot_metadata
from storage.vector_index import LocalVectorIndex


class LolTools:
    def __init__(
        self,
        store: SQLiteStore | None = None,
        vector_index: LocalVectorIndex | None = None,
        settings: Settings | None = None,
        riot: DataDragonAdapter | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.riot = riot or DataDragonAdapter()
        self.store = store or SQLiteStore(self.settings.sqlite_path)
        self.vector_index = vector_index or LocalVectorIndex(
            self.settings.vector_index_path,
            chroma_dir=self.settings.chroma_dir,
            collection_name=self.settings.chroma_collection,
            embeddings=build_langchain_embeddings(self.settings),
        )
        self.store.initialize()
        reranker = HttpReranker(
            base_url=self.settings.rag_rerank_base_url,
            model=self.settings.rag_rerank_model,
            timeout_seconds=self.settings.rag_rerank_timeout_seconds,
        )
        self.retriever = HybridRetriever(
            self.store,
            self.vector_index,
            candidate_limit=self.settings.rag_candidate_limit,
            final_limit=self.settings.rag_final_limit,
            rrf_k=self.settings.rag_rrf_k,
            bm25_weight=self.settings.rag_bm25_weight,
            vector_weight=self.settings.rag_vector_weight,
            reranker=reranker,
            rerank_top_n=self.settings.rag_rerank_top_n,
        )
        self.langchain_tools = create_lol_langchain_tools(
            store=self.store,
            retriever=self.retriever,
        )
        self.answerer = LangChainLolWorkflow(
            self.retriever,
            model=build_langchain_chat_model(self.settings),
            tools=self.langchain_tools,
            max_tool_calls_per_tool=self.settings.agent_max_tool_calls_per_tool,
        )

    def refresh_data(self, mode: str | None = None, limit: int | None = None) -> dict[str, Any]:
        pipeline = RefreshPipeline(self.settings, self.store, self.vector_index, riot=self.riot)
        result = pipeline.refresh(mode=mode, limit=limit)
        payload = result.to_dict()
        payload["freshness_policy"] = "Old successful snapshots are retained when a refresh source fails."
        return payload

    def refresh_status(self) -> dict[str, Any]:
        return self.store.refresh_status()

    def rebuild_vector_index(self) -> dict[str, Any]:
        chunks = self._regenerate_chunks_from_snapshots()
        if not chunks:
            chunks = self.store.search_chunks(limit=100000)
        if chunks:
            self.vector_index.upsert(chunks)
        result = self.vector_index.rebuild_chroma(chunks)
        result["embedding_model"] = self.settings.openai_embedding_model or ("configured" if self.vector_index.embeddings else None)
        result["chunks_available"] = len(chunks)
        return result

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

    def get_matchup(self, champion: str, opponent: str, role: str, patch: str | None = None) -> dict[str, Any]:
        matchup = self.store.get_matchup(champion=champion, opponent=opponent, role=role, patch=patch)
        if not matchup:
            return _not_found("matchup", champion=champion, opponent=opponent, role=role, patch=patch)
        return matchup

    def get_datadragon_champion(self, champion: str, patch: str | None = None) -> dict[str, Any]:
        champions = self.riot.fetch_champions(patch=patch, locale="zh_CN")
        query = _normalize_entity_key(champion)
        for candidate in champions:
            if _normalize_entity_key(candidate.name) == query:
                return {"champion": candidate.to_dict(), "matched_by": "name", "locale": "zh_CN"}
        for candidate in champions:
            if _normalize_entity_key(candidate.title) == query:
                return {"champion": candidate.to_dict(), "matched_by": "title", "locale": "zh_CN"}
        for candidate in champions:
            if _normalize_entity_key(candidate.id) == query:
                return {"champion": candidate.to_dict(), "matched_by": "id", "locale": "zh_CN"}
        return _not_found("datadragon_champion", champion=champion, patch=patch, locale="zh_CN")

    def ask_lol_meta(self, question: str) -> dict[str, Any]:
        return self.answerer.ask(question)

    def search_lol_knowledge(self, query: str, filters: dict[str, str] | None = None) -> dict[str, Any]:
        return {"query": query, "filters": filters or {}, "chunks": self.retriever.search(query, filters=filters)}

    def _regenerate_chunks_from_snapshots(self) -> list[Any]:
        snapshots = self.store.list_snapshots(limit=100000)
        generated_chunks = []
        for snapshot in snapshots:
            snapshot_model = _snapshot_from_dict(snapshot)
            generated_chunks.extend(
                build_chunks_for_snapshot(
                    snapshot_model,
                    champion_label=self.store.champion_display_name(snapshot_model.champion),
                    aliases=self.store.champion_aliases(snapshot_model.champion),
                )
            )
        if not generated_chunks:
            return []

        preserved_chunks = [
            chunk
            for chunk in self.store.search_chunks(limit=100000)
            if str(chunk.metadata.get("source_type", "")).startswith("datadragon_")
        ]
        chunks = [*preserved_chunks, *generated_chunks]
        self.store.replace_chunks(chunks)
        return chunks


def _not_found(kind: str, **kwargs: Any) -> dict[str, Any]:
    return {
        "error": "not_found",
        "kind": kind,
        "query": kwargs,
        "message": "No matching local snapshot is available. Run /refresh locally or loosen filters.",
    }


def _normalize_entity_key(value: str) -> str:
    return "".join(char for char in value.casefold() if char.isalnum() or "\u4e00" <= char <= "\u9fff")


def _snapshot_from_dict(data: dict[str, Any]) -> ChampionSnapshot:
    stats = data.get("stats")
    skills = data.get("skills")
    return ChampionSnapshot(
        patch=data["patch"],
        region=data["region"],
        tier=data["tier"],
        champion=data.get("champion_id") or data["champion"],
        role=data["role"],
        fetched_at=datetime.fromisoformat(data["freshness"]),
        stats=ChampionStats(**stats) if stats else None,
        builds=[Build(**build) for build in data.get("builds", [])],
        runes=[RuneSet(**rune) for rune in data.get("runes", [])],
        skills=SkillOrder(**skills) if skills else None,
        matchups=[Matchup(**matchup) for matchup in data.get("matchups", [])],
        source=data["source"],
    )
