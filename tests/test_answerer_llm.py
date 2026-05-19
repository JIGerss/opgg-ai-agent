from datetime import UTC, datetime

from ingestion.chunker import build_chunks_for_snapshot
from ingestion.models import ChampionSnapshot, ChampionStats
from rag.answerer import Answerer
from retrieval.hybrid import HybridRetriever
from storage.sqlite_store import SQLiteStore
from storage.vector_index import LocalVectorIndex


class FakeGenerator:
    def __init__(self) -> None:
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return "Generated answer with cited patch and source."


def test_answerer_uses_generator_and_preserves_source_metadata(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    snapshot = ChampionSnapshot(
        patch="14.10",
        region="global",
        tier="emerald_plus",
        champion="Ahri",
        role="mid",
        fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.518, pick_rate=0.094, ban_rate=0.071, games=186543),
    )
    store.upsert_snapshot(snapshot)
    chunks = build_chunks_for_snapshot(snapshot, champion_label="阿狸")
    store.upsert_chunks(chunks)
    index.upsert(chunks)
    generator = FakeGenerator()
    answerer = Answerer(HybridRetriever(store, index), generator=generator)

    answer = answerer.ask("阿狸中单胜率怎么样")

    assert answer["answer"] == "Generated answer with cited patch and source."
    assert answer["patch"] == "14.10"
    assert answer["source"] == "opgg"
    assert answer["freshness"] == "2026-05-12T07:00:00+00:00"
    assert answer["generation"] == {"used": True, "provider": "langchain"}
    assert "本地 RAG 检索上下文 JSON" in generator.calls[0][1].content
    assert "胜率 51.8%" in generator.calls[0][1].content
