from datetime import UTC, datetime

from ingestion.models import (
    Build,
    Champion,
    ChampionSnapshot,
    ChampionStats,
    Matchup,
    RuneSet,
    SkillOrder,
)
from rag.answerer import Answerer
from retrieval.hybrid import HybridRetriever
from storage.sqlite_store import SQLiteStore
from storage.vector_index import LocalVectorIndex


def _snapshot() -> ChampionSnapshot:
    return ChampionSnapshot(
        patch="14.10",
        region="global",
        tier="emerald_plus",
        champion="Ahri",
        role="mid",
        fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.518, pick_rate=0.094, ban_rate=0.071, games=186543),
        builds=[Build(items=["Malignance", "Sorcerer's Shoes"], win_rate=0.541, pick_rate=0.284)],
        runes=[RuneSet(primary="Domination", keystone="Electrocute", secondary="Sorcery", win_rate=0.526, pick_rate=0.402)],
        skills=SkillOrder(order=["Q", "W", "E"], win_rate=0.522, pick_rate=0.633),
        matchups=[Matchup(opponent="Syndra", win_rate=0.492, games=8132)],
    )


def test_store_upserts_snapshot_and_retriever_prefers_structured_stats(tmp_path):
    db = tmp_path / "lol.db"
    index_path = tmp_path / "vectors.json"
    store = SQLiteStore(db)
    index = LocalVectorIndex(index_path)
    store.initialize()
    store.upsert_champions([Champion(id="Ahri", key="103", name="Ahri", title="the Nine-Tailed Fox", tags=["Mage"], blurb="Mage.", patch="14.10.1")])
    store.upsert_snapshot(_snapshot())
    store.upsert_chunks(index.upsert_chunks_from_snapshot(_snapshot()))

    retriever = HybridRetriever(store, index)
    result = retriever.answer_structured("Global Emerald+ 当前版本 Ahri mid 胜率和推荐出装")

    assert result is not None
    assert result["champion"] == "Ahri"
    assert result["role"] == "mid"
    assert result["stats"]["win_rate"] == 0.518
    assert result["builds"][0]["items"] == ["Malignance", "Sorcerer's Shoes"]
    assert result["source"] == "opgg"
    assert result["freshness"] == "2026-05-12T07:00:00+00:00"


def test_answerer_includes_patch_source_and_freshness(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_snapshot(_snapshot())
    chunks = index.upsert_chunks_from_snapshot(_snapshot())
    store.upsert_chunks(chunks)

    answer = Answerer(HybridRetriever(store, index)).ask("Aatrox top 打 Fiora 怎么样")

    assert "data" in answer
    assert answer["patch"] == "14.10"
    assert answer["source"] == "opgg"
    assert answer["freshness"] == "2026-05-12T07:00:00+00:00"
