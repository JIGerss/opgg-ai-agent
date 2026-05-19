from datetime import UTC, datetime

import pytest
from langchain_core.embeddings import Embeddings

from ingestion.models import Build, ChampionAbility, ChampionDetail, ChampionSnapshot, ChampionStats, DocumentChunk, Item, Matchup, RuneSet, SkillOrder
from ingestion.chunker import build_chunks_for_champion_detail, build_chunks_for_item, build_chunks_for_snapshot
from rag.answerer import Answerer
from retrieval.hybrid import HybridRetriever, _fuse_results
from retrieval.bm25 import BM25Retriever
from retrieval.entity_aliases import EntityAlias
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


def _garen_snapshot() -> ChampionSnapshot:
    return ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Garen",
        role="top",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.521, pick_rate=0.072, ban_rate=0.032, games=99881),
        builds=[Build(items=["Stridebreaker", "Phantom Dancer", "Dead Man's Plate"], win_rate=0.548, pick_rate=0.311)],
        runes=[],
        skills=None,
        matchups=[Matchup(opponent="Fiora", win_rate=0.486, games=4321)],
    )


def test_store_upserts_snapshot_and_retriever_prefers_structured_stats(tmp_path):
    db = tmp_path / "lol.db"
    index_path = tmp_path / "vectors.json"
    store = SQLiteStore(db)
    index = LocalVectorIndex(index_path)
    store.initialize()
    store.upsert_snapshot(_snapshot())
    store.upsert_chunks(index.upsert_chunks_from_snapshot(_snapshot()))

    retriever = HybridRetriever(store, index)
    result = retriever.answer_structured("当前版本阿狸中单胜率和推荐出装")

    assert result is not None
    assert result["champion"] == "阿狸"
    assert result["champion_id"] == "Ahri"
    assert result["role"] == "mid"
    assert result["role_label"] == "中单"
    assert result["stats"]["win_rate"] == 0.518
    assert result["builds"][0]["items"] == ["Malignance", "Sorcerer's Shoes"]
    assert result["source"] == "opgg"
    assert result["freshness"] == "2026-05-12T07:00:00+00:00"


def test_chinese_build_question_uses_structured_sqlite_snapshot(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_snapshot(_garen_snapshot())
    store.upsert_chunks(index.upsert_chunks_from_snapshot(_garen_snapshot()))

    retriever = HybridRetriever(store, index)
    result = retriever.answer_structured("上单盖伦出什么？")

    assert result is not None
    assert result["champion"] == "盖伦"
    assert result["champion_id"] == "Garen"
    assert result["role"] == "top"
    assert result["role_label"] == "上单"
    assert result["builds"][0]["items"] == ["Stridebreaker", "Phantom Dancer", "Dead Man's Plate"]


def test_chinese_build_search_ranks_relevant_build_chunks_without_parser_filters(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_snapshot(_snapshot())
    store.upsert_chunks(index.upsert_chunks_from_snapshot(_snapshot(), champion_label="阿狸"))
    store.upsert_snapshot(_garen_snapshot())
    store.upsert_chunks(index.upsert_chunks_from_snapshot(_garen_snapshot(), champion_label="盖伦"))

    results = HybridRetriever(store, index).search("上单盖伦出什么？", limit=3)

    assert results
    assert results[0]["metadata"]["champion"] == "盖伦"
    assert results[0]["metadata"]["champion_id"] == "Garen"
    assert results[0]["metadata"]["role"] == "top"
    assert results[0]["metadata"]["section"] == "build"


def test_chinese_matchup_search_ranks_named_opponent_without_parser_filters(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="盖伦", canonical_id="Garen", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="菲奥娜", canonical_id="Fiora", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="贾克斯", canonical_id="Jax", locale="zh_CN", source="datadragon"),
        ]
    )
    snapshot = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Garen",
        role="top",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        matchups=[
            Matchup(opponent="Fiora", win_rate=0.486, games=4321),
            Matchup(opponent="Jax", win_rate=0.42, games=730),
        ],
    )
    snapshot = store.canonicalize_snapshot(snapshot)
    store.upsert_snapshot(snapshot)
    store.upsert_chunks(index.upsert_chunks_from_snapshot(snapshot, champion_label="盖伦"))

    results = HybridRetriever(store, index).search("盖伦上单打菲奥娜怎么样？", limit=3)

    assert results[0]["metadata"]["opponent"] == "菲奥娜"
    assert results[0]["metadata"]["opponent_id"] == "Fiora"
    assert "贾克斯" not in results[0]["text"]


def test_matchup_lookup_does_not_infer_reverse_direction_in_storage(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="盖伦", canonical_id="Garen", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="锐雯", canonical_id="Riven", locale="zh_CN", source="datadragon"),
        ]
    )
    store.upsert_snapshot(
        ChampionSnapshot(
            patch="16.10",
            region="global",
            tier="emerald_plus",
            champion="Garen",
            role="top",
            fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
            matchups=[Matchup(opponent="Riven", win_rate=0.56, games=1200)],
        )
    )

    assert store.get_matchup("锐雯", "盖伦", "上单") is None


def test_structured_matchup_question_without_role_builds_comprehensive_context(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="辛德拉", canonical_id="Syndra", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="安妮", canonical_id="Annie", locale="zh_CN", source="datadragon"),
        ]
    )
    syndra = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Syndra",
        role="mid",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.512, pick_rate=0.081, ban_rate=0.042, games=55000),
        builds=[Build(items=["卢登的伙伴", "法师之靴"], win_rate=0.536, pick_rate=0.32)],
        runes=[RuneSet(primary="巫术", keystone="奥术彗星", secondary="启迪", win_rate=0.524, pick_rate=0.41)],
        skills=SkillOrder(order=["Q", "W", "E"], win_rate=0.529, pick_rate=0.62),
        matchups=[Matchup(opponent="Annie", win_rate=0.487, games=2400)],
    )
    annie = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Annie",
        role="mid",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.506, pick_rate=0.044, ban_rate=0.019, games=31000),
        builds=[Build(items=["海克斯科技火箭腰带", "法师之靴"], win_rate=0.521, pick_rate=0.26)],
    )
    store.upsert_snapshot(syndra)
    store.upsert_snapshot(annie)
    store.upsert_chunks(index.upsert_chunks_from_snapshot(store.canonicalize_snapshot(syndra), champion_label="辛德拉"))
    store.upsert_chunks(index.upsert_chunks_from_snapshot(store.canonicalize_snapshot(annie), champion_label="安妮"))

    result = HybridRetriever(store, index).answer_structured("辛德拉怎么打安妮？")

    assert result is not None
    assert result["type"] == "matchup_analysis"
    assert result["champion"] == "辛德拉"
    assert result["opponent"] == "安妮"
    assert result["role"] == "mid"
    assert result["role_label"] == "中单"
    assert result["matchups"][0]["matchup"]["win_rate"] == 0.487
    assert result["champion_snapshot"]["builds"][0]["items"] == ["卢登的伙伴", "法师之靴"]
    assert result["opponent_snapshot"]["stats"]["win_rate"] == 0.506


def test_matchup_question_without_direct_matchup_still_returns_both_sides_and_chunks(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="劫", canonical_id="Zed", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="皎月", canonical_id="Diana", locale="zh_CN", source="datadragon"),
        ]
    )
    zed = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Zed",
        role="mid",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.503, pick_rate=0.071, ban_rate=0.182, games=47000),
        builds=[Build(items=["幽梦之灵", "亵渎九头蛇"], win_rate=0.529, pick_rate=0.27)],
    )
    diana = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Diana",
        role="mid",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.509, pick_rate=0.052, ban_rate=0.029, games=28000),
        builds=[Build(items=["纳什之牙", "影焰"], win_rate=0.517, pick_rate=0.22)],
    )
    store.upsert_snapshot(zed)
    store.upsert_snapshot(diana)
    store.upsert_chunks(index.upsert_chunks_from_snapshot(store.canonicalize_snapshot(zed), champion_label="劫"))
    store.upsert_chunks(index.upsert_chunks_from_snapshot(store.canonicalize_snapshot(diana), champion_label="皎月"))

    retriever = HybridRetriever(store, index)
    structured = retriever.answer_structured("劫怎么打皎月？")
    chunks = retriever.search("劫怎么打皎月？", limit=5)

    assert structured is not None
    assert structured["type"] == "matchup_analysis"
    assert structured["missing_direct_matchup"] is True
    assert structured["champion"] == "劫"
    assert structured["opponent"] == "皎月"
    assert structured["role"] == "mid"
    assert structured["matchups"] == []
    assert structured["champion_snapshot"]["builds"][0]["items"] == ["幽梦之灵", "亵渎九头蛇"]
    assert structured["opponent_snapshot"]["stats"]["win_rate"] == 0.509
    assert {chunk["metadata"]["champion_id"] for chunk in chunks} == {"Zed", "Diana"}
    assert {chunk["metadata"]["section"] for chunk in chunks} >= {"stats", "build"}


def test_chinese_build_search_scores_chinese_chunks(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    snapshot = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Garen",
        role="top",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.521, pick_rate=0.072, ban_rate=0.032, games=99881),
        builds=[Build(items=["挺进破坏者"], win_rate=0.548, pick_rate=0.311)],
    )
    store.upsert_snapshot(snapshot)
    store.upsert_chunks(index.upsert_chunks_from_snapshot(snapshot, champion_label="盖伦"))

    results = HybridRetriever(store, index).search("上单盖伦出什么？", limit=3)

    assert results[0]["metadata"]["champion_id"] == "Garen"
    assert results[0]["metadata"]["section"] == "build"
    assert results[0]["metadata"]["retrieval"] == "bm25"


def test_chinese_build_search_uses_metadata_fallback_when_rankers_miss(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    snapshot = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Garen",
        role="top",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.521, pick_rate=0.072, ban_rate=0.032, games=99881),
        builds=[Build(items=["挺进破坏者"], win_rate=0.548, pick_rate=0.311)],
    )
    store.upsert_snapshot(snapshot)
    store.upsert_chunks(build_chunks_for_snapshot(snapshot, champion_label="盖伦"))
    retriever = HybridRetriever(store, index)
    retriever.bm25.search = lambda *args, **kwargs: []

    results = retriever.search("上单盖伦出什么？", limit=3)

    assert {result["metadata"]["champion_id"] for result in results} == {"Garen"}
    assert "build" in {result["metadata"]["section"] for result in results}
    assert all(result["metadata"]["retrieval"] == "metadata" for result in results)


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


def test_bm25_retriever_scores_and_filters_sqlite_chunks(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    chunks = [
        chunk
        for chunk in build_chunks_for_snapshot(_snapshot())
        if chunk.metadata["section"] in {"build", "matchup"}
    ]
    store.upsert_chunks(chunks)

    results = BM25Retriever(store).search("Ahri Malignance build", filters={"role": "mid"}, limit=2)

    assert results[0]["metadata"]["section"] == "build"
    assert results[0]["metadata"]["retrieval"] == "bm25"
    assert results[0]["metadata"]["score"] > 0


def test_bm25_retriever_scans_chunks_beyond_first_thousand_rows(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    filler_chunks = [
        DocumentChunk(id=f"filler:{index}", text=f"unrelated filler chunk {index}", metadata={"section": "filler"})
        for index in range(1000)
    ]
    target = DocumentChunk(
        id="16.10:Ezreal:bot:build:0",
        text="探险家 / Ezreal / 伊泽瑞尔 下路 出装 推荐 女神之泪 三相之力 魔切",
        metadata={"champion_id": "Ezreal", "section": "build", "role": "bot"},
    )
    store.upsert_chunks([*filler_chunks, target])

    results = BM25Retriever(store).search("伊泽瑞尔 下路 出装", limit=1)

    assert results[0]["id"] == "16.10:Ezreal:bot:build:0"


def test_chunks_use_chinese_user_facing_text():
    chunks = build_chunks_for_snapshot(_snapshot(), champion_label="阿狸")
    by_section = {chunk.metadata["section"]: chunk.text for chunk in chunks}

    assert all("mid" not in chunk.text for chunk in chunks)
    assert all(chunk.metadata["role_label"] == "中单" for chunk in chunks)
    assert "胜率 51.8%" in by_section["stats"]
    assert "推荐出装 #1" in by_section["build"]
    assert "符文页 #1" in by_section["runes"]
    assert "技能顺序" in by_section["skills"]
    assert "对线 Syndra" in by_section["matchup"]


def test_hybrid_retriever_fuses_bm25_and_vector_results(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    snapshot = _snapshot()
    store.upsert_snapshot(snapshot)
    chunks = index.upsert_chunks_from_snapshot(snapshot)
    store.upsert_chunks(chunks)

    retriever = HybridRetriever(store, index)
    results = retriever.search("Ahri build into Syndra", filters={"role": "mid"}, limit=5)

    retrieval_sources = {
        source
        for chunk in results
        for source in chunk["metadata"].get("retrieval_sources", [chunk["metadata"].get("retrieval")])
    }
    assert "bm25" in retrieval_sources
    assert "vector" in retrieval_sources
    assert len({chunk["id"] for chunk in results}) == len(results)
    assert all("score" in chunk["metadata"] for chunk in results)


def test_fuse_results_uses_weighted_rrf_rank_instead_of_raw_score():
    bm25_results = [
        {"id": "bm25-high-raw", "text": "bm25 only", "metadata": {"score": 1000.0}},
        {"id": "shared", "text": "shared", "metadata": {"score": 1.0}},
    ]
    vector_results = [
        {"id": "shared", "text": "shared", "metadata": {"score": 0.01}},
        {"id": "vector-only", "text": "vector only", "metadata": {"score": 0.5}},
    ]

    results = _fuse_results(
        [("bm25", bm25_results, 1.0), ("vector", vector_results, 1.0)],
        limit=3,
        rrf_k=10,
    )

    assert [result["id"] for result in results] == ["shared", "bm25-high-raw", "vector-only"]
    assert results[0]["metadata"]["retrieval_sources"] == ["bm25", "vector"]
    assert results[0]["metadata"]["retrieval"] == "vector"
    assert results[0]["metadata"]["score"] == pytest.approx(1 / 12 + 1 / 11)
    assert results[1]["metadata"]["score"] == pytest.approx(1 / 11)
    assert results[2]["metadata"]["score"] == pytest.approx(1 / 12)


def test_hybrid_search_reranks_full_rrf_candidate_pool_before_final_limit(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    reranker = PromotesBuildReranker()
    retriever = HybridRetriever(store, index, candidate_limit=2, reranker=reranker)
    retriever.bm25.search = lambda *args, **kwargs: [
        {"id": "skill", "text": "Ahri Charm ability description", "metadata": {"section": "skills"}},
        {"id": "build", "text": "Ahri should build Malignance first item", "metadata": {"section": "build"}},
    ]

    results = retriever.search("Ahri build", limit=1)

    assert reranker.seen_ids == ["skill", "build"]
    assert reranker.seen_top_n == 1
    assert [result["id"] for result in results] == ["build"]
    assert results[0]["metadata"]["rrf_score"] > 0
    assert results[0]["metadata"]["rerank_score"] == 0.99
    assert results[0]["metadata"]["score"] == 0.99


def test_vector_index_uses_chroma_when_embeddings_are_configured(tmp_path):
    pytest.importorskip("langchain_chroma")
    index = LocalVectorIndex(
        tmp_path / "vectors.json",
        chroma_dir=tmp_path / "chroma",
        collection_name="test_lol_chunks",
        embeddings=KeywordEmbeddings(),
    )
    snapshot = _snapshot()

    index.upsert_chunks_from_snapshot(snapshot)
    results = index.search("Malignance build", filters={"section": "build"}, limit=1)

    assert results[0].id == "14.10:Ahri:mid:build:0"
    assert results[0].metadata["retrieval"] == "vector"
    assert isinstance(results[0].metadata["score"], float)


def test_vector_index_rebuilds_chroma_from_existing_chunks(tmp_path):
    pytest.importorskip("langchain_chroma")
    chunks = build_chunks_for_snapshot(_snapshot())
    index = LocalVectorIndex(
        tmp_path / "vectors.json",
        chroma_dir=tmp_path / "chroma",
        collection_name="test_rebuild_chunks",
        embeddings=KeywordEmbeddings(),
    )

    result = index.rebuild_chroma(chunks)
    results = index.search("Electrocute runes", filters={"section": "runes"}, limit=1)

    assert result == {"indexed_chunks": len(chunks), "collection": "test_rebuild_chunks"}
    assert results[0].metadata["retrieval"] == "vector"


def test_vector_index_rebuild_reports_missing_embedding_configuration(tmp_path):
    chunks = build_chunks_for_snapshot(_snapshot())
    index = LocalVectorIndex(tmp_path / "vectors.json", chroma_dir=tmp_path / "chroma")

    result = index.rebuild_chroma(chunks)

    assert result == {
        "indexed_chunks": 0,
        "collection": "lol_meta_chunks",
        "error": "Chroma embedding is not configured. Set OPENAI_EMBEDDING_BASE_URL and OPENAI_EMBEDDING_MODEL.",
    }


class KeywordEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            float("ahri" in lower),
            float("malignance" in lower),
            float("syndra" in lower),
            float("electrocute" in lower),
        ]


class PromotesBuildReranker:
    def __init__(self) -> None:
        self.seen_ids: list[str] = []
        self.seen_top_n: int | None = None

    @property
    def is_enabled(self) -> bool:
        return True

    def rerank(self, query: str, chunks: list[dict], top_n: int) -> list[dict]:
        self.seen_ids = [chunk["id"] for chunk in chunks]
        self.seen_top_n = top_n
        ranked = sorted(chunks, key=lambda chunk: chunk["metadata"].get("section") != "build")
        results = []
        for chunk in ranked[:top_n]:
            payload = {**chunk, "metadata": dict(chunk["metadata"])}
            payload["metadata"]["rerank_score"] = 0.99
            payload["metadata"]["score"] = 0.99
            results.append(payload)
        return results


def test_store_persists_entity_aliases_and_builds_champion_resolver(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="盖伦", canonical_id="Garen", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="德玛西亚之力", canonical_id="Garen", locale="zh_CN", source="datadragon"),
        ]
    )

    resolver = store.champion_alias_resolver()

    assert resolver.resolve("Garen") is None
    assert resolver.resolve("盖伦") == "Garen"
    assert resolver.resolve("德玛西亚之力") == "Garen"
    assert resolver.find_champions("上单盖伦出什么") == ["Garen"]


def test_champion_display_name_prefers_datadragon_official_name_over_short_overlay(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="凯特琳", canonical_id="Caitlyn", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="皮城女警", canonical_id="Caitlyn", locale="zh_CN", source="datadragon"),
        ]
    )

    assert store.champion_display_name("Caitlyn") == "凯特琳"


def test_store_normalizes_opgg_names_to_datadragon_ids_for_display_names(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="厄运小姐", canonical_id="MissFortune", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="赏金猎人", canonical_id="MissFortune", locale="zh_CN", source="datadragon"),
        ]
    )

    store.upsert_snapshot(
        ChampionSnapshot(
            patch="16.10",
            region="global",
            tier="emerald_plus",
            champion="Miss Fortune",
            role="bot",
            fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
            stats=ChampionStats(win_rate=0.51, pick_rate=0.1, ban_rate=0.03, games=1000),
        )
    )
    snapshot = store.latest_snapshot(champion="女枪", role="下路")

    assert snapshot["champion_id"] == "MissFortune"
    assert snapshot["champion"] == "厄运小姐"


def test_store_initialize_merges_duplicate_rows_after_canonical_display_backfill(tmp_path):
    db = tmp_path / "lol.db"
    store = SQLiteStore(db)
    store.initialize()
    store.upsert_entity_aliases(
        [EntityAlias(entity_type="champion", alias="厄运小姐", canonical_id="MissFortune", locale="zh_CN", source="datadragon")]
    )
    with store.connect() as conn:
        for champion in ["Miss Fortune", "女枪"]:
            conn.execute(
                """
                INSERT INTO champion_snapshots (
                    patch, champion_id, champion, role, region, tier, source, fetched_at,
                    stats_json, builds_json, runes_json, skills_json, matchups_json
                )
                VALUES ('16.10', ?, ?, 'bot', 'global', 'emerald_plus', 'opgg', '2026-05-14T07:00:00+00:00',
                    '{"win_rate": 0.51, "pick_rate": 0.1, "ban_rate": 0.03, "games": 1000}',
                    '[]', '[]', NULL, '[]')
                """,
                (champion, champion),
            )

    store.initialize()

    snapshots = store.list_snapshots()
    assert len(snapshots) == 1
    assert snapshots[0]["champion_id"] == "MissFortune"
    assert snapshots[0]["champion"] == "厄运小姐"


def test_store_localizes_matchup_opponents_and_keeps_canonical_opponent_id(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="盖伦", canonical_id="Garen", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="菲奥娜", canonical_id="Fiora", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="无双剑姬", canonical_id="Fiora", locale="zh_CN", source="datadragon"),
        ]
    )

    store.upsert_snapshot(_garen_snapshot())
    snapshot = store.latest_snapshot(champion="盖伦", role="上单")

    assert snapshot["champion"] == "盖伦"
    assert snapshot["champion_id"] == "Garen"
    assert snapshot["matchups"][0]["opponent"] == "菲奥娜"
    assert snapshot["matchups"][0]["opponent_id"] == "Fiora"


def test_chunks_use_localized_matchup_opponent_text_and_canonical_metadata():
    snapshot = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Garen",
        role="top",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        matchups=[Matchup(opponent="菲奥娜", opponent_id="Fiora", win_rate=0.486, games=4321)],
    )

    chunks = build_chunks_for_snapshot(snapshot, champion_label="盖伦")
    matchup_chunk = next(chunk for chunk in chunks if chunk.metadata["section"] == "matchup")

    assert "对线 菲奥娜" in matchup_chunk.text
    assert "Fiora" not in matchup_chunk.text
    assert matchup_chunk.metadata["opponent"] == "菲奥娜"
    assert matchup_chunk.metadata["opponent_id"] == "Fiora"


def test_store_initialize_removes_existing_non_chinese_aliases(tmp_path):
    db = tmp_path / "lol.db"
    store = SQLiteStore(db)
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="盖伦", canonical_id="Garen", locale="zh_CN", source="datadragon"),
        ]
    )

    with store.connect() as conn:
        conn.execute(
            """
            INSERT INTO entity_aliases (entity_type, alias, canonical_id, locale, source, updated_at)
            VALUES ('champion', 'Garen', 'Garen', 'en_US', 'legacy', '2026-05-15T00:00:00+00:00')
            """
        )

    store.initialize()

    aliases = store.list_entity_aliases()
    assert [(alias.alias, alias.locale) for alias in aliases] == [("盖伦", "zh_CN")]
    assert store.champion_alias_resolver().resolve("Garen") is None


def test_store_initialize_drops_legacy_champions_table(tmp_path):
    db = tmp_path / "lol.db"
    store = SQLiteStore(db)
    with store.connect() as conn:
        conn.execute("CREATE TABLE champions (id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO champions (id) VALUES ('Ahri')")

    store.initialize()

    with store.connect() as conn:
        table = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'champions'").fetchone()
    assert table is None


def test_store_initialize_drops_legacy_graph_edges_table(tmp_path):
    db = tmp_path / "lol.db"
    store = SQLiteStore(db)
    with store.connect() as conn:
        conn.execute("CREATE TABLE graph_edges (source_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO graph_edges (source_id) VALUES ('Ahri')")

    store.initialize()
    store.upsert_snapshot(_snapshot())

    with store.connect() as conn:
        table = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'graph_edges'").fetchone()
    assert table is None


def test_store_lists_unique_alias_champion_ids(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="厄运小姐", canonical_id="MissFortune", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="赏金猎人", canonical_id="MissFortune", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="盖伦", canonical_id="Garen", locale="zh_CN", source="datadragon"),
        ]
    )

    assert store.list_alias_champion_ids() == ["Garen", "MissFortune"]


def test_store_canonical_id_uses_alias_internal_alias_and_snapshot_ids(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    store.upsert_entity_aliases([EntityAlias(entity_type="champion", alias="厄运小姐", canonical_id="MissFortune", locale="zh_CN", source="datadragon")])
    store.upsert_snapshot(
        ChampionSnapshot(
            patch="16.10",
            region="global",
            tier="emerald_plus",
            champion="Velkoz",
            role="mid",
            fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        )
    )

    assert store.canonical_champion_id("厄运小姐") == "MissFortune"
    assert store.canonical_champion_id("Miss Fortune") == "MissFortune"
    assert store.canonical_champion_id("Vel'Koz") == "Velkoz"


def test_store_canonicalizes_snapshot_champion_id_and_alias_queries(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="盖伦", canonical_id="Garen", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="Garen", canonical_id="Garen", locale="en_US", source="datadragon"),
        ]
    )
    localized_snapshot = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="盖伦",
        role="top",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.521, pick_rate=0.072, ban_rate=0.032, games=99881),
        builds=[Build(items=["挺进破坏者"], win_rate=0.548, pick_rate=0.311)],
    )

    canonical = store.canonicalize_snapshot(localized_snapshot)
    store.upsert_snapshot(canonical)

    by_english = store.latest_snapshot(champion="Garen", role="top")
    by_chinese = store.latest_snapshot(champion="盖伦", role="top")
    assert canonical.champion == "Garen"
    assert by_english["champion"] == "盖伦"
    assert by_english["champion_id"] == "Garen"
    assert by_chinese["champion_id"] == "Garen"


def test_chunks_include_canonical_id_and_bilingual_entity_text():
    snapshot = ChampionSnapshot(
        patch="16.10",
        region="global",
        tier="emerald_plus",
        champion="Garen",
        role="top",
        fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.521, pick_rate=0.072, ban_rate=0.032, games=99881),
        builds=[Build(items=["挺进破坏者"], win_rate=0.548, pick_rate=0.311)],
    )

    chunks = build_chunks_for_snapshot(snapshot, champion_label="盖伦")
    build_chunk = next(chunk for chunk in chunks if chunk.metadata["section"] == "build")

    assert build_chunk.metadata["champion_id"] == "Garen"
    assert build_chunk.metadata["champion"] == "盖伦"
    assert build_chunk.metadata["champion_label"] == "盖伦"
    assert build_chunk.metadata["role_label"] == "上单"
    assert "盖伦 / Garen 上单 出什么装备参考，推荐出装" in build_chunk.text


def test_hybrid_search_finds_datadragon_champion_ability_chunks_without_parser_filters(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    detail = ChampionDetail(
        id="Ahri",
        key="103",
        name="Ahri",
        title="Nine-Tailed Fox",
        tags=["Mage"],
        blurb="Ahri blurb.",
        lore="Ahri lore.",
        ally_tips=[],
        enemy_tips=[],
        passive=ChampionAbility(key="P", name="Essence Theft", description="Passive text."),
        abilities=[ChampionAbility(key="E", name="Charm", description="Charms an enemy.")],
        patch="16.10.1",
        locale="en_US",
    )
    chunks = build_chunks_for_champion_detail(detail)
    store.upsert_chunks(chunks)
    index.upsert(chunks)

    results = HybridRetriever(store, index).search("Ahri Charm ability", limit=2)

    assert results[0]["metadata"]["source_type"] == "datadragon_champion"
    assert results[0]["metadata"]["section"] == "ability"
    assert "Charm" in results[0]["text"]


def test_hybrid_search_finds_datadragon_item_chunks_without_parser_filters(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    item = Item(
        id="1001",
        name="Boots",
        description="Move faster.",
        plaintext="Move faster.",
        gold_base=300,
        gold_total=300,
        gold_sell=210,
        purchasable=True,
        tags=["Boots"],
        maps={"11": True},
        from_items=[],
        into_items=["3006"],
        patch="16.10.1",
        locale="en_US",
    )
    chunks = build_chunks_for_item(item)
    store.upsert_chunks(chunks)
    index.upsert(chunks)

    results = HybridRetriever(store, index).search("Boots move speed item", limit=2)

    assert results[0]["metadata"]["source_type"] == "datadragon_item"
    assert results[0]["metadata"]["section"] == "item"
    assert "Boots" in results[0]["text"]
