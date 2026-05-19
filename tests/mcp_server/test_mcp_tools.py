from datetime import UTC, datetime

from config import Settings
from ingestion.models import Build, Champion, ChampionSnapshot, ChampionStats
from ingestion.models import DocumentChunk
from langchain_agent.workflow import LangChainLolWorkflow
from mcp_server.tools import LolTools
from storage.sqlite_store import SQLiteStore
from storage.vector_index import LocalVectorIndex


def test_mcp_tool_get_champion_stats_returns_stable_schema(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_snapshot(
        ChampionSnapshot(
            patch="14.10",
            region="global",
            tier="emerald_plus",
            champion="Ahri",
            role="mid",
            fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
            stats=ChampionStats(win_rate=0.518, pick_rate=0.094, ban_rate=0.071, games=186543),
        )
    )
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    result = tools.get_champion_stats("Ahri", role="mid")

    assert result == {
        "champion": "阿狸",
        "role": "mid",
        "patch": "14.10",
        "champion_id": "Ahri",
        "role_label": "中单",
        "region": "global",
        "tier": "emerald_plus",
        "source": "opgg",
        "freshness": "2026-05-12T07:00:00+00:00",
        "stats": {"win_rate": 0.518, "pick_rate": 0.094, "ban_rate": 0.071, "games": 186543},
    }


def test_lol_tools_uses_langchain_workflow_for_meta_questions(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    assert isinstance(tools.answerer, LangChainLolWorkflow)
    assert tools.answerer.max_tool_calls_per_tool == 5


def test_lol_tools_does_not_expose_stream_lol_meta(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    assert not hasattr(tools, "stream_lol_meta")


def test_lol_tools_does_not_expose_duplicate_build_recommendation_tool(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    assert not hasattr(tools, "get_build_recommendation")


def test_mcp_tool_rebuild_vector_index_indexes_sqlite_chunks(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(
        tmp_path / "vectors.json",
        chroma_dir=tmp_path / "chroma",
        collection_name="mcp_rebuild",
        embeddings=KeywordEmbeddings(),
    )
    store.initialize()
    snapshot = ChampionSnapshot(
        patch="14.10",
        region="global",
        tier="emerald_plus",
        champion="Ahri",
        role="mid",
        fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.518, pick_rate=0.094, ban_rate=0.071, games=186543),
        builds=[Build(items=["Malignance"], win_rate=0.541, pick_rate=0.284)],
    )
    store.upsert_chunks(index.upsert_chunks_from_snapshot(snapshot))
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    result = tools.rebuild_vector_index()

    assert result["indexed_chunks"] == 2
    assert result["collection"] == "mcp_rebuild"
    assert result["embedding_model"] == "configured"


def test_mcp_tool_rebuild_vector_index_regenerates_chunks_from_snapshots(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(
        tmp_path / "vectors.json",
        chroma_dir=tmp_path / "chroma",
        collection_name="mcp_rebuild_from_snapshots",
        embeddings=KeywordEmbeddings(),
    )
    store.initialize()
    store.upsert_snapshot(
        ChampionSnapshot(
            patch="14.10",
            region="global",
            tier="emerald_plus",
            champion="Ahri",
            role="mid",
            fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
            stats=ChampionStats(win_rate=0.518, pick_rate=0.094, ban_rate=0.071, games=186543),
            builds=[Build(items=["Malignance"], win_rate=0.541, pick_rate=0.284)],
        )
    )
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    result = tools.rebuild_vector_index()
    chunks = store.search_chunks(limit=10)

    assert result["indexed_chunks"] == 2
    assert result["chunks_available"] == 2
    assert any("胜率 51.8%" in chunk.text for chunk in chunks)
    assert any("推荐出装 #1" in chunk.text for chunk in chunks)


def test_mcp_tool_rebuild_vector_index_replaces_stale_sqlite_chunks(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_chunks(
        [
            DocumentChunk(
                id="stale:chunk",
                text="阿狸 中单 对线 Malzahar：旧数据。",
                metadata={"patch": "16.10", "section": "matchup"},
            )
        ]
    )
    store.upsert_snapshot(
        ChampionSnapshot(
            patch="14.10",
            region="global",
            tier="emerald_plus",
            champion="Ahri",
            role="mid",
            fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
            stats=ChampionStats(win_rate=0.518, pick_rate=0.094, ban_rate=0.071, games=186543),
        )
    )
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    tools.rebuild_vector_index()
    chunks = store.search_chunks(limit=10)

    assert all(chunk.id != "stale:chunk" for chunk in chunks)
    assert all("Malzahar" not in chunk.text for chunk in chunks)


def test_mcp_tool_rebuild_vector_index_preserves_datadragon_chunks(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_chunks(
        [
            DocumentChunk(
                id="16.10.1:champion:Ahri:profile",
                text="Ahri profile from Data Dragon.",
                metadata={
                    "source_type": "datadragon_champion",
                    "section": "profile",
                    "champion_id": "Ahri",
                    "champion": "Ahri",
                    "patch": "16.10.1",
                    "source": "datadragon",
                    "freshness": "16.10.1",
                },
            )
        ]
    )
    store.upsert_snapshot(
        ChampionSnapshot(
            patch="14.10",
            region="global",
            tier="emerald_plus",
            champion="Ahri",
            role="mid",
            fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
            stats=ChampionStats(win_rate=0.518, pick_rate=0.094, ban_rate=0.071, games=186543),
        )
    )
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    tools.rebuild_vector_index()
    chunks = store.search_chunks(limit=10)

    assert any(chunk.id == "16.10.1:champion:Ahri:profile" for chunk in chunks)
    assert any(chunk.metadata.get("source_type") == "opgg_snapshot" for chunk in chunks)


def test_mcp_tool_refresh_status_returns_attempt_summary(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.record_refresh_attempt("opgg", "Ahri", "mid", "success", patch="14.10")
    store.record_refresh_attempt("opgg", "Aatrox", "top", "failed", message="blocked")
    tools = LolTools(store=store, vector_index=index, settings=Settings())

    status = tools.refresh_status()

    assert status["summary"] == {"success": 1, "failed": 1}
    assert [attempt["status"] for attempt in status["attempts"]] == ["success", "failed"]


def test_mcp_server_tool_list_does_not_expose_refresh_data():
    from mcp_server import server

    tool_names = set(server.mcp._tool_manager._tools)

    assert "refresh_data" not in tool_names
    assert "refresh_status" in tool_names
    assert "get_datadragon_champion" in tool_names


def test_datadragon_champion_tool_matches_chinese_name_without_sqlite_write(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    tools = LolTools(store=store, vector_index=index, settings=Settings(), riot=FakeDataDragonAdapter())

    result = tools.get_datadragon_champion("阿狸")

    assert result["champion"]["id"] == "Ahri"
    assert result["champion"]["name"] == "阿狸"
    assert result["matched_by"] == "name"
    assert store.list_entity_aliases() == []


def test_datadragon_champion_tool_matches_title_and_id_fallback(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    tools = LolTools(store=store, vector_index=index, settings=Settings(), riot=FakeDataDragonAdapter())

    by_title = tools.get_datadragon_champion("九尾妖狐")
    by_id = tools.get_datadragon_champion("Ahri")

    assert by_title["champion"]["id"] == "Ahri"
    assert by_title["matched_by"] == "title"
    assert by_id["champion"]["id"] == "Ahri"
    assert by_id["matched_by"] == "id"


def test_datadragon_champion_tool_returns_not_found(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    tools = LolTools(store=store, vector_index=index, settings=Settings(), riot=FakeDataDragonAdapter())

    result = tools.get_datadragon_champion("不存在")

    assert result["error"] == "not_found"
    assert result["kind"] == "datadragon_champion"


class KeywordEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        return [float("ahri" in lower), float("malignance" in lower)]


class FakeDataDragonAdapter:
    def fetch_champions(self, patch: str | None = None, locale: str = "zh_CN") -> list[Champion]:
        assert locale == "zh_CN"
        return [
            Champion(
                id="Ahri",
                key="103",
                name="阿狸",
                title="九尾妖狐",
                tags=["Mage", "Assassin"],
                blurb="阿狸的中文说明。",
                patch=patch or "16.10.1",
            )
        ]
