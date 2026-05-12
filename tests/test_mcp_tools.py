from datetime import UTC, datetime

from ingestion.models import ChampionSnapshot, ChampionStats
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
    tools = LolTools(store=store, vector_index=index)

    result = tools.get_champion_stats("Ahri", role="mid")

    assert result == {
        "champion": "Ahri",
        "role": "mid",
        "patch": "14.10",
        "region": "global",
        "tier": "emerald_plus",
        "source": "opgg",
        "freshness": "2026-05-12T07:00:00+00:00",
        "stats": {"win_rate": 0.518, "pick_rate": 0.094, "ban_rate": 0.071, "games": 186543},
    }


def test_lol_tools_uses_langchain_workflow_for_meta_questions(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    tools = LolTools(store=store, vector_index=index)

    assert isinstance(tools.answerer, LangChainLolWorkflow)
