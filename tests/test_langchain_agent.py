from __future__ import annotations

from datetime import UTC, datetime

from langchain_core.messages import AIMessage

from config import Settings
from ingestion.models import ChampionSnapshot, ChampionStats
from langchain_agent.mcp import build_local_mcp_server_config
from langchain_agent.models import normalize_openai_base_url
from langchain_agent.tools import create_lol_langchain_tools
from langchain_agent.workflow import LangChainLolWorkflow
from retrieval.hybrid import HybridRetriever
from storage.sqlite_store import SQLiteStore
from storage.vector_index import LocalVectorIndex


class FakeChatModel:
    def __init__(self) -> None:
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        return AIMessage(content="LangChain generated answer with patch/source/freshness.")


def _store_and_retriever(tmp_path):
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
    return store, HybridRetriever(store, index)


def test_normalize_openai_base_url_accepts_base_or_full_chat_endpoint():
    assert normalize_openai_base_url(None) == "https://api.openai.com/v1"
    assert normalize_openai_base_url("https://example.test/v1") == "https://example.test/v1"
    assert normalize_openai_base_url("https://example.test/v1/chat/completions") == "https://example.test/v1"


def test_create_lol_langchain_tools_exposes_agent_tool_contract(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)

    assert [tool.name for tool in tools] == [
        "get_champion_stats",
        "get_build_recommendation",
        "get_matchup",
        "search_lol_knowledge",
    ]
    stats = tools[0].invoke({"champion": "Ahri", "role": "mid"})
    assert stats["champion"] == "Ahri"
    assert stats["source"] == "opgg"


def test_langchain_workflow_uses_model_and_preserves_answer_schema(tmp_path):
    _store, retriever = _store_and_retriever(tmp_path)
    model = FakeChatModel()
    workflow = LangChainLolWorkflow(retriever=retriever, model=model)

    answer = workflow.ask("Ahri mid 胜率怎么样")

    assert answer["answer"] == "LangChain generated answer with patch/source/freshness."
    assert answer["patch"] == "14.10"
    assert answer["source"] == "opgg"
    assert answer["freshness"] == "2026-05-12T07:00:00+00:00"
    assert answer["generation"] == {"used": True, "provider": "langchain"}
    assert "Local data JSON" in model.messages[0][1].content


def test_langchain_workflow_falls_back_without_model(tmp_path):
    _store, retriever = _store_and_retriever(tmp_path)
    workflow = LangChainLolWorkflow(retriever=retriever, model=None)

    answer = workflow.ask("Ahri mid 胜率怎么样")

    assert "51.8%" in answer["answer"]
    assert answer["generation"] == {"used": False, "provider": "langchain"}


def test_build_local_mcp_server_config_uses_stdio_python_module():
    config = build_local_mcp_server_config()

    assert config == {
        "opgg-ai-agent": {
            "transport": "stdio",
            "command": "python",
            "args": ["-m", "mcp_server"],
        }
    }
