from __future__ import annotations

from datetime import UTC, datetime

from langchain_core.messages import AIMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from config import Settings
from ingestion.models import Build, ChampionSnapshot, ChampionStats
from langchain_agent.mcp import build_local_mcp_server_config
from langchain_agent.models import build_langchain_chat_model, build_langchain_embeddings, normalize_openai_base_url
from langchain_agent.tools import create_lol_langchain_tools, tool_call_limit_scope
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


class ToolCallingChatModel(BaseChatModel):
    _responses: list[AIMessage] = PrivateAttr()
    _index: int = PrivateAttr(default=0)
    _messages: list = PrivateAttr(default_factory=list)
    _bound_tool_names: list[str] = PrivateAttr(default_factory=list)

    def __init__(self, responses: list[AIMessage]) -> None:
        super().__init__()
        self._responses = responses

    def bind_tools(self, tools, **kwargs):
        self._bound_tool_names = [tool.name for tool in tools]
        return self

    @property
    def _llm_type(self) -> str:
        return "tool-calling-test"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._messages.append(messages)
        response = self._responses[self._index]
        self._index += 1
        return ChatResult(generations=[ChatGeneration(message=response)])


def _store_and_retriever(tmp_path):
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
    store.upsert_chunks(index.upsert_chunks_from_snapshot(snapshot))
    return store, HybridRetriever(store, index)


def test_normalize_openai_base_url_accepts_base_or_full_chat_endpoint():
    assert normalize_openai_base_url(None) == "https://api.openai.com/v1"
    assert normalize_openai_base_url("https://example.test/v1") == "https://example.test/v1"
    assert normalize_openai_base_url("https://example.test/v1/chat/completions") == "https://example.test/v1"
    assert normalize_openai_base_url("https://example.test/v1/embeddings") == "https://example.test/v1"


def test_build_langchain_embeddings_uses_dedicated_bge_m3_config():
    settings = Settings(
        openai_api_key="chat-key",
        openai_base_url="https://api.deepseek.com/chat/completions",
        openai_embedding_api_key="embedding-key",
        openai_embedding_base_url="http://127.0.0.1:8000/v1/embeddings",
        openai_embedding_model="bge-m3",
    )

    embeddings = build_langchain_embeddings(settings)

    assert embeddings is not None
    assert embeddings.model == "bge-m3"
    assert str(embeddings.client._client.base_url) == "http://127.0.0.1:8000/v1/"


def test_build_langchain_chat_model_disables_deepseek_v4_thinking_for_tool_calls():
    settings = Settings(
        openai_api_key="chat-key",
        openai_base_url="https://api.deepseek.com/chat/completions",
        openai_model="deepseek-v4-flash",
    )

    model = build_langchain_chat_model(settings)

    assert model.extra_body == {"thinking": {"type": "disabled"}}
    assert str(model.client._client.base_url).rstrip("/") == "https://api.deepseek.com"


def test_create_lol_langchain_tools_exposes_only_model_safe_tools(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)

    assert [tool.name for tool in tools] == ["get_champion_stats", "search_lol_knowledge"]
    stats = tools[0].invoke({"champion": "Ahri", "role": "mid"})
    assert stats["champion"] == "阿狸"
    assert stats["champion_id"] == "Ahri"
    assert stats["role_label"] == "中单"
    assert stats["source"] == "opgg"


def test_langchain_tool_call_limit_blocks_repeated_same_tool_calls(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = {tool.name: tool for tool in create_lol_langchain_tools(store=store, retriever=retriever)}

    with tool_call_limit_scope(1):
        first = tools["search_lol_knowledge"].invoke({"query": "Ahri"})
        second = tools["search_lol_knowledge"].invoke({"query": "Ahri build"})

    assert first["query"] == "Ahri"
    assert second == {
        "error": "tool_call_limit_exceeded",
        "tool": "search_lol_knowledge",
        "limit": 1,
        "message": "search_lol_knowledge reached the per-turn tool call limit of 1.",
    }


def test_langchain_tool_call_limit_resets_between_turns(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = {tool.name: tool for tool in create_lol_langchain_tools(store=store, retriever=retriever)}

    with tool_call_limit_scope(1):
        tools["search_lol_knowledge"].invoke({"query": "Ahri"})
        assert tools["search_lol_knowledge"].invoke({"query": "Ahri build"})["error"] == "tool_call_limit_exceeded"
    with tool_call_limit_scope(1):
        result = tools["search_lol_knowledge"].invoke({"query": "Ahri"})

    assert result["query"] == "Ahri"

def test_langchain_workflow_default_path_does_not_parse_or_call_structured(monkeypatch):
    class RagOnlyRetriever:
        def __init__(self) -> None:
            self.search_calls = []

        def answer_structured(self, question):
            raise AssertionError("structured lookup must not run on the default RAG path")

        def search(self, question):
            self.search_calls.append(question)
            return [
                {
                    "id": "chunk-1",
                    "text": "Ahri mid build uses Malignance.",
                    "metadata": {
                        "patch": "16.10",
                        "source": "datadragon",
                        "freshness": "2026-05-19T00:00:00+00:00",
                        "retrieval": "bm25",
                        "score": 1.0,
                    },
                }
            ]

        def latest_metadata(self):
            raise AssertionError("latest metadata must not be used as structured fallback")

    def fail_parse_question(*args, **kwargs):
        raise AssertionError("parse_question must not run on the default RAG path")

    monkeypatch.setattr("langchain_agent.workflow.parse_question", fail_parse_question, raising=False)
    retriever = RagOnlyRetriever()

    answer = LangChainLolWorkflow(retriever=retriever, model=None).ask("Ahri build")

    assert retriever.search_calls == ["Ahri build"]
    assert answer["rag"]["mode"] == "hybrid"
    assert answer["data"]["chunks"][0]["id"] == "chunk-1"
    assert "Ahri mid build uses Malignance." in answer["answer"]


def test_langchain_workflow_uses_model_and_preserves_answer_schema(tmp_path):
    _store, retriever = _store_and_retriever(tmp_path)
    model = FakeChatModel()
    workflow = LangChainLolWorkflow(retriever=retriever, model=model)

    answer = workflow.ask("Ahri mid win rate?")

    assert answer["answer"] == "LangChain generated answer with patch/source/freshness."
    assert answer["patch"] == "14.10"
    assert answer["source"] == "opgg"
    assert answer["freshness"] == "2026-05-12T07:00:00+00:00"
    assert answer["generation"] == {"used": True, "provider": "langchain"}
    assert "本地 RAG 检索上下文 JSON" in model.messages[0][1].content
    assert "默认使用中文回答" in model.messages[0][0].content
    assert "emerald_plus" in model.messages[0][0].content
    assert answer["llm"]["input"]["system_prompt"] == model.messages[0][0].content
    assert answer["llm"]["input"]["question"] == "Ahri mid win rate?"
    assert answer["llm"]["input"]["local_data"]["chunks"][0]["metadata"]["champion_id"] == "Ahri"
    assert "胜率" in answer["llm"]["input"]["fallback_answer"]
    assert answer["llm"]["output"]["answer"] == answer["answer"]


def test_langchain_workflow_uses_react_tools_when_tools_are_available(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)
    model = ToolCallingChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_lol_knowledge",
                        "args": {"query": "鐨庢湀"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="I will answer with tool context."),
        ]
    )

    answer = LangChainLolWorkflow(retriever=retriever, model=model, tools=tools).ask("Zed into Diana?")

    assert "search_champion_entities" not in model._bound_tool_names
    assert "get_matchup" not in model._bound_tool_names
    assert "find_matchups" not in model._bound_tool_names
    assert "get_datadragon_champion" not in model._bound_tool_names
    assert "rebuild_vector_index" not in model._bound_tool_names
    assert "search_lol_knowledge" in model._bound_tool_names
    assert answer["answer"] == "I will answer with tool context."
    assert answer["generation"] == {"used": True, "provider": "langchain-react"}
    assert answer["tools"]["calls"][0]["name"] == "search_lol_knowledge"
    assert answer["tools"]["calls"][0]["args"] == {"query": "鐨庢湀"}
    assert answer["tools"]["calls"][0]["output"]["query"] == "鐨庢湀"
    assert answer["rag"]["mode"].endswith("_react")


def test_langchain_workflow_enforces_per_turn_tool_call_limit(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)
    model = ToolCallingChatModel(
        [
            AIMessage(content="", tool_calls=[{"name": "search_lol_knowledge", "args": {"query": "Ahri"}, "id": "call_1"}]),
            AIMessage(content="", tool_calls=[{"name": "search_lol_knowledge", "args": {"query": "Ahri build"}, "id": "call_2"}]),
            AIMessage(content="Second search was limited."),
        ]
    )

    answer = LangChainLolWorkflow(retriever=retriever, model=model, tools=tools, max_tool_calls_per_tool=1).ask("Ahri build")

    assert answer["tools"]["calls"][0]["output"]["query"] == "Ahri"
    assert answer["tools"]["calls"][1]["output"] == {
        "error": "tool_call_limit_exceeded",
        "tool": "search_lol_knowledge",
        "limit": 1,
        "message": "search_lol_knowledge reached the per-turn tool call limit of 1.",
    }


def test_langchain_workflow_does_not_expose_stream_api(tmp_path):
    _store, retriever = _store_and_retriever(tmp_path)

    workflow = LangChainLolWorkflow(retriever=retriever, model=None)

    assert not hasattr(workflow, "stream")


def test_react_system_prompt_tells_model_to_omit_process_chatter(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)
    model = ToolCallingChatModel([AIMessage(content="Direct answer.")])

    LangChainLolWorkflow(retriever=retriever, model=model, tools=tools).ask("Zed into Diana?")

    prompt = model._messages[0][0].content
    assert "search_lol_knowledge" in prompt
    assert "emerald_plus" in prompt


def test_react_system_prompt_does_not_expose_matchup_or_admin_tools(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)
    model = ToolCallingChatModel([AIMessage(content="Direct answer.")])

    LangChainLolWorkflow(retriever=retriever, model=model, tools=tools).ask("Riven into Garen?")

    prompt = model._messages[0][0].content
    assert "get_matchup" not in prompt
    assert "find_matchups" not in prompt
    assert "get_datadragon_champion" not in prompt
    assert "rebuild_vector_index" not in prompt


def test_react_system_prompt_guides_bounded_search_retries(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)
    model = ToolCallingChatModel([AIMessage(content="Direct answer.")])

    LangChainLolWorkflow(retriever=retriever, model=model, tools=tools).ask("What if there is no data?")

    prompt = model._messages[0][0].content
    assert "search_lol_knowledge" in prompt
    assert "2" in prompt
    assert "query" in prompt


def test_langchain_workflow_falls_back_without_model(tmp_path):
    _store, retriever = _store_and_retriever(tmp_path)
    workflow = LangChainLolWorkflow(retriever=retriever, model=None)

    answer = workflow.ask("Ahri mid win rate?")

    assert "51.8%" in answer["answer"]
    assert "胜率" in answer["answer"]
    assert "版本 14.10" in answer["answer"]
    assert answer["generation"] == {"used": False, "provider": "langchain"}
    assert answer["rag"]["mode"] == "hybrid"
    assert answer["rag"]["context"]["chunks"][0]["metadata"]["champion_id"] == "Ahri"
    assert answer["llm"]["input"] is None
    assert answer["llm"]["output"]["answer"] == answer["answer"]


def test_langgraph_workflow_uses_hybrid_search_even_when_structured_data_exists():
    class StructuredRetriever:
        def __init__(self) -> None:
            self.search_calls = 0

        def answer_structured(self, question):
            return {
                "champion": "Ahri",
                "role": "mid",
                "patch": "14.10",
                "region": "global",
                "tier": "emerald_plus",
                "source": "opgg",
                "freshness": "2026-05-12T07:00:00+00:00",
                "stats": {"win_rate": 0.518},
                "builds": [],
                "runes": [],
                "skills": None,
            }

        def search(self, question):
            self.search_calls += 1
            return []

        def latest_metadata(self):
            return None

    retriever = StructuredRetriever()
    answer = LangChainLolWorkflow(retriever=retriever, model=None).ask("Ahri mid win rate")

    assert retriever.search_calls == 1
    assert answer["patch"] is None
    assert answer["rag"]["mode"] == "hybrid"


def test_langgraph_workflow_enriches_structured_matchup_questions_with_hybrid_search():
    class MatchupRetriever:
        def __init__(self) -> None:
            self.search_calls = 0

        def answer_structured(self, question):
            return {
                "type": "matchup_analysis",
                "champion": "Syndra",
                "champion_id": "Syndra",
                "opponent": "瀹夊Ξ",
                "opponent_id": "Annie",
                "role": "mid",
                "role_label": "mid",
                "patch": "16.10",
                "region": "global",
                "tier": "emerald_plus",
                "source": "opgg",
                "freshness": "2026-05-14T07:00:00+00:00",
                "matchups": [{"matchup": {"win_rate": 0.487, "games": 2400}}],
                "champion_snapshot": {"champion": "Syndra", "builds": [{"items": ["Luden"]}]},
                "opponent_snapshot": {"champion": "瀹夊Ξ", "stats": {"win_rate": 0.506}},
            }

        def search(self, question):
            self.search_calls += 1
            return [
                {
                    "id": "16.10:Syndra:mid:matchup:Annie",
                    "text": "Syndra mid matchup Annie: win rate 48.7%, games 2400.",
                    "metadata": {
                        "patch": "16.10",
                        "source": "opgg",
                        "freshness": "2026-05-14T07:00:00+00:00",
                        "retrieval": "bm25",
                        "score": 1.0,
                    },
                }
            ]

        def latest_metadata(self):
            return None

    retriever = MatchupRetriever()
    answer = LangChainLolWorkflow(retriever=retriever, model=None).ask("Syndra into Annie?")

    assert retriever.search_calls == 1
    assert answer["rag"]["mode"] == "hybrid"
    assert answer["data"]["chunks"][0]["id"] == "16.10:Syndra:mid:matchup:Annie"
    assert "Syndra mid matchup Annie" in answer["answer"]


def test_langchain_workflow_routes_chinese_build_question_to_structured_snapshot(tmp_path):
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
        builds=[Build(items=["Stridebreaker", "Phantom Dancer"], win_rate=0.548, pick_rate=0.311)],
    )
    store.upsert_snapshot(snapshot)
    store.upsert_chunks(index.upsert_chunks_from_snapshot(snapshot, champion_label="鐩栦鸡"))
    workflow = LangChainLolWorkflow(retriever=HybridRetriever(store, index), model=None)

    answer = workflow.ask("涓婂崟鐩栦鸡鍑轰粈涔堬紵")

    assert answer["rag"]["mode"] == "hybrid"
    assert answer["data"]["chunks"][0]["metadata"]["champion"] == "鐩栦鸡"
    assert answer["data"]["chunks"][0]["metadata"]["champion_id"] == "Garen"
    assert answer["data"]["chunks"][0]["metadata"]["role"] == "top"
    assert "Stridebreaker" in answer["answer"]


def test_langgraph_workflow_uses_hybrid_search_for_explanatory_questions():
    class SearchRetriever:
        def __init__(self) -> None:
            self.search_calls = 0

        def answer_structured(self, question):
            return None

        def search(self, question):
            self.search_calls += 1
            return [
                {
                    "id": "14.10:Ahri:mid:build:0",
                    "text": "Ahri mid recommended build #1: Malignance.",
                    "metadata": {
                        "patch": "14.10",
                        "source": "opgg",
                        "freshness": "2026-05-12T07:00:00+00:00",
                        "retrieval": "bm25",
                        "score": 3.2,
                    },
                }
            ]

        def latest_metadata(self):
            return None

    retriever = SearchRetriever()
    answer = LangChainLolWorkflow(retriever=retriever, model=None).ask("Why build Malignance on Ahri?")

    assert retriever.search_calls == 1
    assert answer["data"]["chunks"][0]["metadata"]["retrieval"] == "bm25"
    assert "recommended build" in answer["answer"]
    assert answer["patch"] == "14.10"
    assert answer["rag"]["mode"] == "hybrid"
    assert answer["rag"]["context"]["chunks"][0]["id"] == "14.10:Ahri:mid:build:0"


def test_build_local_mcp_server_config_uses_stdio_python_module():
    config = build_local_mcp_server_config()

    assert config == {
        "opgg-ai-agent": {
            "transport": "stdio",
            "command": "python",
            "args": ["-m", "mcp_server"],
        }
    }

