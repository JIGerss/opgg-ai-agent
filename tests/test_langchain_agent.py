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
from langchain_agent.tools import create_lol_langchain_tools
from langchain_agent.workflow import LangChainLolWorkflow, _clean_final_answer_delta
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


def test_build_langchain_chat_model_explicitly_disables_streaming_requests():
    settings = Settings(
        openai_api_key="chat-key",
        openai_base_url="https://api.openai.com/v1",
        openai_model="local-meta-model",
    )

    model = build_langchain_chat_model(settings)

    assert model.streaming is False
    assert model.model_kwargs["stream"] is False


def test_create_lol_langchain_tools_exposes_agent_tool_contract(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever, rebuild_vector_index=lambda: {"indexed_chunks": 0})

    assert [tool.name for tool in tools] == [
        "get_champion_stats",
        "get_build_recommendation",
        "get_matchup",
        "find_matchups",
        "search_champion_entities",
        "search_lol_knowledge",
        "rebuild_vector_index",
    ]
    stats = tools[0].invoke({"champion": "Ahri", "role": "mid"})
    assert stats["champion"] == "阿狸"
    assert stats["champion_id"] == "Ahri"
    assert stats["role_label"] == "中单"
    assert stats["source"] == "opgg"


def test_langchain_tools_resolve_entity_candidates_by_partial_chinese_alias(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = {tool.name: tool for tool in create_lol_langchain_tools(store=store, retriever=retriever)}

    result = tools["search_champion_entities"].invoke({"query": "皎月"})

    assert result["query"] == "皎月"
    assert any(candidate["champion_id"] == "Diana" for candidate in result["candidates"])


def test_langchain_workflow_uses_model_and_preserves_answer_schema(tmp_path):
    _store, retriever = _store_and_retriever(tmp_path)
    model = FakeChatModel()
    workflow = LangChainLolWorkflow(retriever=retriever, model=model)

    answer = workflow.ask("阿狸中单胜率怎么样")

    assert answer["answer"] == "LangChain generated answer with patch/source/freshness."
    assert answer["patch"] == "14.10"
    assert answer["source"] == "opgg"
    assert answer["freshness"] == "2026-05-12T07:00:00+00:00"
    assert answer["generation"] == {"used": True, "provider": "langchain"}
    assert "Local data JSON" in model.messages[0][1].content
    assert "默认使用中文回答" in model.messages[0][0].content
    assert "emerald_plus 表示翡翠及以上" in model.messages[0][0].content
    assert answer["llm"]["input"]["system_prompt"] == model.messages[0][0].content
    assert answer["llm"]["input"]["question"] == "阿狸中单胜率怎么样"
    assert answer["llm"]["input"]["local_data"]["champion"] == "阿狸"
    assert answer["llm"]["input"]["local_data"]["champion_id"] == "Ahri"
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
                        "name": "search_champion_entities",
                        "args": {"query": "皎月"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="我会结合工具检索到的候选英雄继续分析。"),
        ]
    )

    answer = LangChainLolWorkflow(retriever=retriever, model=model, tools=tools).ask("劫怎么打皎月？")

    assert "search_champion_entities" in model._bound_tool_names
    assert answer["answer"] == "我会结合工具检索到的候选英雄继续分析。"
    assert answer["generation"] == {"used": True, "provider": "langchain-react"}
    assert answer["tools"]["calls"][0]["name"] == "search_champion_entities"
    assert answer["tools"]["calls"][0]["args"] == {"query": "皎月"}
    assert any(candidate["champion_id"] == "Diana" for candidate in answer["tools"]["calls"][0]["output"]["candidates"])
    assert answer["rag"]["mode"].endswith("_react")


def test_langchain_workflow_streams_react_tool_events_and_filters_process_text(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)
    model = ToolCallingChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_champion_entities",
                        "args": {"query": "皎月"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="好的，数据齐全了。结论：需要围绕劫的中单数据来判断。"),
        ]
    )

    events = list(LangChainLolWorkflow(retriever=retriever, model=model, tools=tools).stream("劫怎么打皎月？"))

    assert events[0]["type"] == "prefetch"
    assert {"type": "tool_call", "round": 1, "id": "call_1", "name": "search_champion_entities", "args": {"query": "皎月"}} in events
    tool_result = next(event for event in events if event["type"] == "tool_result")
    assert tool_result["output"]["candidates"][0]["champion_id"] == "Diana"
    answer_text = "".join(event.get("content", "") for event in events if event["type"] == "answer_delta")
    assert "好的，数据齐全了" not in answer_text
    assert "结论：需要围绕劫的中单数据来判断。" in answer_text


def test_streaming_answer_delta_preserves_markdown_whitespace_chunks():
    chunks = ["##", " ", "盖伦", "\n\n", "-", " **", "核心", "**", "\n"]

    cleaned = "".join(_clean_final_answer_delta(chunk) for chunk in chunks)

    assert cleaned == "## 盖伦\n\n- **核心**\n"


def test_react_system_prompt_tells_model_to_omit_process_chatter(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)
    model = ToolCallingChatModel([AIMessage(content="结论：直接回答。")])

    LangChainLolWorkflow(retriever=retriever, model=model, tools=tools).ask("劫怎么打皎月？")

    prompt = model._messages[0][0].content
    assert "最终答案" in prompt
    assert "不要输出工具调用过程说明" in prompt
    assert "不要说“好的，数据齐全了”" in prompt


def test_react_system_prompt_guides_model_to_retry_matchup_with_reversed_arguments(tmp_path):
    store, retriever = _store_and_retriever(tmp_path)
    tools = create_lol_langchain_tools(store=store, retriever=retriever)
    model = ToolCallingChatModel([AIMessage(content="结论：直接回答。")])

    LangChainLolWorkflow(retriever=retriever, model=model, tools=tools).ask("锐雯打盖伦怎么样？")

    prompt = model._messages[0][0].content
    assert "get_matchup" in prompt
    assert "反向参数" in prompt
    assert "1 - win_rate" in prompt


def test_langchain_workflow_falls_back_without_model(tmp_path):
    _store, retriever = _store_and_retriever(tmp_path)
    workflow = LangChainLolWorkflow(retriever=retriever, model=None)

    answer = workflow.ask("阿狸中单胜率怎么样")

    assert "51.8%" in answer["answer"]
    assert "胜率" in answer["answer"]
    assert "版本 14.10" in answer["answer"]
    assert answer["generation"] == {"used": False, "provider": "langchain"}
    assert answer["rag"]["mode"] == "structured"
    assert answer["rag"]["context"]["champion"] == "阿狸"
    assert answer["rag"]["context"]["champion_id"] == "Ahri"
    assert answer["llm"]["input"] is None
    assert answer["llm"]["output"]["answer"] == answer["answer"]


def test_langgraph_workflow_skips_hybrid_search_when_structured_data_matches():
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

    assert retriever.search_calls == 0
    assert answer["patch"] == "14.10"


def test_langgraph_workflow_enriches_structured_matchup_questions_with_hybrid_search():
    class MatchupRetriever:
        def __init__(self) -> None:
            self.search_calls = 0

        def answer_structured(self, question):
            return {
                "type": "matchup_analysis",
                "champion": "辛德拉",
                "champion_id": "Syndra",
                "opponent": "安妮",
                "opponent_id": "Annie",
                "role": "mid",
                "role_label": "中单",
                "patch": "16.10",
                "region": "global",
                "tier": "emerald_plus",
                "source": "opgg",
                "freshness": "2026-05-14T07:00:00+00:00",
                "matchups": [{"matchup": {"win_rate": 0.487, "games": 2400}}],
                "champion_snapshot": {"champion": "辛德拉", "builds": [{"items": ["卢登的伙伴"]}]},
                "opponent_snapshot": {"champion": "安妮", "stats": {"win_rate": 0.506}},
            }

        def search(self, question):
            self.search_calls += 1
            return [
                {
                    "id": "16.10:Syndra:mid:matchup:Annie",
                    "text": "辛德拉 中单 对线 安妮：胜率 48.7%，样本 2400 场。",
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
    answer = LangChainLolWorkflow(retriever=retriever, model=None).ask("辛德拉怎么打安妮？")

    assert retriever.search_calls == 1
    assert answer["rag"]["mode"] == "structured_hybrid"
    assert answer["data"]["structured"]["champion"] == "辛德拉"
    assert answer["data"]["chunks"][0]["id"] == "16.10:Syndra:mid:matchup:Annie"
    assert "对线建议" in answer["answer"]


def test_langchain_workflow_routes_chinese_build_question_to_structured_snapshot(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_snapshot(
        ChampionSnapshot(
            patch="16.10",
            region="global",
            tier="emerald_plus",
            champion="Garen",
            role="top",
            fetched_at=datetime(2026, 5, 14, 7, 0, tzinfo=UTC),
            stats=ChampionStats(win_rate=0.521, pick_rate=0.072, ban_rate=0.032, games=99881),
            builds=[Build(items=["Stridebreaker", "Phantom Dancer"], win_rate=0.548, pick_rate=0.311)],
        )
    )
    workflow = LangChainLolWorkflow(retriever=HybridRetriever(store, index), model=None)

    answer = workflow.ask("上单盖伦出什么？")

    assert answer["rag"]["mode"] == "structured"
    assert answer["data"]["champion"] == "盖伦"
    assert answer["data"]["champion_id"] == "Garen"
    assert answer["data"]["role"] == "top"
    assert answer["data"]["role_label"] == "上单"
    assert answer["data"]["builds"][0]["items"] == ["Stridebreaker", "Phantom Dancer"]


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
                    "text": "Ahri mid 推荐出装 #1：Malignance。",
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
    assert "推荐出装" in answer["answer"]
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
