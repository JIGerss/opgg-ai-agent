from __future__ import annotations

import asyncio
import io
import threading

import pytest

from ui.tui import (
    LolMetaTuiApp,
    ParsedInput,
    build_result_view,
    build_stream_detail,
    handle_line,
    parse_line,
)


async def _wait_for_answer(app: LolMetaTuiApp, expected_answer: str, timeout: float = 5.0) -> None:
    async def wait_loop() -> None:
        while app.last_answer_markdown != expected_answer:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_loop(), timeout=timeout)


async def _wait_for_any_answer(app: LolMetaTuiApp, timeout: float = 5.0) -> None:
    async def wait_loop() -> None:
        while app.last_answer_markdown is None:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_loop(), timeout=timeout)


async def _wait_for_detail_title(app: LolMetaTuiApp, title: str, timeout: float = 5.0) -> None:
    async def wait_loop() -> None:
        while title not in [detail.title for detail in app.process_details]:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_loop(), timeout=timeout)


class FakeTools:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {
            "answer": "Ahri mid has a 51.8% win rate.",
            "patch": "14.10",
            "source": "opgg",
            "freshness": "2026-05-12T07:00:00+00:00",
            "generation": {"used": True, "provider": "langchain"},
            "data": {"champion": "Ahri", "role": "mid"},
            "rag": {"mode": "structured", "context": {"champion": "Ahri", "role": "mid"}},
            "llm": {
                "input": {
                    "system_prompt": "Use local data.",
                    "question": question,
                    "local_data": {"champion": "Ahri", "role": "mid"},
                    "fallback_answer": "Ahri mid has a 51.8% win rate.",
                },
                "output": {
                    "used": True,
                    "provider": "langchain",
                    "answer": "Ahri mid has a 51.8% win rate.",
                },
            },
        }

    def refresh_data(self, source: str = "all", mode: str | None = None, limit: int | None = None) -> dict:
        kwargs = {"source": source}
        if mode is not None:
            kwargs["mode"] = mode
        if limit is not None:
            kwargs["limit"] = limit
        self.calls.append(("refresh_data", (), kwargs))
        return {"source": source, "riot_champions": 2, "opgg_snapshots": 1, "errors": []}

    def refresh_status(self) -> dict:
        self.calls.append(("refresh_status", (), {}))
        return {"summary": {"success": 1, "failed": 0}, "attempts": []}

    def rebuild_vector_index(self) -> dict:
        self.calls.append(("rebuild_vector_index", (), {}))
        return {"indexed_chunks": 5, "collection": "lol_meta_chunks", "embedding_model": "bge-m3"}

    def get_champion_stats(self, champion: str, role: str | None = None, patch: str | None = None) -> dict:
        self.calls.append(("get_champion_stats", (champion,), {"role": role, "patch": patch}))
        return {"champion": champion, "role": role, "patch": patch or "14.10", "source": "opgg", "freshness": "fresh", "stats": {}}

    def get_build_recommendation(self, champion: str, role: str, patch: str | None = None) -> dict:
        self.calls.append(("get_build_recommendation", (champion, role), {"patch": patch}))
        return {"champion": champion, "role": role, "patch": patch or "14.10", "source": "opgg", "freshness": "fresh", "builds": []}

    def get_matchup(self, champion: str, opponent: str, role: str, patch: str | None = None) -> dict:
        self.calls.append(("get_matchup", (champion, opponent, role), {"patch": patch}))
        return {"champion": champion, "opponent": opponent, "role": role, "patch": patch or "14.10", "source": "opgg", "freshness": "fresh"}

    def search_lol_knowledge(self, query: str, filters: dict[str, str] | None = None) -> dict:
        self.calls.append(("search_lol_knowledge", (query,), {"filters": filters}))
        return {
            "query": query,
            "chunks": [
                {
                    "id": "14.10:Ahri:mid:build:0",
                    "text": "Ahri mid recommended build #1: Malignance.",
                    "metadata": {"retrieval": "bm25", "score": 0.75},
                }
            ],
        }


class MarkdownAnswerTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {
            "answer": "**盖伦 上单**\n\n- **推荐出装**：挺进破坏者\n- 胜率 **52.1%**",
            "patch": "16.10",
            "source": "opgg-mcp",
            "freshness": "2026-05-14T13:34:37+00:00",
            "generation": {"used": True, "provider": "langchain"},
            "data": {
                "champion": "盖伦",
                "champion_id": "Garen",
                "role": "top",
                "role_label": "上单",
                "stats": {"win_rate": 0.521},
                "builds": [{"items": ["挺进破坏者"], "win_rate": 0.548, "pick_rate": 0.311}],
            },
            "rag": {"mode": "structured", "context": {}},
            "llm": {"input": None, "output": {"answer": "unused"}},
        }


class StructuredHybridTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {
            "answer": "对线建议：辛德拉中单打安妮需要围绕本地数据谨慎处理。",
            "patch": "16.10",
            "source": "opgg",
            "freshness": "2026-05-14T07:00:00+00:00",
            "generation": {"used": False, "provider": "langchain"},
            "data": {
                "structured": {
                    "type": "matchup_analysis",
                    "champion": "辛德拉",
                    "champion_id": "Syndra",
                    "opponent": "安妮",
                    "opponent_id": "Annie",
                    "role": "mid",
                    "role_label": "中单",
                    "matchups": [{"matchup": {"win_rate": 0.487, "games": 2400}}],
                    "champion_snapshot": {"builds": [{"items": ["卢登的伙伴"], "win_rate": 0.536}]},
                    "opponent_snapshot": {"stats": {"win_rate": 0.506}},
                },
                "chunks": [
                    {
                        "id": "16.10:Syndra:mid:matchup:Annie",
                        "text": "辛德拉 中单 对线 安妮：胜率 48.7%，样本 2400 场。",
                        "metadata": {"retrieval": "bm25", "score": 1.0, "section": "matchup"},
                    }
                ],
            },
            "rag": {"mode": "structured_hybrid", "context": {}},
            "tools": {
                "calls": [
                    {
                        "name": "search_champion_entities",
                        "args": {"query": "皎月"},
                        "output": {"candidates": [{"champion_id": "Diana", "display_name": "黛安娜"}]},
                    }
                ]
            },
            "llm": {"input": None, "output": {"answer": "unused"}},
        }


class StreamingTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "prefetch", "mode": "structured_hybrid", "summary": "命中本地结构化和 RAG 预检索。"}
        yield {"type": "tool_call", "round": 1, "name": "search_champion_entities", "args": {"query": "皎月"}}
        yield {
            "type": "tool_result",
            "round": 1,
            "name": "search_champion_entities",
            "output": {"candidates": [{"champion_id": "Diana", "display_name": "黛安娜"}]},
        }
        yield {"type": "message", "round": 2, "content": "好的，数据齐全了。"}
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "结论："}
        yield {"type": "answer_delta", "content": "劫打皎月需要谨慎处理。"}
        yield {"type": "answer_end"}


class StreamingToolAfterOpenLineTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "prefetch", "mode": "hybrid", "summary": "已完成预检索。"}
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "结论："}
        yield {"type": "tool_call", "round": 1, "name": "search_champion_entities", "args": {"query": "皎月"}}
        yield {
            "type": "tool_result",
            "round": 1,
            "name": "search_champion_entities",
            "output": {"candidates": [{"champion_id": "Diana", "display_name": "黛安娜"}]},
        }
        yield {"type": "answer_delta", "content": "劫打皎月要注意换血节奏。"}
        yield {"type": "answer_end"}


class StreamingMarkdownTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "# Summary\n\n- **Stridebreaker**\n\n"}
        yield {"type": "answer_delta", "content": "| Item | Win Rate |\n| --- | ---: |\n"}
        yield {"type": "answer_delta", "content": "| Sterak's Gage | 52.1% |\n"}
        yield {"type": "answer_end"}


class BlockingStreamingTools(FakeTools):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        self.release.wait(timeout=5)
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "##完成\n\n"}
        yield {"type": "answer_end"}


class BadHeadingMarkdownTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "##标题\n\n###小标题\n\n正文"}
        yield {"type": "answer_end"}


class WhitespaceStreamingTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "第一行\n  缩进保留\n\n"}
        yield {"type": "answer_delta", "content": "尾部两个空格  "}
        yield {"type": "answer_end"}


class EmptyToolEventTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "tool_call", "round": 1, "name": "", "args": {}}
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "答案"}
        yield {"type": "answer_end"}


class ResultArgsToolTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "tool_call", "round": 1, "id": "call_1", "name": "get_matchup", "args": {}}
        yield {
            "type": "tool_result",
            "round": 1,
            "id": "call_1",
            "name": "get_matchup",
            "args": {"champion": "Zed", "opponent": "Diana", "role": "mid"},
            "output": {"champion": "Zed", "opponent": "Diana", "role": "mid", "matchup": {"win_rate": 0.48}},
        }
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "答案"}
        yield {"type": "answer_end"}


class QueryArgsToolTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "tool_call", "round": 1, "id": "call_1", "name": "get_champion_stats", "query": {"champion": "亚索"}}
        yield {
            "type": "tool_result",
            "round": 1,
            "id": "call_1",
            "name": "get_champion_stats",
            "output": {"champion": "亚索", "champion_id": "Yasuo", "stats": {"win_rate": 0.5}},
        }
        yield {"type": "answer_start"}
        yield {"type": "answer_delta", "content": "答案"}
        yield {"type": "answer_end"}


class LongStreamingMarkdownTools(FakeTools):
    def stream_lol_meta(self, question: str):
        self.calls.append(("stream_lol_meta", (question,), {}))
        yield {"type": "answer_start"}
        for index in range(80):
            yield {"type": "answer_delta", "content": f"第 {index} 行\n\n"}
        yield {"type": "answer_end"}


class NonStreamingMarkdownTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "# Summary\n\n- **Stridebreaker**\n\n| Item | Win Rate |\n| --- | ---: |\n| Sterak's Gage | 52.1% |"}


class NonStreamingWhitespaceTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "第一行\n  缩进保留\n\n尾部两个空格  "}


class NonStreamingBadHeadingTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "##标题\n\n###小标题\n\n正文"}


class NonStreamingMalformedBoldTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "当前数据：登场率* 20.0%**，胜率中等。"}


class NonStreamingLongAnswerTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "".join(f"第 {index} 行\n\n" for index in range(80))}


class BlockingAskTools(FakeTools):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        self.release.wait(timeout=5)
        return {"answer": "##完成\n\n"}


class NonStreamingFinalOnlyTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "第一行\n第二"}


class RecordingUpdateApp(LolMetaTuiApp):
    def __init__(self, tools: FakeTools) -> None:
        super().__init__(tools=tools)
        self.answer_updates: list[str] = []

    async def _update_answer_widget(self, widget, markdown: str) -> None:
        self.answer_updates.append(markdown)
        await super()._update_answer_widget(widget, markdown)


def test_parse_line_recognizes_chat_and_commands():
    assert parse_line("Ahri mid 胜率怎么样") == ParsedInput("chat", ["Ahri mid 胜率怎么样"])
    assert parse_line("/stats Ahri mid") == ParsedInput("stats", ["Ahri", "mid"])
    assert parse_line('/build "Miss Fortune" bot 14.10') == ParsedInput("build", ["Miss Fortune", "bot", "14.10"])
    assert parse_line("/matchup Aatrox Fiora top") == ParsedInput("matchup", ["Aatrox", "Fiora", "top"])
    assert parse_line("/refresh opgg") == ParsedInput("refresh", ["opgg"])
    assert parse_line("/refresh-status") == ParsedInput("refresh-status", [])
    assert parse_line("/rebuild-index") == ParsedInput("rebuild-index", [])
    assert parse_line("/exit") == ParsedInput("exit", [])


def test_result_view_separates_answer_markdown_from_details():
    result = StructuredHybridTools().ask_lol_meta("Syndra into Annie?")

    view = build_result_view(result)

    assert view.answer_markdown == result["answer"]
    assert [detail.kind for detail in view.details] == [
        "structured",
        "retrieval",
        "tool_calls",
        "metadata",
    ]
    structured = view.details[0]
    assert structured.title == "Structured Data"
    assert "structured_hybrid" in structured.summary
    assert structured.payload["structured"]["champion_id"] == "Syndra"
    retrieval = view.details[1]
    assert retrieval.title == "Retrieval Evidence"
    assert "chunks=1" in retrieval.summary
    assert retrieval.payload["chunks"][0]["metadata"]["section"] == "matchup"
    tool_calls = view.details[2]
    assert tool_calls.title == "Tool Calls"
    assert "search_champion_entities" in tool_calls.summary
    assert tool_calls.payload["calls"][0]["args"] == {"query": "皎月"}


def test_stream_detail_models_keep_answer_delta_out_of_details():
    prefetch = build_stream_detail(
        {
            "type": "prefetch",
            "mode": "structured_hybrid",
            "summary": "命中本地结构化和 RAG 预检索。",
            "context": {"champion": "Zed"},
            "chunks": [{"id": "chunk-1", "metadata": {"score": 0.8}}],
        }
    )
    tool_call = build_stream_detail(
        {"type": "tool_call", "round": 1, "name": "search_champion_entities", "args": {"query": "皎月"}}
    )
    tool_result = build_stream_detail(
        {
            "type": "tool_result",
            "round": 1,
            "name": "search_champion_entities",
            "output": {"candidates": [{"champion_id": "Diana", "display_name": "黛安娜"}]},
        }
    )

    assert prefetch is not None
    assert prefetch.kind == "prefetch"
    assert "structured_hybrid" in prefetch.summary
    assert prefetch.payload["context"] == {"champion": "Zed"}
    assert tool_call is not None
    assert tool_call.summary == "tool=search_champion_entities, query=皎月"
    assert tool_call.payload == {"query": "皎月"}
    assert tool_result is not None
    assert tool_result.summary == "黛安娜(Diana)"
    assert tool_result.payload["candidates"][0]["champion_id"] == "Diana"
    assert build_stream_detail({"type": "answer_delta", "content": "**final**"}) is None


def test_stream_detail_parses_json_string_tool_args():
    detail = build_stream_detail(
        {
            "type": "tool_call",
            "round": 2,
            "name": "get_matchup",
            "args": '{"champion":"Zed","opponent":"Diana","role":"mid"}',
        }
    )

    assert detail is not None
    assert detail.payload == {"champion": "Zed", "opponent": "Diana", "role": "mid"}
    assert "champion=Zed" in detail.summary
    assert "opponent=Diana" in detail.summary
    assert "round=" not in detail.summary


@pytest.mark.asyncio
async def test_textual_app_starts_with_clean_shell_and_welcome_message():
    app = LolMetaTuiApp(tools=FakeTools())

    async with app.run_test() as pilot:
        await pilot.pause()

        feed = app.query_one("#feed")
        messages = [str(widget.content) for widget in feed.query(".message")]
        assert messages == ["Welcome to OPGG AI Agent.\nAsk a League meta question or type /help for commands."]
        assert list(app.query("Footer")) == []
        assert list(app.query("#status")) == []
        assert app.ENABLE_COMMAND_PALETTE is False


@pytest.mark.asyncio
async def test_textual_app_chat_uses_ask_even_when_stream_available_and_renders_markdown_answer():
    tools = NonStreamingMarkdownTools()
    app = LolMetaTuiApp(tools=tools)

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "盖伦上单出什么？"
        await pilot.press("enter")
        await _wait_for_any_answer(app)

        assert tools.calls == [("ask_lol_meta", ("盖伦上单出什么？",), {})]
        assert app.last_answer_markdown is not None
        assert "# Summary" in app.last_answer_markdown
        assert "Sterak's Gage" in app.last_answer_markdown


@pytest.mark.asyncio
async def test_textual_app_mounts_expandable_process_details():
    tools = StructuredHybridTools()
    app = LolMetaTuiApp(tools=tools)

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "劫怎么打皎月？"
        await pilot.press("enter")
        await _wait_for_any_answer(app)

        titles = [detail.title for detail in app.process_details]
        assert titles == ["Structured Data", "Retrieval Evidence", "Tool Calls", "Metadata"]
        assert app.process_details[2].payload["calls"][0]["args"] == {"query": "皎月"}
        assert app.process_details[2].payload["calls"][0]["output"]["candidates"][0]["champion_id"] == "Diana"


@pytest.mark.asyncio
async def test_textual_non_streaming_input_returns_while_answer_is_running_in_worker():
    tools = BlockingAskTools()
    app = LolMetaTuiApp(tools=tools)

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "慢问题"
        await asyncio.wait_for(pilot.press("enter"), timeout=0.5)

        assert tools.calls == [("ask_lol_meta", ("慢问题",), {})]
        tools.release.set()
        await _wait_for_any_answer(app)

        assert "完成" in app.last_answer_markdown


@pytest.mark.asyncio
async def test_textual_app_shows_non_streaming_tool_call_details():
    tools = StructuredHybridTools()
    app = LolMetaTuiApp(tools=tools)

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "劫怎么打皎月？"
        await pilot.press("enter")
        await pilot.pause()

        titles = [detail.title for detail in app.process_details]
        assert "Tool Calls" in titles
        tool_detail = next(detail for detail in app.process_details if detail.title == "Tool Calls")
        assert tool_detail.payload["calls"][0]["args"] == {"query": "皎月"}
        assert tool_detail.payload["calls"][0]["output"]["candidates"][0]["champion_id"] == "Diana"


@pytest.mark.asyncio
async def test_textual_app_does_not_consume_stream_tool_events():
    app = LolMetaTuiApp(tools=EmptyToolEventTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "空工具事件"
        await pilot.press("enter")
        await pilot.pause()

        assert app.process_details
        titles = [child.title for child in app.query_one("#feed").children if type(child).__name__ == "Collapsible"]
        assert not any(title.startswith("Tool:") for title in titles)


@pytest.mark.asyncio
async def test_textual_chat_does_not_use_result_event_stream_args():
    app = LolMetaTuiApp(tools=ResultArgsToolTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "参数在结果事件"
        await pilot.press("enter")
        await pilot.pause()

        assert app.last_answer_markdown == "Ahri mid has a 51.8% win rate."
        assert all(not detail.title.startswith("Tool:") for detail in app.process_details)


@pytest.mark.asyncio
async def test_textual_chat_does_not_use_query_field_stream_args():
    app = LolMetaTuiApp(tools=QueryArgsToolTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "亚索胜率"
        await pilot.press("enter")
        await pilot.pause()

        assert app.last_answer_markdown == "Ahri mid has a 51.8% win rate."
        titles = [child.title for child in app.query_one("#feed").children if type(child).__name__ == "Collapsible"]
        assert all(not title.startswith("Tool:") for title in titles)
        assert not any("tool=" in title or "output=" in title for title in titles)


@pytest.mark.asyncio
async def test_textual_non_streaming_preserves_answer_whitespace():
    app = LolMetaTuiApp(tools=NonStreamingWhitespaceTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "空白保留"
        await pilot.press("enter")
        await pilot.pause()

        assert app.last_answer_markdown == "第一行\n  缩进保留\n\n尾部两个空格  "


@pytest.mark.asyncio
async def test_textual_non_streaming_renders_long_answer():
    app = LolMetaTuiApp(tools=NonStreamingLongAnswerTools())

    async with app.run_test(size=(80, 12)) as pilot:
        command = app.query_one("#command-input")
        command.value = "长输出"
        await pilot.press("enter")
        expected_answer = "".join(f"第 {index} 行\n\n" for index in range(80))
        await _wait_for_answer(app, expected_answer)

        assert app.last_answer_markdown == expected_answer
        assert app.query_one("Markdown") is not None


@pytest.mark.asyncio
async def test_textual_chat_renders_markdown_once_after_non_streaming_answer_returns():
    app = RecordingUpdateApp(tools=NonStreamingFinalOnlyTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "非流式刷新"
        await pilot.press("enter")
        await _wait_for_answer(app, "第一行\n第二")

        assert app.answer_updates == ["第一行\n第二"]


@pytest.mark.asyncio
async def test_textual_app_does_not_rewrite_malformed_bold_text_into_list_item():
    app = RecordingUpdateApp(tools=NonStreamingMalformedBoldTools())
    raw_answer = "当前数据：登场率* 20.0%**，胜率中等。"

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "伊泽瑞尔登场率"
        await pilot.press("enter")
        await _wait_for_answer(app, raw_answer)

        assert app.answer_updates == [raw_answer]


@pytest.mark.asyncio
async def test_textual_app_preserves_heading_markdown_without_custom_normalization():
    app = LolMetaTuiApp(tools=NonStreamingBadHeadingTools())
    raw_answer = "##标题\n\n###小标题\n\n正文"

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "标题测试"
        await pilot.press("enter")
        await _wait_for_answer(app, raw_answer)

        assert app.last_answer_markdown == raw_answer


@pytest.mark.asyncio
async def test_textual_app_keeps_late_tool_details_above_answer():
    app = LolMetaTuiApp(tools=StructuredHybridTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "劫怎么打皎月？"
        await pilot.press("enter")
        await pilot.pause()

        ordered_types = [type(child).__name__ for child in app.query_one("#feed").children]
        assert ordered_types == [
            "Static",
            "Static",
            "Collapsible",
            "Collapsible",
            "Collapsible",
            "Collapsible",
            "Markdown",
        ]


@pytest.mark.asyncio
async def test_textual_tool_call_collapsed_title_shows_key_args():
    app = LolMetaTuiApp(tools=StructuredHybridTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "劫怎么打皎月？"
        await pilot.press("enter")
        await pilot.pause()

        titles = [child.title for child in app.query_one("#feed").children if type(child).__name__ == "Collapsible"]
        assert any(title.startswith("Tool Calls:") for title in titles)
        assert not any(title.startswith("Tool:") for title in titles)
        assert all("round=" not in title for title in titles)
        assert all("tool=" not in title and "output=" not in title for title in titles)


@pytest.mark.asyncio
async def test_textual_app_preserves_help_unknown_and_missing_arg_messages():
    app = LolMetaTuiApp(tools=FakeTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "/help"
        await pilot.press("enter")
        command.value = "/build Ahri"
        await pilot.press("enter")
        command.value = "/unknown"
        await pilot.press("enter")
        await pilot.pause()

        rendered = "\n".join(str(widget.content) for widget in app.query(".message"))
        assert "Commands:" in rendered
        assert "Usage: /build <champion> <role> [patch]" in rendered
        assert "Unknown command: /unknown" in rendered


def test_handle_chat_input_calls_ask_and_prints_metadata():
    tools = FakeTools()
    output = io.StringIO()

    keep_running = handle_line("Ahri mid 胜率怎么样", tools, output)

    assert keep_running is True
    assert tools.calls == [("ask_lol_meta", ("Ahri mid 胜率怎么样",), {})]
    rendered = output.getvalue()
    assert "ANSWER" in rendered
    assert "=== ANSWER ===" not in rendered
    assert "Ahri mid has a 51.8% win rate." in rendered
    assert rendered.count("Ahri mid has a 51.8% win rate.") == 1
    assert "METADATA" in rendered
    assert "=== METADATA ===" not in rendered
    assert "patch: 14.10" in rendered
    assert "source: opgg" in rendered
    assert "freshness: 2026-05-12T07:00:00+00:00" in rendered
    assert 'generation: {"provider": "langchain", "used": true}' in rendered
    assert "STRUCTURED DATA" in rendered
    assert "=== STRUCTURED DATA ===" not in rendered
    assert "mode: structured" in rendered
    assert "champion: Ahri" in rendered
    assert rendered.index("STRUCTURED DATA") < rendered.index("METADATA")
    assert rendered.index("METADATA") < rendered.index("ANSWER")
    assert "=== RAG CONTEXT ===" not in rendered
    assert "=== LLM OUTPUT ===" not in rendered
    assert "=== LLM INPUT ===" not in rendered
    assert "=== RAW JSON ===" not in rendered
    assert '"system_prompt": "Use local data."' not in rendered


def test_chat_output_cleans_markdown_and_summarizes_structured_data():
    output = io.StringIO()

    handle_line("盖伦上单出什么", MarkdownAnswerTools(), output)

    rendered = output.getvalue()
    assert "STRUCTURED DATA" in rendered
    assert "champion: 盖伦" in rendered
    assert "role: 上单 (top)" in rendered
    assert "win_rate: 52.1%" in rendered
    assert "build #1: 挺进破坏者" in rendered
    assert "ANSWER" in rendered
    assert "=== ANSWER ===" not in rendered
    assert "**" in rendered
    assert "盖伦 上单" in rendered
    assert "- **推荐出装**：挺进破坏者" in rendered


def test_chat_output_shows_structured_and_retrieval_sections_for_structured_hybrid():
    output = io.StringIO()

    handle_line("辛德拉怎么打安妮？", StructuredHybridTools(), output)

    rendered = output.getvalue()
    assert "STRUCTURED DATA" in rendered
    assert "=== STRUCTURED DATA ===" not in rendered
    assert "mode: structured_hybrid" in rendered
    assert "champion: 辛德拉" in rendered
    assert "opponent: 安妮 (Annie)" in rendered
    assert "matchup #1: win_rate=48.7%, games=2400" in rendered
    assert "RETRIEVAL EVIDENCE" in rendered
    assert "TOOL CALLS" in rendered
    assert "search_champion_entities" in rendered
    assert "query=皎月" in rendered
    assert "16.10:Syndra:mid:matchup:Annie | retrieval=bm25" in rendered
    assert rendered.index("STRUCTURED DATA") < rendered.index("RETRIEVAL EVIDENCE")
    assert rendered.index("RETRIEVAL EVIDENCE") < rendered.index("TOOL CALLS")
    assert rendered.index("TOOL CALLS") < rendered.index("METADATA")


def test_chat_input_uses_non_streaming_ask_even_when_stream_exists():
    tools = StreamingTools()
    output = io.StringIO()

    keep_running = handle_line("劫怎么打皎月？", tools, output)

    assert keep_running is True
    assert tools.calls == [("ask_lol_meta", ("劫怎么打皎月？",), {})]
    rendered = output.getvalue()
    assert "REACT ROUND" not in rendered
    assert "PREFETCH" not in rendered
    assert "ANSWER" in rendered
    assert "Ahri mid has a 51.8% win rate." in rendered


def test_chat_input_does_not_consume_late_stream_tool_events():
    output = io.StringIO()

    handle_line("劫怎么打皎月？", StreamingToolAfterOpenLineTools(), output)

    rendered = output.getvalue()
    assert "REACT ROUND" not in rendered
    assert "TOOL  search_champion_entities" not in rendered
    assert "Ahri mid has a 51.8% win rate." in rendered


def test_chat_input_non_streaming_answer_renders_markdown_when_lines_complete():
    output = io.StringIO()

    handle_line("盖伦上单出什么", NonStreamingMarkdownTools(), output)

    rendered = output.getvalue()
    assert "Summary" in rendered
    assert "# Summary" in rendered
    assert "Stridebreaker" in rendered
    assert "| Item |" in rendered
    assert "| --- | ---: |" in rendered
    assert "StridebreakerItem" not in rendered
    assert "Sterak's Gage" in rendered
    assert "52.1%" in rendered


def test_handle_tool_commands_dispatch_to_lol_tools():
    tools = FakeTools()
    output = io.StringIO()

    assert handle_line("/refresh opgg", tools, output) is True
    assert handle_line("/stats Ahri mid 14.10", tools, output) is True
    assert handle_line('/build "Miss Fortune" bot', tools, output) is True
    assert handle_line("/matchup Aatrox Fiora top", tools, output) is True
    assert handle_line("/search current adc strong", tools, output) is True
    assert handle_line("/rebuild-index", tools, output) is True
    assert handle_line("/refresh-status", tools, output) is True

    assert tools.calls == [
        ("refresh_data", (), {"source": "opgg"}),
        ("get_champion_stats", ("Ahri",), {"role": "mid", "patch": "14.10"}),
        ("get_build_recommendation", ("Miss Fortune", "bot"), {"patch": None}),
        ("get_matchup", ("Aatrox", "Fiora", "top"), {"patch": None}),
        ("search_lol_knowledge", ("current adc strong",), {"filters": None}),
        ("rebuild_vector_index", (), {}),
        ("refresh_status", (), {}),
    ]


def test_tool_commands_parse_role_patch_from_the_right_and_join_champion_tokens():
    tools = FakeTools()
    output = io.StringIO()

    assert handle_line("/stats Miss Fortune bot 16.10", tools, output) is True
    assert handle_line("/build Miss Fortune bot", tools, output) is True
    assert handle_line("/build 厄运小姐 下路", tools, output) is True
    assert handle_line("/matchup Miss Fortune Caitlyn bot 16.10", tools, output) is True
    assert handle_line("/matchup 盖伦 菲奥娜 上单", tools, output) is True

    assert tools.calls == [
        ("get_champion_stats", ("Miss Fortune",), {"role": "bot", "patch": "16.10"}),
        ("get_build_recommendation", ("Miss Fortune", "bot"), {"patch": None}),
        ("get_build_recommendation", ("厄运小姐", "bot"), {"patch": None}),
        ("get_matchup", ("Miss Fortune", "Caitlyn", "bot"), {"patch": "16.10"}),
        ("get_matchup", ("盖伦", "菲奥娜", "top"), {"patch": None}),
    ]


def test_refresh_command_parses_batch_options():
    tools = FakeTools()

    handle_line("/refresh opgg --popular --limit 3", tools, io.StringIO())

    assert tools.calls == [("refresh_data", (), {"source": "opgg", "mode": "popular", "limit": 3})]


def test_search_output_shows_retrieval_source_and_score():
    output = io.StringIO()

    handle_line("/search Ahri build", FakeTools(), output)

    rendered = output.getvalue()
    assert "RETRIEVAL RESULTS" in rendered
    assert "=== RETRIEVAL RESULTS ===" not in rendered
    assert "query: Ahri build" in rendered
    assert "14.10:Ahri:mid:build:0 | retrieval=bm25 | score=0.750" in rendered
    assert "Ahri mid recommended build #1: Malignance." in rendered
    assert "=== RAG CHUNKS JSON ===" not in rendered


def test_handle_line_shows_usage_for_unknown_or_incomplete_commands():
    tools = FakeTools()
    output = io.StringIO()

    assert handle_line("/build Ahri", tools, output) is True
    assert handle_line("/unknown", tools, output) is True

    rendered = output.getvalue()
    assert "Usage: /build <champion> <role> [patch]" in rendered
    assert "Unknown command: /unknown" in rendered


def test_handle_exit_stops_repl():
    assert handle_line("/exit", FakeTools(), io.StringIO()) is False
