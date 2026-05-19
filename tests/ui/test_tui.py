from __future__ import annotations

import asyncio
import io
import threading

import pytest

from ui.tui import (
    LolMetaTuiApp,
    ParsedInput,
    build_result_view,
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

    def refresh_data(self, mode: str | None = None, limit: int | None = None) -> dict:
        kwargs = {}
        if mode is not None:
            kwargs["mode"] = mode
        if limit is not None:
            kwargs["limit"] = limit
        self.calls.append(("refresh_data", (), kwargs))
        return {"datadragon_aliases": 2, "opgg_snapshots": 1, "errors": []}

    def refresh_status(self) -> dict:
        self.calls.append(("refresh_status", (), {}))
        return {"summary": {"success": 1, "failed": 0}, "attempts": []}

    def rebuild_vector_index(self) -> dict:
        self.calls.append(("rebuild_vector_index", (), {}))
        return {"indexed_chunks": 5, "collection": "lol_meta_chunks", "embedding_model": "bge-m3"}

    def get_champion_stats(self, champion: str, role: str | None = None, patch: str | None = None) -> dict:
        self.calls.append(("get_champion_stats", (champion,), {"role": role, "patch": patch}))
        return {"champion": champion, "role": role, "patch": patch or "14.10", "source": "opgg", "freshness": "fresh", "stats": {}}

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
            "answer": "**Garen top**\n\n- **Recommended build**: Stridebreaker\n- Win rate **52.1%**",
            "patch": "16.10",
            "source": "opgg-mcp",
            "freshness": "2026-05-14T13:34:37+00:00",
            "generation": {"used": True, "provider": "langchain"},
            "data": {
                "champion": "Garen",
                "champion_id": "Garen",
                "role": "top",
                "role_label": "top",
                "stats": {"win_rate": 0.521},
                "builds": [{"items": ["Stridebreaker"], "win_rate": 0.548, "pick_rate": 0.311}],
            },
            "rag": {"mode": "structured", "context": {}},
            "llm": {"input": None, "output": {"answer": "unused"}},
        }


class StructuredHybridTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {
            "answer": "Matchup advice: Syndra mid into Annie needs careful local evidence.",
            "patch": "16.10",
            "source": "opgg",
            "freshness": "2026-05-14T07:00:00+00:00",
            "generation": {"used": False, "provider": "langchain"},
            "data": {
                "structured": {
                    "type": "matchup_analysis",
                    "champion": "Syndra",
                    "champion_id": "Syndra",
                    "opponent": "Annie",
                    "opponent_id": "Annie",
                    "role": "mid",
                    "role_label": "mid",
                    "matchups": [{"matchup": {"win_rate": 0.487, "games": 2400}}],
                    "champion_snapshot": {"builds": [{"items": ["Luden"], "win_rate": 0.536}]},
                    "opponent_snapshot": {"stats": {"win_rate": 0.506}},
                },
                "chunks": [
                    {
                        "id": "16.10:Syndra:mid:matchup:Annie",
                        "text": "Syndra mid matchup Annie: win rate 48.7%, games 2400.",
                        "metadata": {"retrieval": "bm25", "score": 1.0, "section": "matchup"},
                    }
                ],
            },
            "rag": {"mode": "structured_hybrid", "context": {}},
            "tools": {
                "calls": [
                    {
                        "name": "get_datadragon_champion",
                        "args": {"champion": "Diana"},
                        "output": {"champion": {"id": "Diana", "name": "Diana"}},
                    },
                    {
                        "name": "search_lol_knowledge",
                        "args": {"query": "Syndra Annie matchup"},
                        "output": {"query": "Syndra Annie matchup", "chunks": []},
                    }
                ]
            },
            "llm": {"input": None, "output": {"answer": "unused"}},
        }


class DirectMarkdownTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "# Summary\n\n- **Stridebreaker**\n\n| Item | Win Rate |\n| --- | ---: |\n| Sterak's Gage | 52.1% |"}


class DirectWhitespaceTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "First line\n  keep indent\n\ntrailing spaces  "}


class DirectBadHeadingTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "## Title\n\n### Subtitle\n\nBody"}


class DirectMalformedBoldTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "Current data: pick rate* 20.0%**, win rate medium."}


class DirectLongAnswerTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "".join(f"Line {index}\n\n" for index in range(80))}


class BlockingAskTools(FakeTools):
    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        self.release.wait(timeout=5)
        return {"answer": "## Done\n\n"}


class DirectFinalOnlyTools(FakeTools):
    def ask_lol_meta(self, question: str) -> dict:
        self.calls.append(("ask_lol_meta", (question,), {}))
        return {"answer": "Line one\nLine two"}


class RecordingUpdateApp(LolMetaTuiApp):
    def __init__(self, tools: FakeTools) -> None:
        super().__init__(tools=tools)
        self.answer_updates: list[str] = []

    async def _update_answer_widget(self, widget, markdown: str) -> None:
        self.answer_updates.append(markdown)
        await super()._update_answer_widget(widget, markdown)


def test_parse_line_recognizes_chat_and_commands():
    assert parse_line("Ahri mid win rate?") == ParsedInput("chat", ["Ahri mid win rate?"])
    assert parse_line("/stats Ahri mid") == ParsedInput("stats", ["Ahri", "mid"])
    assert parse_line("/matchup Aatrox Fiora top") == ParsedInput("matchup", ["Aatrox", "Fiora", "top"])
    assert parse_line("/refresh --popular") == ParsedInput("refresh", ["--popular"])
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
        "tool_call",
        "tool_call",
    ]
    structured = view.details[0]
    assert structured.title == "结构化数据"
    assert "structured_hybrid" in structured.summary
    assert structured.payload["structured"]["champion_id"] == "Syndra"
    retrieval = view.details[1]
    assert retrieval.title == "检索证据"
    assert "chunks=1" in retrieval.summary
    assert retrieval.payload["chunks"][0]["metadata"]["section"] == "matchup"
    first_tool = view.details[2]
    assert first_tool.title == "工具调用：get_datadragon_champion"
    assert first_tool.summary == "champion=Diana"
    assert first_tool.payload["args"] == {"champion": "Diana"}
    assert first_tool.payload["output"]["champion"]["id"] == "Diana"
    second_tool = view.details[3]
    assert second_tool.title == "工具调用：search_lol_knowledge"
    assert second_tool.summary == "query=Syndra Annie matchup"
    assert second_tool.payload["output"]["query"] == "Syndra Annie matchup"


@pytest.mark.asyncio
async def test_textual_app_starts_with_clean_shell_and_welcome_message():
    app = LolMetaTuiApp(tools=FakeTools())

    async with app.run_test() as pilot:
        await pilot.pause()

        feed = app.query_one("#feed")
        messages = [str(widget.content) for widget in feed.query(".message")]
        assert messages == [
            "命令：\n"
            "  <问题>                                直接提问英雄联盟版本、英雄、出装或对线问题\n"
            "  /refresh [--popular|--all] [--limit N]  刷新 Data Dragon 与 OP.GG 本地数据\n"
            "  /refresh-status                         查看最近刷新状态\n"
            "  /rebuild-index                          重建本地向量索引\n"
            "  /stats <英雄> [位置] [版本]              查看英雄统计\n"
            "  /matchup <英雄> <对手> <位置> [版本]     查看对线数据\n"
            "  /search <查询>                           检索本地知识库\n"
            "  /help                                    显示帮助\n"
            "  /exit                                    退出"
        ]
        assert list(app.query("Footer")) == []
        assert list(app.query("#status")) == []
        assert app.ENABLE_COMMAND_PALETTE is False


@pytest.mark.asyncio
async def test_textual_app_chat_uses_ask_and_renders_markdown_answer():
    tools = DirectMarkdownTools()
    app = LolMetaTuiApp(tools=tools)

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "闁烩晜鐗旀ウ鈩冪▔婵犲倸绀嬮柛鎴ｆ〃缁牊绋婇崼顒傚惞"
        await pilot.press("enter")
        await _wait_for_any_answer(app)

        assert tools.calls == [("ask_lol_meta", ("闁烩晜鐗旀ウ鈩冪▔婵犲倸绀嬮柛鎴ｆ〃缁牊绋婇崼顒傚惞",), {})]
        assert app.last_answer_markdown is not None
        assert "# Summary" in app.last_answer_markdown
        assert "Sterak's Gage" in app.last_answer_markdown


@pytest.mark.asyncio
async def test_textual_app_mounts_expandable_process_details():
    tools = StructuredHybridTools()
    app = LolMetaTuiApp(tools=tools)

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "Zed into Diana?"
        await pilot.press("enter")
        await _wait_for_any_answer(app)

        titles = [detail.title for detail in app.process_details]
        assert titles == [
            "结构化数据",
            "检索证据",
            "工具调用：get_datadragon_champion",
            "工具调用：search_lol_knowledge",
        ]
        assert app.process_details[2].payload["args"] == {"champion": "Diana"}
        assert app.process_details[2].payload["output"]["champion"]["id"] == "Diana"


@pytest.mark.asyncio
async def test_textual_input_returns_while_answer_is_running_in_worker():
    tools = BlockingAskTools()
    app = LolMetaTuiApp(tools=tools)

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "slow question"
        await asyncio.wait_for(pilot.press("enter"), timeout=0.5)

        assert tools.calls == [("ask_lol_meta", ("slow question",), {})]
        tools.release.set()
        await _wait_for_any_answer(app)

        assert "Done" in app.last_answer_markdown


@pytest.mark.asyncio
async def test_textual_app_shows_tool_call_details():
    tools = StructuredHybridTools()
    app = LolMetaTuiApp(tools=tools)

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "Zed into Diana?"
        await pilot.press("enter")
        await pilot.pause()

        titles = [detail.title for detail in app.process_details]
        assert "工具调用：get_datadragon_champion" in titles
        assert "工具调用：search_lol_knowledge" in titles
        tool_detail = next(detail for detail in app.process_details if detail.title == "工具调用：get_datadragon_champion")
        assert tool_detail.payload["args"] == {"champion": "Diana"}
        assert tool_detail.payload["output"]["champion"]["id"] == "Diana"


@pytest.mark.asyncio
async def test_textual_preserves_answer_whitespace():
    app = LolMetaTuiApp(tools=DirectWhitespaceTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "whitespace"
        await pilot.press("enter")
        await pilot.pause()

        assert app.last_answer_markdown == "First line\n  keep indent\n\ntrailing spaces  "


@pytest.mark.asyncio
async def test_textual_renders_long_answer():
    app = LolMetaTuiApp(tools=DirectLongAnswerTools())

    async with app.run_test(size=(80, 12)) as pilot:
        command = app.query_one("#command-input")
        command.value = "long answer"
        await pilot.press("enter")
        expected_answer = "".join(f"Line {index}\n\n" for index in range(80))
        await _wait_for_answer(app, expected_answer)

        assert app.last_answer_markdown == expected_answer
        assert app.query_one("Markdown") is not None


@pytest.mark.asyncio
async def test_textual_chat_renders_markdown_once_after_answer_returns():
    app = RecordingUpdateApp(tools=DirectFinalOnlyTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "refresh answer"
        await pilot.press("enter")
        await _wait_for_answer(app, "Line one\nLine two")

        assert app.answer_updates == ["Line one\nLine two"]


@pytest.mark.asyncio
async def test_textual_app_does_not_rewrite_malformed_bold_text_into_list_item():
    app = RecordingUpdateApp(tools=DirectMalformedBoldTools())
    raw_answer = "Current data: pick rate* 20.0%**, win rate medium."

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "Ezreal pick rate"
        await pilot.press("enter")
        await _wait_for_answer(app, raw_answer)

        assert app.answer_updates == [raw_answer]


@pytest.mark.asyncio
async def test_textual_app_preserves_heading_markdown_without_custom_normalization():
    app = LolMetaTuiApp(tools=DirectBadHeadingTools())
    raw_answer = "## Title\n\n### Subtitle\n\nBody"

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "heading test"
        await pilot.press("enter")
        await _wait_for_answer(app, raw_answer)

        assert app.last_answer_markdown == raw_answer


@pytest.mark.asyncio
async def test_textual_app_keeps_late_tool_details_above_answer():
    app = LolMetaTuiApp(tools=StructuredHybridTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "Zed into Diana?"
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
async def test_textual_detail_panels_hide_summaries_from_titles_and_body():
    app = LolMetaTuiApp(tools=StructuredHybridTools())

    async with app.run_test() as pilot:
        command = app.query_one("#command-input")
        command.value = "detail panel titles"
        await pilot.press("enter")
        await pilot.pause()

        titles = [child.title for child in app.query_one("#feed").children if type(child).__name__ == "Collapsible"]
        assert titles == [
            "结构化数据",
            "检索证据",
            "工具调用：get_datadragon_champion",
            "工具调用：search_lol_knowledge",
        ]
        assert list(app.query(".detail-summary")) == []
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
        command.value = "/unknown"
        await pilot.press("enter")
        command.value = "/build Ahri"
        await pilot.press("enter")
        await pilot.pause()

        rendered = "\n".join(str(widget.content) for widget in app.query(".message"))
        assert "命令：" in rendered
        assert "未知命令：/unknown" in rendered
        assert "未知命令：/build" in rendered


def test_handle_chat_input_calls_ask_without_printing_metadata_section():
    tools = FakeTools()
    output = io.StringIO()

    keep_running = handle_line("Ahri mid win rate?", tools, output)

    assert keep_running is True
    assert tools.calls == [("ask_lol_meta", ("Ahri mid win rate?",), {})]
    rendered = output.getvalue()
    assert "回答" in rendered
    assert "=== 回答 ===" not in rendered
    assert "Ahri mid has a 51.8% win rate." in rendered
    assert rendered.count("Ahri mid has a 51.8% win rate.") == 1
    assert "METADATA" not in rendered
    assert "source: opgg" not in rendered
    assert "freshness: 2026-05-12T07:00:00+00:00" not in rendered
    assert "generation:" not in rendered
    assert "结构化数据" in rendered
    assert "=== 结构化数据 ===" not in rendered
    assert "模式：structured" in rendered
    assert "champion: Ahri" in rendered
    assert rendered.index("结构化数据") < rendered.index("回答")
    assert "=== RAG CONTEXT ===" not in rendered
    assert "=== LLM OUTPUT ===" not in rendered
    assert "=== LLM INPUT ===" not in rendered
    assert "=== RAW JSON ===" not in rendered
    assert '"system_prompt": "Use local data."' not in rendered


def test_chat_output_cleans_markdown_and_summarizes_structured_data():
    output = io.StringIO()

    handle_line("Garen top build?", MarkdownAnswerTools(), output)

    rendered = output.getvalue()
    assert "结构化数据" in rendered
    assert "champion: Garen" in rendered
    assert "位置：top (top)" in rendered
    assert "win_rate: 52.1%" in rendered
    assert "出装 #1: Stridebreaker" in rendered
    assert "回答" in rendered
    assert "=== 回答 ===" not in rendered
    assert "**" in rendered
    assert "Garen top" in rendered
    assert "- **Recommended build**: Stridebreaker" in rendered


def test_chat_output_shows_structured_and_retrieval_sections_for_structured_hybrid():
    output = io.StringIO()

    handle_line("Syndra into Annie?", StructuredHybridTools(), output)

    rendered = output.getvalue()
    assert "结构化数据" in rendered
    assert "=== 结构化数据 ===" not in rendered
    assert "模式：structured_hybrid" in rendered
    assert "champion: Syndra" in rendered
    assert "对手：Annie (Annie)" in rendered
    assert "对线 #1: win_rate=48.7%, games=2400" in rendered
    assert "检索证据" in rendered
    assert "工具调用" in rendered
    assert "get_datadragon_champion" in rendered
    assert "champion=Diana" in rendered
    assert "16.10:Syndra:mid:matchup:Annie | 检索=bm25" in rendered
    assert rendered.index("结构化数据") < rendered.index("检索证据")
    assert rendered.index("检索证据") < rendered.index("工具调用")
    assert rendered.index("工具调用") < rendered.index("回答")


def test_chat_input_uses_ask():
    tools = FakeTools()
    output = io.StringIO()

    keep_running = handle_line("Zed into Diana?", tools, output)

    assert keep_running is True
    assert tools.calls == [("ask_lol_meta", ("Zed into Diana?",), {})]
    rendered = output.getvalue()
    assert "回答" in rendered
    assert "Ahri mid has a 51.8% win rate." in rendered


def test_chat_input_answer_renders_markdown_when_lines_complete():
    output = io.StringIO()

    handle_line("Garen top build?", DirectMarkdownTools(), output)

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

    assert handle_line("/refresh", tools, output) is True
    assert handle_line("/stats Ahri mid 14.10", tools, output) is True
    assert handle_line("/matchup Aatrox Fiora top", tools, output) is True
    assert handle_line("/search current adc strong", tools, output) is True
    assert handle_line("/rebuild-index", tools, output) is True
    assert handle_line("/refresh-status", tools, output) is True

    assert tools.calls == [
        ("refresh_data", (), {}),
        ("get_champion_stats", ("Ahri",), {"role": "mid", "patch": "14.10"}),
        ("get_matchup", ("Aatrox", "Fiora", "top"), {"patch": None}),
        ("search_lol_knowledge", ("current adc strong",), {"filters": None}),
        ("rebuild_vector_index", (), {}),
        ("refresh_status", (), {}),
    ]


def test_tool_commands_parse_role_patch_from_the_right_and_join_champion_tokens():
    tools = FakeTools()
    output = io.StringIO()

    assert handle_line("/stats Miss Fortune bot 16.10", tools, output) is True
    assert handle_line("/matchup Miss Fortune Caitlyn bot 16.10", tools, output) is True
    assert handle_line("/matchup Garen Fiora top", tools, output) is True

    assert tools.calls == [
        ("get_champion_stats", ("Miss Fortune",), {"role": "bot", "patch": "16.10"}),
        ("get_matchup", ("Miss Fortune", "Caitlyn", "bot"), {"patch": "16.10"}),
        ("get_matchup", ("Garen", "Fiora", "top"), {"patch": None}),
    ]


def test_refresh_command_parses_batch_options():
    tools = FakeTools()

    handle_line("/refresh --popular --limit 3", tools, io.StringIO())

    assert tools.calls == [("refresh_data", (), {"mode": "popular", "limit": 3})]


def test_search_output_shows_retrieval_source_and_score():
    output = io.StringIO()

    handle_line("/search Ahri build", FakeTools(), output)

    rendered = output.getvalue()
    assert "检索结果" in rendered
    assert "=== 检索结果 ===" not in rendered
    assert "查询：Ahri build" in rendered
    assert "14.10:Ahri:mid:build:0 | 检索=bm25 | score=0.750" in rendered
    assert "Ahri mid recommended build #1: Malignance." in rendered
    assert "=== RAG CHUNKS JSON ===" not in rendered


def test_handle_line_shows_usage_for_unknown_or_incomplete_commands():
    tools = FakeTools()
    output = io.StringIO()

    assert handle_line("/build Ahri", tools, output) is True
    assert handle_line("/unknown", tools, output) is True

    rendered = output.getvalue()
    assert "未知命令：/build" in rendered
    assert "未知命令：/unknown" in rendered


def test_handle_exit_stops_repl():
    assert handle_line("/exit", FakeTools(), io.StringIO()) is False




