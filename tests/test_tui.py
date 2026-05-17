from __future__ import annotations

import io

from ui.rich_renderer import RichMarkdownStreamBuffer, normalize_markdown_for_rich, render_markdown_to_text
from ui.tui import ParsedInput, handle_line, parse_line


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


def test_parse_line_recognizes_chat_and_commands():
    assert parse_line("Ahri mid 胜率怎么样") == ParsedInput("chat", ["Ahri mid 胜率怎么样"])
    assert parse_line("/stats Ahri mid") == ParsedInput("stats", ["Ahri", "mid"])
    assert parse_line('/build "Miss Fortune" bot 14.10') == ParsedInput("build", ["Miss Fortune", "bot", "14.10"])
    assert parse_line("/matchup Aatrox Fiora top") == ParsedInput("matchup", ["Aatrox", "Fiora", "top"])
    assert parse_line("/refresh opgg") == ParsedInput("refresh", ["opgg"])
    assert parse_line("/refresh-status") == ParsedInput("refresh-status", [])
    assert parse_line("/rebuild-index") == ParsedInput("rebuild-index", [])
    assert parse_line("/exit") == ParsedInput("exit", [])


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
    assert "**" not in rendered
    assert "盖伦 上单" in rendered
    assert "推荐出装：挺进破坏者" in rendered


def test_markdown_formatter_renders_headings_lists_and_tables_for_terminal():
    markdown = """# Matchup Summary

## Build
- **Stridebreaker**
* `Plated Steelcaps`
1. Trade after Q cooldown.

| Item | Win Rate |
| --- | ---: |
| Stridebreaker | 54.8% |
| Sterak's Gage | 52.1% |
"""

    rendered = render_markdown_to_text(markdown)

    assert "Matchup Summary" in rendered
    assert "Build" in rendered
    assert "Stridebreaker" in rendered
    assert "Plated Steelcaps" in rendered
    assert "Trade after Q cooldown." in rendered
    assert "| Item |" not in rendered
    assert "---" not in rendered
    assert "Item" in rendered
    assert "Win Rate" in rendered
    assert "Stridebreaker" in rendered
    assert "54.8%" in rendered
    assert "Sterak's Gage" in rendered
    assert "52.1%" in rendered


def test_markdown_formatter_normalizes_deepseek_compact_headings_and_tables():
    markdown = "##盖伦 vs锐雯对线指南\n\n###双方基础数据对比|英雄 |胜率 |\n|---|---| | 盖伦 |52.0% | | 锐雯 |50.0% |"

    normalized = normalize_markdown_for_rich(markdown)
    rendered = render_markdown_to_text(markdown)

    assert "## 盖伦" in normalized
    assert "### 双方基础数据对比\n|英雄" in normalized
    assert "| 盖伦 |52.0% |" in normalized
    assert "##盖伦" not in rendered
    assert "###双方" not in rendered
    assert "|英雄" not in rendered
    assert "盖伦" in rendered
    assert "锐雯" in rendered
    assert "52.0%" in rendered
    assert "50.0%" in rendered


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


def test_chat_input_streams_react_rounds_and_filters_process_messages():
    tools = StreamingTools()
    output = io.StringIO()

    keep_running = handle_line("劫怎么打皎月？", tools, output)

    assert keep_running is True
    assert tools.calls == [("stream_lol_meta", ("劫怎么打皎月？",), {})]
    rendered = output.getvalue()
    assert "══ QUERY ══" not in rendered
    assert "PREFETCH" in rendered
    assert "mode: structured_hybrid" in rendered
    assert "REACT ROUND 1" in rendered
    assert "TOOL  search_champion_entities" in rendered
    assert "ARGS  query=皎月" in rendered
    assert "OUT   黛安娜(Diana)" in rendered
    assert "FINAL ANSWER" not in rendered
    assert "结论：劫打皎月需要谨慎处理。" in rendered
    assert "好的，数据齐全了" not in rendered


def test_streaming_output_starts_react_round_on_new_line_without_tui_process_filtering():
    output = io.StringIO()

    handle_line("劫怎么打皎月？", StreamingToolAfterOpenLineTools(), output)

    rendered = output.getvalue()
    assert "══ QUERY ══" not in rendered
    assert "\nREACT ROUND 1\n" in rendered
    assert "结论：REACT ROUND 1" not in rendered
    assert "FINAL ANSWER" not in rendered
    assert "结论：\n\nREACT ROUND 1" in rendered
    assert "劫打皎月要注意换血节奏。\n" in rendered


def test_streaming_answer_renders_markdown_when_lines_complete():
    output = io.StringIO()

    handle_line("盖伦上单出什么", StreamingMarkdownTools(), output)

    rendered = output.getvalue()
    assert "Summary" in rendered
    assert "== Summary ==" not in rendered
    assert "Stridebreaker" in rendered
    assert "| Item |" not in rendered
    assert "StridebreakerItem" not in rendered
    assert "Sterak's Gage" in rendered
    assert "52.1%" in rendered


def test_streaming_answer_delta_buffers_until_markdown_boundary_or_end():
    buffer = RichMarkdownStreamBuffer()

    assert buffer.push("## 结论") == ""
    assert buffer.push("\n\n- **劫**打皎月需要谨慎处理。") == ""
    rendered = buffer.push("\n\n")

    assert "结论" in rendered
    assert "劫打皎月需要谨慎处理。" in rendered
    assert "**" not in rendered
    assert buffer.flush() == ""


def test_streaming_markdown_blocks_keep_blank_line_between_flushes():
    buffer = RichMarkdownStreamBuffer()

    first = buffer.push("## 标题\n\n")
    second = buffer.push("- **核心**：挺进破坏者\n\n")
    third = buffer.push("| 装备 | 作用 |\n| --- | --- |\n| 挺进破坏者 | 留人 |\n")
    third += buffer.flush()
    rendered = first + second + third

    assert "标题\n\n" in rendered
    assert "挺进破坏者\n\n" in rendered
    assert "装备" in rendered
    assert "作用" in rendered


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
