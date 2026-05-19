from __future__ import annotations

import asyncio
import json
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Collapsible, Header, Input, Markdown, Static

from config import Settings
from ingestion.models import normalize_role
from mcp_server.tools import LolTools


HELP_TEXT = """命令：
  <问题>                                直接提问英雄联盟版本、英雄、出装或对线问题
  /refresh [--popular|--all] [--limit N]  刷新 Data Dragon 与 OP.GG 本地数据
  /refresh-status                         查看最近刷新状态
  /rebuild-index                          重建本地向量索引
  /stats <英雄> [位置] [版本]              查看英雄统计
  /matchup <英雄> <对手> <位置> [版本]     查看对线数据
  /search <查询>                           检索本地知识库
  /help                                    显示帮助
  /exit                                    退出
"""

WELCOME_TEXT = HELP_TEXT.rstrip()


@dataclass(frozen=True)
class ParsedInput:
    command: str
    args: list[str]


@dataclass(frozen=True)
class DetailView:
    kind: str
    title: str
    summary: str
    payload: Any


@dataclass(frozen=True)
class ResultView:
    answer_markdown: str
    details: list[DetailView]
    error: str | None = None


class LolMetaTuiApp(App):
    """Textual chat UI for the local League meta tools."""

    TITLE = "OPGG AI Agent"
    SUB_TITLE = "本地英雄联盟版本助手"
    BINDINGS = [("ctrl+c", "quit", "退出")]
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen {
        layout: vertical;
        background: $surface;
    }

    #feed {
        height: 1fr;
        padding: 1 2;
    }

    #command-row {
        dock: bottom;
        height: 3;
        padding: 0 1;
        background: $panel;
    }

    #command-input {
        width: 1fr;
    }

    .message {
        margin-bottom: 1;
    }

    .user-message {
        color: $accent;
        text-style: bold;
    }

    .welcome-message {
        color: $text-muted;
    }

    .detail-summary {
        color: $text-muted;
    }

    .detail-json {
        color: $text;
        background: $boost;
        padding: 1;
    }

    .answer {
        border-left: solid $accent;
        padding-left: 1;
        margin-bottom: 1;
    }

    .error {
        color: $error;
    }
    """

    def __init__(self, tools: LolTools | None = None) -> None:
        super().__init__()
        self.tools = tools or LolTools()
        self.process_details: list[DetailView] = []
        self.last_answer_markdown: str | None = None
        self._current_answer_widget: Markdown | None = None
        self._follow_output_to_bottom = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(id="feed"):
            yield Static(WELCOME_TEXT, classes="message welcome-message", markup=False)
        with Horizontal(id="command-row"):
            yield Input(placeholder="输入问题或 /help", id="command-input")

    def on_mount(self) -> None:
        self.query_one("#command-input", Input).focus()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value.strip()
        event.input.value = ""
        if not line:
            return
        self.run_worker(self._handle_line(line), group="commands", exit_on_error=False)

    async def _handle_line(self, line: str) -> None:
        parsed = parse_line(line)
        if parsed.command == "exit":
            await self._add_system_message("再见。")
            self.exit()
            return
        if parsed.command == "empty":
            return
        if parsed.command == "help":
            await self._add_system_message(HELP_TEXT.rstrip())
            return

        await self._add_user_message(line)
        self._current_answer_widget = None
        self._follow_output_to_bottom = False
        try:
            await self._dispatch(parsed)
        except Exception as exc:  # noqa: BLE001 - TUI should surface command failures.
            await self._add_error(str(exc))

    async def _dispatch(self, parsed: ParsedInput) -> None:
        command = parsed.command
        args = parsed.args
        if command == "chat":
            await self._run_chat(args[0])
            return
        if command == "refresh":
            mode, limit = _parse_refresh_args(args)
            await self._show_non_chat_result(self.tools.refresh_data(mode=mode, limit=limit))
            return
        if command == "refresh-status":
            await self._show_non_chat_result(self.tools.refresh_status())
            return
        if command == "rebuild-index":
            await self._show_non_chat_result(self.tools.rebuild_vector_index())
            return
        if command == "stats":
            parsed_args = _parse_stats_args(args)
            if parsed_args is None:
                await self._add_system_message("用法：/stats <英雄> [位置] [版本]")
                return
            champion, role, patch = parsed_args
            await self._show_non_chat_result(self.tools.get_champion_stats(champion, role=role, patch=patch))
            return
        if command == "matchup":
            parsed_args = _parse_matchup_args(args)
            if parsed_args is None:
                await self._add_system_message("用法：/matchup <英雄> <对手> <位置> [版本]")
                return
            champion, opponent, role, patch = parsed_args
            await self._show_non_chat_result(self.tools.get_matchup(champion, opponent, role, patch=patch))
            return
        if command == "search":
            if not args:
                await self._add_system_message("用法：/search <查询>")
                return
            await self._show_non_chat_result(self.tools.search_lol_knowledge(" ".join(args)))
            return

        await self._add_system_message(f"未知命令：/{command}\n{HELP_TEXT.rstrip()}")

    async def _run_chat(self, question: str) -> None:
        result = await asyncio.to_thread(self.tools.ask_lol_meta, question)
        await self._show_chat_result(result)

    async def _show_chat_result(self, result: dict[str, Any]) -> None:
        view = build_result_view(result)
        for detail in view.details:
            await self._add_detail(detail)
        answer_widget = await self._add_answer_widget()
        markdown = view.answer_markdown
        await self._update_answer_widget(answer_widget, markdown)
        self.last_answer_markdown = markdown
        if view.error:
            await self._add_error(view.error)

    async def _show_non_chat_result(self, result: dict[str, Any]) -> None:
        if "answer" in result:
            await self._show_chat_result(result)
            return
        if "chunks" in result and "query" in result:
            await self._add_detail(
                DetailView(
                    kind="retrieval",
                    title="检索结果",
                    summary=_summarize_chunks(result.get("chunks", []), mode=str(result.get("query", ""))),
                    payload=result,
                )
            )
            return
        await self._add_detail(
            DetailView(
                kind="tool_result",
                title="工具结果",
                summary=_summarize_tool_output(result) if isinstance(result, dict) else str(result),
                payload=result,
            )
        )

    async def _add_user_message(self, text: str) -> None:
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        await feed.mount(Static(f"你：{text}", classes="message user-message", markup=False))
        _scroll_end_if(feed, autoscroll)

    async def _add_system_message(self, text: str) -> None:
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        await feed.mount(Static(text, classes="message", markup=False))
        _scroll_end_if(feed, autoscroll)

    async def _add_error(self, text: str) -> None:
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        await feed.mount(Static(f"错误：{text}", classes="message error", markup=False))
        _scroll_end_if(feed, autoscroll)

    async def _add_detail(self, detail: DetailView) -> None:
        self.process_details.append(detail)
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        payload = _to_pretty_json(detail.payload)
        collapsible = Collapsible(
            Static(payload, classes="detail-json", markup=False),
            title=_detail_display_title(detail),
            collapsed=True,
        )
        if self._current_answer_widget is not None:
            await feed.mount(collapsible, before=self._current_answer_widget)
        else:
            await feed.mount(collapsible)
        _scroll_end_if(feed, autoscroll)

    async def _add_answer_widget(self) -> Markdown:
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        widget = Markdown("", classes="answer")
        await feed.mount(widget)
        self._current_answer_widget = widget
        self._follow_output_to_bottom = autoscroll
        _scroll_end_if(feed, autoscroll)
        return widget

    async def _update_answer_widget(self, widget: Markdown, markdown: str) -> None:
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = self._follow_output_to_bottom or _should_autoscroll(feed)
        await widget.update(markdown)
        _scroll_end_if(feed, autoscroll)

def parse_line(line: str) -> ParsedInput:
    stripped = line.strip()
    if not stripped:
        return ParsedInput("empty", [])
    if not stripped.startswith("/"):
        return ParsedInput("chat", [stripped])
    parts = shlex.split(stripped)
    if not parts:
        return ParsedInput("empty", [])
    return ParsedInput(parts[0][1:].lower(), parts[1:])


def handle_line(line: str, tools: LolTools, output: TextIO = sys.stdout) -> bool:
    parsed = parse_line(line)
    command = parsed.command
    args = parsed.args

    if command == "empty":
        return True
    if command == "exit":
        output.write("再见。\n")
        return False
    if command == "help":
        output.write(HELP_TEXT)
        return True
    if command == "chat":
        _print_result(tools.ask_lol_meta(args[0]), output)
        return True
    if command == "refresh":
        mode, limit = _parse_refresh_args(args)
        _print_result(tools.refresh_data(mode=mode, limit=limit), output)
        return True
    if command == "refresh-status":
        _print_result(tools.refresh_status(), output)
        return True
    if command == "rebuild-index":
        _print_result(tools.rebuild_vector_index(), output)
        return True
    if command == "stats":
        parsed_args = _parse_stats_args(args)
        if parsed_args is None:
            output.write("用法：/stats <英雄> [位置] [版本]\n")
            return True
        champion, role, patch = parsed_args
        _print_result(tools.get_champion_stats(champion, role=role, patch=patch), output)
        return True
    if command == "matchup":
        parsed_args = _parse_matchup_args(args)
        if parsed_args is None:
            output.write("用法：/matchup <英雄> <对手> <位置> [版本]\n")
            return True
        champion, opponent, role, patch = parsed_args
        _print_result(tools.get_matchup(champion, opponent, role, patch=patch), output)
        return True
    if command == "search":
        if not args:
            output.write("用法：/search <查询>\n")
            return True
        _print_result(tools.search_lol_knowledge(" ".join(args)), output)
        return True

    output.write(f"未知命令：/{command}\n")
    output.write(HELP_TEXT)
    return True


def run_repl(tools: LolTools | None = None, input_stream: TextIO = sys.stdin, output: TextIO = sys.stdout) -> None:
    tools = tools or LolTools()
    _print_startup(tools.settings, output)
    output.write(HELP_TEXT)
    while True:
        output.write("> ")
        output.flush()
        line = input_stream.readline()
        if not line:
            output.write("\n")
            break
        try:
            if not handle_line(line, tools, output):
                break
        except KeyboardInterrupt:
            output.write("\n再见。\n")
            break
        except Exception as exc:  # noqa: BLE001 - REPL should not crash on one failed command.
            output.write(f"错误：{exc}\n")


def main() -> None:
    LolMetaTuiApp().run()


def build_result_view(result: dict[str, Any]) -> ResultView:
    details: list[DetailView] = []
    rag = result.get("rag") or {}
    mode = rag.get("mode", "unknown")
    data = result.get("data")
    if isinstance(data, dict):
        if isinstance(data.get("structured"), dict):
            payload = {"mode": mode, "structured": data["structured"]}
            if data.get("chunks"):
                payload["chunks"] = data["chunks"]
            details.append(
                DetailView(
                    kind="structured",
                    title="结构化数据",
                    summary=_summarize_structured_payload(data["structured"], mode),
                    payload=payload,
                )
            )
            if data.get("chunks"):
                details.append(
                    DetailView(
                        kind="retrieval",
                        title="检索证据",
                        summary=_summarize_chunks(data.get("chunks", []), mode=mode),
                        payload={"mode": mode, "chunks": data.get("chunks", [])},
                    )
                )
        elif data.get("chunks"):
            details.append(
                DetailView(
                kind="retrieval",
                title="检索证据",
                    summary=_summarize_chunks(data.get("chunks", []), mode=mode),
                    payload={"mode": mode, "chunks": data.get("chunks", [])},
                )
            )
        elif data:
            details.append(
                DetailView(
                kind="structured",
                title="结构化数据",
                    summary=_summarize_structured_payload(data, mode),
                    payload={"mode": mode, "structured": data},
                )
            )

    tool_calls = (result.get("tools") or {}).get("calls") or []
    for call in tool_calls:
        normalized_call = _normalize_tool_call_record(call)
        details.append(
            DetailView(
                kind="tool_call",
                title=f"工具调用：{normalized_call.get('name', 'unknown')}",
                summary=_summarize_tool_call(normalized_call),
                payload=normalized_call,
            )
        )

    error = None
    if result.get("error"):
        error = f"{result.get('error')}: {result.get('message', '')}".rstrip()
    return ResultView(answer_markdown=str(result.get("answer", "")), details=details, error=error)


def _parse_stats_args(args: list[str]) -> tuple[str, str | None, str | None] | None:
    if not args:
        return None
    remaining, patch = _pop_patch(args)
    role = None
    if remaining and _is_role(remaining[-1]):
        role = _normalize_role_token(remaining[-1])
        remaining = remaining[:-1]
    if not remaining:
        return None
    return " ".join(remaining), role, patch


def _parse_matchup_args(args: list[str]) -> tuple[str, str, str, str | None] | None:
    remaining, patch = _pop_patch(args)
    if len(remaining) < 3 or not _is_role(remaining[-1]):
        return None
    role = _normalize_role_token(remaining[-1])
    entity_parts = remaining[:-1]
    if len(entity_parts) < 2:
        return None
    champion = " ".join(entity_parts[:-1])
    opponent = entity_parts[-1]
    return champion, opponent, role, patch


def _pop_patch(args: list[str]) -> tuple[list[str], str | None]:
    if args and _is_patch(args[-1]):
        return args[:-1], args[-1]
    return list(args), None


def _is_patch(value: str) -> bool:
    return re.fullmatch(r"\d{1,2}\.\d{1,2}(?:\.\d+)?", value) is not None


def _is_role(value: str) -> bool:
    return _normalize_role_token(value) in {"top", "jungle", "mid", "bot", "support"}


def _normalize_role_token(value: str) -> str:
    return normalize_role(value) or value


def _parse_refresh_args(args: list[str]) -> tuple[str | None, int | None]:
    mode = None
    limit = None
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in {"--popular", "--conservative"}:
            mode = "popular"
        elif arg == "--manual":
            mode = "manual"
        elif arg == "--all":
            mode = "all"
        elif arg == "--limit" and index + 1 < len(args):
            limit = int(args[index + 1])
            index += 1
        index += 1
    return mode, limit


def _print_startup(settings: Settings, output: TextIO) -> None:
    generation = "已启用" if settings.openai_api_key and settings.openai_model else "未启用"
    output.write("OPGG 智能体 TUI\n")
    output.write(f"数据={Path(settings.sqlite_path)}\n")
    output.write(f"OpenAI 兼容生成={generation}\n")


def _print_result(result: dict[str, Any], output: TextIO) -> None:
    if "chunks" in result and "query" in result:
        _print_search_result(result, output)
        return
    if "answer" in result:
        _print_chat_result(result, output)
        return

    _print_section("工具结果", output)
    if result.get("error"):
        output.write(f"{result['error']}: {result.get('message', '')}\n")
    output.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    output.write("\n")


def _print_chat_result(result: dict[str, Any], output: TextIO) -> None:
    rag = result.get("rag") or {}
    data = result.get("data")
    if isinstance(data, dict) and data.get("structured"):
        _print_section("结构化数据", output)
        if rag:
            output.write(f"模式：{rag.get('mode', 'unknown')}\n")
        _print_structured_data(data["structured"], output)
        _print_section("检索证据", output)
        _print_chunks(data.get("chunks", []), output)
    elif isinstance(data, dict) and data.get("chunks"):
        _print_section("检索证据", output)
        if rag:
            output.write(f"模式：{rag.get('mode', 'unknown')}\n")
        _print_chunks(data.get("chunks", []), output)
    else:
        _print_section("结构化数据", output)
        if rag:
            output.write(f"模式：{rag.get('mode', 'unknown')}\n")
        if isinstance(data, dict):
            _print_structured_data(data, output)

    tool_calls = (result.get("tools") or {}).get("calls") or []
    if tool_calls:
        _print_section("工具调用", output)
        _print_tool_calls(tool_calls, output)

    _print_section("回答", output)
    output.write(f"{str(result['answer']).rstrip()}\n")
    if result.get("error"):
        output.write(f"{result['error']}: {result.get('message', '')}\n")


def _print_search_result(result: dict[str, Any], output: TextIO) -> None:
    _print_section("检索结果", output)
    output.write(f"查询：{result.get('query', '')}\n")
    filters = result.get("filters") or {}
    if filters:
        output.write(f"过滤：{_format_key_values(filters)}\n")
    _print_chunks(result.get("chunks", []), output)


def _print_section(title: str, output: TextIO) -> None:
    output.write(f"{title}\n")


def _print_structured_data(data: dict[str, Any], output: TextIO) -> None:
    for key in ("champion", "champion_id"):
        if data.get(key):
            output.write(f"{key}: {data[key]}\n")
    if data.get("role_label") and data.get("role"):
        output.write(f"位置：{data['role_label']} ({data['role']})\n")
    elif data.get("role"):
        output.write(f"位置：{data['role']}\n")
    if data.get("opponent"):
        opponent = data["opponent"]
        opponent_id = data.get("opponent_id")
        output.write(f"对手：{opponent} ({opponent_id})\n" if opponent_id else f"对手：{opponent}\n")
    stats = data.get("stats") or {}
    if stats:
        output.write("统计：\n")
        for key, value in stats.items():
            metric_key, metric_value = _format_metric_value(key, value)
            output.write(f"  {metric_key}: {metric_value}\n")
    for index, build in enumerate(data.get("builds") or [], start=1):
        items = ", ".join(str(item) for item in build.get("items", []))
        suffix = _format_optional_rates(build)
        output.write(f"出装 #{index}: {items}{suffix}\n")
    for index, rune in enumerate(data.get("runes") or [], start=1):
        parts = [rune.get("primary"), rune.get("keystone"), rune.get("secondary")]
        suffix = _format_optional_rates(rune)
        output.write(f"符文 #{index}: {' / '.join(str(part) for part in parts if part)}{suffix}\n")
    skills = data.get("skills")
    if skills:
        order = " > ".join(str(item) for item in skills.get("order", []))
        suffix = _format_optional_rates(skills)
        output.write(f"技能：{order}{suffix}\n")
    matchup = data.get("matchup")
    if matchup:
        output.write(f"对线：{_format_key_values(_format_metric_value(key, value) for key, value in matchup.items())}\n")
    for index, matchup_entry in enumerate(data.get("matchups") or [], start=1):
        matchup_payload = matchup_entry.get("matchup") or {}
        if matchup_payload:
            output.write(
                f"对线 #{index}: "
                f"{_format_key_values(_format_metric_value(key, value) for key, value in matchup_payload.items())}\n"
            )
    champion_snapshot = data.get("champion_snapshot") or {}
    for index, build in enumerate(champion_snapshot.get("builds") or [], start=1):
        items = ", ".join(str(item) for item in build.get("items", []))
        suffix = _format_optional_rates(build)
        output.write(f"己方出装 #{index}: {items}{suffix}\n")
    opponent_snapshot = data.get("opponent_snapshot") or {}
    opponent_stats = opponent_snapshot.get("stats") or {}
    if opponent_stats:
        output.write("对手统计：\n")
        for key, value in opponent_stats.items():
            metric_key, metric_value = _format_metric_value(key, value)
            output.write(f"  {metric_key}: {metric_value}\n")


def _print_chunks(chunks: list[dict[str, Any]], output: TextIO) -> None:
    if not chunks:
        output.write("无片段\n")
        return
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        retrieval = metadata.get("retrieval", "unknown")
        score = metadata.get("score")
        score_text = f" | score={float(score):.3f}" if score is not None else ""
        section = metadata.get("section")
        section_text = f" | section={section}" if section else ""
        output.write(f"[{index}] {chunk.get('id')} | 检索={retrieval}{score_text}{section_text}\n")
        output.write(f"    文本：{chunk.get('text', '')}\n")
        visible_metadata = {
            key: metadata[key]
            for key in ("champion", "champion_id", "role_label", "role", "opponent", "opponent_id", "patch", "source", "freshness")
            if metadata.get(key) is not None
        }
        if visible_metadata:
            output.write(f"    元数据：{_format_key_values(visible_metadata)}\n")


def _print_tool_calls(calls: list[dict[str, Any]], output: TextIO) -> None:
    for index, call in enumerate(calls, start=1):
        output.write(f"[{index}] {call.get('name', 'unknown')}\n")
        args = _normalize_tool_args(call.get("args"))
        if args:
            output.write(f"    参数：{_format_key_values(args)}\n")
        output_payload = call.get("output")
        if isinstance(output_payload, dict):
            summary = _summarize_tool_output(output_payload)
            output.write(f"    输出：{summary}\n")
        elif output_payload is not None:
            output.write(f"    输出：{output_payload}\n")


def _summarize_tool_output(payload: dict[str, Any]) -> str:
    if payload.get("error"):
        return f"{payload.get('error')}: {payload.get('message', '')}"
    if isinstance(payload.get("candidates"), list):
        candidates = payload["candidates"][:5]
        return "; ".join(
            f"{candidate.get('display_name', candidate.get('matched_alias', ''))}({candidate.get('champion_id', '')})"
            for candidate in candidates
        )
    if isinstance(payload.get("matchups"), list):
        return f"matchups={len(payload['matchups'])}"
    if isinstance(payload.get("chunks"), list):
        return f"chunks={len(payload['chunks'])}"
    return _format_key_values({key: value for key, value in payload.items() if isinstance(value, str | int | float | bool)})


def _detail_display_title(detail: DetailView) -> str:
    return detail.title


def _should_autoscroll(feed: VerticalScroll) -> bool:
    return feed.max_scroll_y == 0 or feed.is_vertical_scroll_end


def _scroll_end_if(feed: VerticalScroll, should_scroll: bool) -> None:
    if should_scroll:
        feed.scroll_end(animate=False, immediate=True)
        feed.app.call_after_refresh(feed.scroll_end, animate=False, immediate=True)
        feed.app.call_later(feed.scroll_end, animate=False, immediate=True)


def _normalize_tool_call_record(call: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(call)
    normalized["args"] = _extract_tool_args(call)
    return normalized


def _extract_tool_args(event: dict[str, Any] | None) -> dict[str, Any]:
    if not event:
        return {}
    args = _normalize_tool_args(event.get("args"))
    if args:
        return args
    return _normalize_tool_args(event.get("query"))


def _normalize_tool_args(args: Any) -> dict[str, Any]:
    if args is None:
        return {}
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            decoded = json.loads(args)
        except json.JSONDecodeError:
            return {"raw": args}
        if isinstance(decoded, dict):
            return decoded
        return {"raw": decoded}
    return {"raw": args}


def _summarize_structured_payload(payload: dict[str, Any], mode: str) -> str:
    parts = [f"mode={mode}"]
    for key in ("champion", "champion_id", "role", "opponent", "opponent_id", "patch", "source"):
        if payload.get(key) is not None:
            parts.append(f"{key}={payload[key]}")
    stats = payload.get("stats")
    if isinstance(stats, dict) and stats:
        parts.append(f"stats={len(stats)}")
    for key in ("builds", "runes", "matchups", "chunks"):
        value = payload.get(key)
        if isinstance(value, list):
            parts.append(f"{key}={len(value)}")
    return ", ".join(parts)


def _summarize_chunks(chunks: list[dict[str, Any]], mode: str | None = None) -> str:
    parts = []
    if mode:
        parts.append(f"mode={mode}")
    parts.append(f"chunks={len(chunks)}")
    if chunks:
        first = chunks[0]
        metadata = first.get("metadata") or {}
        if metadata.get("retrieval"):
            parts.append(f"retrieval={metadata['retrieval']}")
        if metadata.get("score") is not None:
            parts.append(f"top_score={float(metadata['score']):.3f}")
    return ", ".join(parts)


def _summarize_tool_call(call: dict[str, Any]) -> str:
    args = _normalize_tool_args(call.get("args"))
    if args:
        return _format_key_values(args)
    return ""


def _to_pretty_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def _format_key_values(values: dict[str, Any] | Any) -> str:
    if isinstance(values, dict):
        items = values.items()
    else:
        items = values
    return ", ".join(f"{key}={value}" for key, value in items)


def _format_metric_value(key: str, value: Any) -> tuple[str, Any]:
    if isinstance(value, float) and key.endswith("_rate"):
        return key, f"{value:.1%}"
    return key, value


def _format_optional_rates(payload: dict[str, Any]) -> str:
    parts = []
    for key in ("win_rate", "pick_rate"):
        if isinstance(payload.get(key), float):
            parts.append(f"{key}={payload[key]:.1%}")
    return f" ({', '.join(parts)})" if parts else ""


if __name__ == "__main__":
    main()
