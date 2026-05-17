from __future__ import annotations

import asyncio
import json
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from markdown_it import MarkdownIt
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Collapsible, Footer, Header, Input, Markdown, Static

from config import Settings
from ingestion.models import normalize_role
from mcp_server.tools import LolTools


_STREAM_DONE = object()


HELP_TEXT = """Commands:
  <question>                              Ask a natural-language LoL meta question
  /refresh [riot|opgg|all]                Refresh local data
  /refresh opgg --popular --limit 30      Refresh conservative OP.GG target batch
  /refresh-status                         Show recent OP.GG refresh successes/failures
  /rebuild-index                          Rebuild Chroma vectors from local chunks
  /stats <champion> [role] [patch]        Show champion stats
  /build <champion> <role> [patch]        Show build, runes, and skills
  /matchup <champion> <opponent> <role> [patch]
  /search <query>                         Search local knowledge chunks
  /help                                   Show this help
  /exit                                   Quit
"""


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
    SUB_TITLE = "Local League meta assistant"
    BINDINGS = [("ctrl+c", "quit", "Quit")]
    CSS = """
    Screen {
        layout: vertical;
        background: $surface;
    }

    #status {
        height: auto;
        padding: 0 1;
        color: $text-muted;
        background: $panel;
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
        self.settings = getattr(self.tools, "settings", Settings())
        self.process_details: list[DetailView] = []
        self.last_answer_markdown: str | None = None
        self._current_answer_widget: Markdown | None = None
        self._pending_tool_calls: dict[str, dict[str, Any]] = {}
        self._follow_output_to_bottom = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(_startup_status_text(self.settings), id="status")
        yield VerticalScroll(id="feed")
        with Horizontal(id="command-row"):
            yield Input(placeholder="Ask a question or type /help", id="command-input")
        yield Footer()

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
            await self._add_system_message("Bye.")
            self.exit()
            return
        if parsed.command == "empty":
            return
        if parsed.command == "help":
            await self._add_system_message(HELP_TEXT.rstrip())
            return

        await self._add_user_message(line)
        self._current_answer_widget = None
        self._pending_tool_calls = {}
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
            source, mode, limit = _parse_refresh_args(args)
            await self._show_non_chat_result(self.tools.refresh_data(source=source, mode=mode, limit=limit))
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
                await self._add_system_message("Usage: /stats <champion> [role] [patch]")
                return
            champion, role, patch = parsed_args
            await self._show_non_chat_result(self.tools.get_champion_stats(champion, role=role, patch=patch))
            return
        if command == "build":
            parsed_args = _parse_build_args(args)
            if parsed_args is None:
                await self._add_system_message("Usage: /build <champion> <role> [patch]")
                return
            champion, role, patch = parsed_args
            await self._show_non_chat_result(self.tools.get_build_recommendation(champion, role, patch=patch))
            return
        if command == "matchup":
            parsed_args = _parse_matchup_args(args)
            if parsed_args is None:
                await self._add_system_message("Usage: /matchup <champion> <opponent> <role> [patch]")
                return
            champion, opponent, role, patch = parsed_args
            await self._show_non_chat_result(self.tools.get_matchup(champion, opponent, role, patch=patch))
            return
        if command == "search":
            if not args:
                await self._add_system_message("Usage: /search <query>")
                return
            await self._show_non_chat_result(self.tools.search_lol_knowledge(" ".join(args)))
            return

        await self._add_system_message(f"Unknown command: /{command}\n{HELP_TEXT.rstrip()}")

    async def _run_chat(self, question: str) -> None:
        if hasattr(self.tools, "stream_lol_meta"):
            answer = ""
            answer_widget: Markdown | None = None
            async for event in _iterate_stream_events(self.tools.stream_lol_meta(question)):
                detail = self._build_or_store_stream_detail(event)
                if detail is not None:
                    await self._add_detail(detail)
                    continue
                event_type = event.get("type")
                if event_type == "answer_start":
                    answer_widget = await self._add_answer_widget()
                    continue
                if event_type == "answer_delta":
                    answer += str(event.get("content", ""))
                    markdown = normalize_answer_markdown(answer)
                    if answer_widget is None:
                        answer_widget = await self._add_answer_widget()
                    await self._update_answer_widget(answer_widget, markdown)
                    self.last_answer_markdown = markdown
                    continue
                if event_type == "answer_end":
                    for pending_detail in self._flush_pending_tool_details():
                        await self._add_detail(pending_detail)
                    markdown = normalize_answer_markdown(answer)
                    if answer_widget is not None:
                        await self._update_answer_widget(answer_widget, markdown)
                    self.last_answer_markdown = markdown
            return

        await self._show_chat_result(self.tools.ask_lol_meta(question))

    async def _show_chat_result(self, result: dict[str, Any]) -> None:
        view = build_result_view(result)
        for detail in view.details:
            await self._add_detail(detail)
        answer_widget = await self._add_answer_widget()
        markdown = normalize_answer_markdown(view.answer_markdown)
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
                    title="Retrieval Results",
                    summary=_summarize_chunks(result.get("chunks", []), mode=str(result.get("query", ""))),
                    payload=result,
                )
            )
            return
        await self._add_detail(
            DetailView(
                kind="tool_result",
                title="Tool Result",
                summary=_summarize_tool_output(result) if isinstance(result, dict) else str(result),
                payload=result,
            )
        )

    async def _add_user_message(self, text: str) -> None:
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        await feed.mount(Static(f"You: {text}", classes="message user-message", markup=False))
        _scroll_end_if(feed, autoscroll)

    async def _add_system_message(self, text: str) -> None:
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        await feed.mount(Static(text, classes="message", markup=False))
        _scroll_end_if(feed, autoscroll)

    async def _add_error(self, text: str) -> None:
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        await feed.mount(Static(f"Error: {text}", classes="message error", markup=False))
        _scroll_end_if(feed, autoscroll)

    async def _add_detail(self, detail: DetailView) -> None:
        self.process_details.append(detail)
        feed = self.query_one("#feed", VerticalScroll)
        autoscroll = _should_autoscroll(feed)
        payload = _to_pretty_json(detail.payload)
        children: list[Static] = []
        if detail.summary:
            children.append(Static(detail.summary, classes="detail-summary", markup=False))
        children.append(Static(payload, classes="detail-json", markup=False))
        collapsible = Collapsible(
            *children,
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
        widget = Markdown("", classes="answer", parser_factory=create_answer_markdown_parser)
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

    def _build_or_store_stream_detail(self, event: dict[str, Any]) -> DetailView | None:
        event_type = event.get("type")
        if event_type == "tool_call":
            self._pending_tool_calls[_tool_event_key(event)] = event
            return None
        if event_type == "tool_result":
            call = self._pending_tool_calls.pop(_tool_event_key(event), None)
            return build_tool_interaction_detail(call, event)
        return build_stream_detail(event)

    def _flush_pending_tool_details(self) -> list[DetailView]:
        details = [
            detail
            for call in self._pending_tool_calls.values()
            if (detail := build_tool_interaction_detail(call, None)) is not None
        ]
        self._pending_tool_calls = {}
        return details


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
        output.write("Bye.\n")
        return False
    if command == "help":
        output.write(HELP_TEXT)
        return True
    if command == "chat":
        if hasattr(tools, "stream_lol_meta"):
            _print_stream(tools.stream_lol_meta(args[0]), args[0], output)
        else:
            _print_result(tools.ask_lol_meta(args[0]), output)
        return True
    if command == "refresh":
        source, mode, limit = _parse_refresh_args(args)
        _print_result(tools.refresh_data(source=source, mode=mode, limit=limit), output)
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
            output.write("Usage: /stats <champion> [role] [patch]\n")
            return True
        champion, role, patch = parsed_args
        _print_result(tools.get_champion_stats(champion, role=role, patch=patch), output)
        return True
    if command == "build":
        parsed_args = _parse_build_args(args)
        if parsed_args is None:
            output.write("Usage: /build <champion> <role> [patch]\n")
            return True
        champion, role, patch = parsed_args
        _print_result(tools.get_build_recommendation(champion, role, patch=patch), output)
        return True
    if command == "matchup":
        parsed_args = _parse_matchup_args(args)
        if parsed_args is None:
            output.write("Usage: /matchup <champion> <opponent> <role> [patch]\n")
            return True
        champion, opponent, role, patch = parsed_args
        _print_result(tools.get_matchup(champion, opponent, role, patch=patch), output)
        return True
    if command == "search":
        if not args:
            output.write("Usage: /search <query>\n")
            return True
        _print_result(tools.search_lol_knowledge(" ".join(args)), output)
        return True

    output.write(f"Unknown command: /{command}\n")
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
            output.write("\nBye.\n")
            break
        except Exception as exc:  # noqa: BLE001 - REPL should not crash on one failed command.
            output.write(f"Error: {exc}\n")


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
                    title="Structured Data",
                    summary=_summarize_structured_payload(data["structured"], mode),
                    payload=payload,
                )
            )
            if data.get("chunks"):
                details.append(
                    DetailView(
                        kind="retrieval",
                        title="Retrieval Evidence",
                        summary=_summarize_chunks(data.get("chunks", []), mode=mode),
                        payload={"mode": mode, "chunks": data.get("chunks", [])},
                    )
                )
        elif data.get("chunks"):
            details.append(
                DetailView(
                    kind="retrieval",
                    title="Retrieval Evidence",
                    summary=_summarize_chunks(data.get("chunks", []), mode=mode),
                    payload={"mode": mode, "chunks": data.get("chunks", [])},
                )
            )
        elif data:
            details.append(
                DetailView(
                    kind="structured",
                    title="Structured Data",
                    summary=_summarize_structured_payload(data, mode),
                    payload={"mode": mode, "structured": data},
                )
            )

    tool_calls = (result.get("tools") or {}).get("calls") or []
    if tool_calls:
        normalized_calls = [_normalize_tool_call_record(call) for call in tool_calls]
        details.append(
            DetailView(
                kind="tool_calls",
                title="Tool Calls",
                summary=_summarize_tool_calls(normalized_calls),
                payload={"calls": normalized_calls},
            )
        )

    metadata = {
        key: result[key]
        for key in ("patch", "source", "tier", "region", "freshness", "generation")
        if result.get(key) is not None
    }
    if metadata:
        details.append(
            DetailView(
                kind="metadata",
                title="Metadata",
                summary=_format_key_values(metadata),
                payload=metadata,
            )
        )

    error = None
    if result.get("error"):
        error = f"{result.get('error')}: {result.get('message', '')}".rstrip()
    return ResultView(answer_markdown=str(result.get("answer", "")), details=details, error=error)


def build_stream_detail(event: dict[str, Any]) -> DetailView | None:
    event_type = event.get("type")
    if event_type == "prefetch":
        mode = str(event.get("mode", "unknown"))
        summary = str(event.get("summary") or "").strip()
        summary_text = f"mode={mode}" + (f", {summary}" if summary else "")
        payload = {key: value for key, value in event.items() if key != "type"}
        return DetailView(kind="prefetch", title="Prefetch", summary=summary_text, payload=payload)
    if event_type == "tool_call":
        args = _normalize_tool_args(event.get("args"))
        parts = [f"tool={event.get('name', 'unknown')}"]
        if args:
            parts.append(_format_key_values(args))
        return DetailView(kind="tool_call", title="Tool Call", summary=", ".join(parts), payload=args)
    if event_type == "tool_result":
        output_payload = event.get("output")
        summary = _summarize_stream_output(output_payload)
        return DetailView(
            kind="tool_result",
            title="Tool Result",
            summary=summary,
            payload=output_payload,
        )
    return None


def build_tool_interaction_detail(
    call_event: dict[str, Any] | None,
    result_event: dict[str, Any] | None,
) -> DetailView | None:
    event = call_event or result_event or {}
    args = _extract_tool_args(call_event)
    if not args:
        args = _extract_tool_args(result_event)
    output_payload = (result_event or {}).get("output")
    if not args and isinstance(output_payload, dict):
        args = _normalize_tool_args(output_payload.get("query"))
    name = event.get("name", "unknown")
    if not name and not args and output_payload is None:
        return None
    round_number = event.get("round") or 0
    payload = {
        "id": event.get("id"),
        "round": round_number,
        "name": name,
        "args": args,
        "output": output_payload,
    }
    return DetailView(kind="tool", title=_format_tool_detail_title(str(name), args), summary="", payload=payload)


def normalize_answer_markdown(markdown: str) -> str:
    normalized_lines = []
    in_fence = False
    for line in markdown.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            normalized_lines.append(line)
            continue
        if in_fence:
            normalized_lines.append(line)
            continue
        normalized_lines.append(re.sub(r"^(#{1,6})([^\s#])", r"\1 \2", line))
    return "".join(normalized_lines)


def create_answer_markdown_parser() -> MarkdownIt:
    parser = MarkdownIt("gfm-like", {"breaks": True})

    def softbreaks_to_hardbreaks(state: Any) -> None:
        for token in state.tokens:
            for child in token.children or []:
                if child.type == "softbreak":
                    child.type = "hardbreak"

    parser.core.ruler.after("inline", "softbreaks_to_hardbreaks", softbreaks_to_hardbreaks)
    return parser


async def _iterate_stream_events(events):
    while True:
        event = await asyncio.to_thread(next, events, _STREAM_DONE)
        if event is _STREAM_DONE:
            break
        yield event


def _tool_event_key(event: dict[str, Any]) -> str:
    event_id = event.get("id")
    if event_id:
        return str(event_id)
    return f"{event.get('round') or 0}:{event.get('name', 'unknown')}"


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


def _parse_build_args(args: list[str]) -> tuple[str, str, str | None] | None:
    remaining, patch = _pop_patch(args)
    if len(remaining) < 2 or not _is_role(remaining[-1]):
        return None
    role = _normalize_role_token(remaining[-1])
    champion_parts = remaining[:-1]
    if not champion_parts:
        return None
    return " ".join(champion_parts), role, patch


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


def _parse_refresh_args(args: list[str]) -> tuple[str, str | None, int | None]:
    source = "all"
    mode = None
    limit = None
    index = 0
    if args and not args[0].startswith("--"):
        source = args[0]
        index = 1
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
    return source, mode, limit


def _print_startup(settings: Settings, output: TextIO) -> None:
    generation = "enabled" if settings.openai_api_key and settings.openai_model else "disabled"
    output.write("OPGG AI Agent TUI\n")
    output.write(f"data={Path(settings.sqlite_path)}\n")
    output.write(f"openai-compatible-generation={generation}\n")


def _startup_status_text(settings: Settings) -> str:
    generation = "generation=enabled" if settings.openai_api_key and settings.openai_model else "generation=disabled"
    return f"data={Path(settings.sqlite_path)} | {generation}"


def _print_result(result: dict[str, Any], output: TextIO) -> None:
    if "chunks" in result and "query" in result:
        _print_search_result(result, output)
        return
    if "answer" in result:
        _print_chat_result(result, output)
        return

    _print_section("TOOL RESULT", output)
    if result.get("error"):
        output.write(f"{result['error']}: {result.get('message', '')}\n")
    output.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    output.write("\n")


def _print_chat_result(result: dict[str, Any], output: TextIO) -> None:
    rag = result.get("rag") or {}
    data = result.get("data")
    if isinstance(data, dict) and data.get("structured"):
        _print_section("STRUCTURED DATA", output)
        if rag:
            output.write(f"mode: {rag.get('mode', 'unknown')}\n")
        _print_structured_data(data["structured"], output)
        _print_section("RETRIEVAL EVIDENCE", output)
        _print_chunks(data.get("chunks", []), output)
    elif isinstance(data, dict) and data.get("chunks"):
        _print_section("RETRIEVAL EVIDENCE", output)
        if rag:
            output.write(f"mode: {rag.get('mode', 'unknown')}\n")
        _print_chunks(data.get("chunks", []), output)
    else:
        _print_section("STRUCTURED DATA", output)
        if rag:
            output.write(f"mode: {rag.get('mode', 'unknown')}\n")
        if isinstance(data, dict):
            _print_structured_data(data, output)

    tool_calls = (result.get("tools") or {}).get("calls") or []
    if tool_calls:
        _print_section("TOOL CALLS", output)
        _print_tool_calls(tool_calls, output)

    _print_section("METADATA", output)
    _print_metadata(result, output)

    _print_section("ANSWER", output)
    output.write(f"{str(result['answer']).rstrip()}\n")
    if result.get("error"):
        output.write(f"{result['error']}: {result.get('message', '')}\n")


def _print_search_result(result: dict[str, Any], output: TextIO) -> None:
    _print_section("RETRIEVAL RESULTS", output)
    output.write(f"query: {result.get('query', '')}\n")
    filters = result.get("filters") or {}
    if filters:
        output.write(f"filters: {_format_key_values(filters)}\n")
    _print_chunks(result.get("chunks", []), output)


def _print_section(title: str, output: TextIO) -> None:
    output.write(f"{title}\n")


def _print_stream(events, question: str, output: TextIO) -> None:
    current_round = None
    answer_started = False
    line_open = False
    answer_formatter = PlainStreamBuffer()

    def write_answer_content(content: str) -> None:
        nonlocal answer_started, line_open
        if not content:
            return
        if not answer_started:
            if line_open:
                output.write("\n")
            answer_started = True
        output.write(content)
        line_open = not content.endswith("\n")
        output.flush()

    def flush_answer_pending() -> None:
        write_answer_content(answer_formatter.flush())

    for event in events:
        event_type = event.get("type")
        if event_type == "prefetch":
            flush_answer_pending()
            if line_open:
                output.write("\n")
                line_open = False
            _print_section("PREFETCH", output)
            output.write(f"mode: {event.get('mode', 'unknown')}\n")
            summary = event.get("summary")
            if summary:
                output.write(f"{str(summary).rstrip()}\n")
            continue
        if event_type in {"tool_call", "tool_result"}:
            flush_answer_pending()
            if line_open:
                output.write("\n")
                line_open = False
            round_number = event.get("round") or 0
            if round_number != current_round:
                current_round = round_number
                _print_section(f"REACT ROUND {round_number}", output)
            if event_type == "tool_call":
                output.write(f"TOOL  {event.get('name', 'unknown')}\n")
                args = _normalize_tool_args(event.get("args"))
                if args:
                    output.write(f"ARGS  {_format_key_values(args)}\n")
            else:
                output.write(f"OUT   {_summarize_stream_output(event.get('output'))}\n")
            output.flush()
            continue
        if event_type == "answer_start":
            if line_open:
                output.write("\n")
            answer_started = True
            line_open = False
            output.flush()
            continue
        if event_type == "answer_delta":
            content = _format_stream_answer_delta(str(event.get("content", "")), answer_formatter)
            write_answer_content(content)
            continue
        if event_type == "answer_end":
            flush_answer_pending()
            if line_open:
                output.write("\n")
                line_open = False
            output.flush()


def _summarize_stream_output(output_payload: Any) -> str:
    if isinstance(output_payload, dict):
        return _summarize_tool_output(output_payload)
    return "" if output_payload is None else str(output_payload)


def _format_stream_answer_delta(text: str, formatter: "PlainStreamBuffer | None" = None) -> str:
    if formatter is None:
        formatter = PlainStreamBuffer()
    return formatter.push(text)


class PlainStreamBuffer:
    def __init__(self) -> None:
        self._buffer = ""

    def push(self, text: str) -> str:
        self._buffer += text
        if self._buffer.replace("\r\n", "\n").replace("\r", "\n").endswith("\n\n"):
            return self.flush()
        return ""

    def flush(self) -> str:
        if not self._buffer:
            return ""
        rendered = self._buffer
        if not rendered.replace("\r\n", "\n").replace("\r", "\n").endswith("\n\n"):
            rendered += "\n\n"
        self._buffer = ""
        return rendered


def _print_metadata(result: dict[str, Any], output: TextIO) -> None:
    for key in ("patch", "source", "freshness"):
        value = result.get(key)
        if value:
            output.write(f"{key}: {value}\n")
    generation = result.get("generation")
    if generation:
        output.write(f"generation: {json.dumps(generation, ensure_ascii=False, sort_keys=True)}\n")


def _print_structured_data(data: dict[str, Any], output: TextIO) -> None:
    for key in ("champion", "champion_id"):
        if data.get(key):
            output.write(f"{key}: {data[key]}\n")
    if data.get("role_label") and data.get("role"):
        output.write(f"role: {data['role_label']} ({data['role']})\n")
    elif data.get("role"):
        output.write(f"role: {data['role']}\n")
    if data.get("opponent"):
        opponent = data["opponent"]
        opponent_id = data.get("opponent_id")
        output.write(f"opponent: {opponent} ({opponent_id})\n" if opponent_id else f"opponent: {opponent}\n")
    stats = data.get("stats") or {}
    if stats:
        output.write("stats:\n")
        for key, value in stats.items():
            metric_key, metric_value = _format_metric_value(key, value)
            output.write(f"  {metric_key}: {metric_value}\n")
    for index, build in enumerate(data.get("builds") or [], start=1):
        items = ", ".join(str(item) for item in build.get("items", []))
        suffix = _format_optional_rates(build)
        output.write(f"build #{index}: {items}{suffix}\n")
    for index, rune in enumerate(data.get("runes") or [], start=1):
        parts = [rune.get("primary"), rune.get("keystone"), rune.get("secondary")]
        suffix = _format_optional_rates(rune)
        output.write(f"runes #{index}: {' / '.join(str(part) for part in parts if part)}{suffix}\n")
    skills = data.get("skills")
    if skills:
        order = " > ".join(str(item) for item in skills.get("order", []))
        suffix = _format_optional_rates(skills)
        output.write(f"skills: {order}{suffix}\n")
    matchup = data.get("matchup")
    if matchup:
        output.write(f"matchup: {_format_key_values(_format_metric_value(key, value) for key, value in matchup.items())}\n")
    for index, matchup_entry in enumerate(data.get("matchups") or [], start=1):
        matchup_payload = matchup_entry.get("matchup") or {}
        if matchup_payload:
            output.write(
                f"matchup #{index}: "
                f"{_format_key_values(_format_metric_value(key, value) for key, value in matchup_payload.items())}\n"
            )
    champion_snapshot = data.get("champion_snapshot") or {}
    for index, build in enumerate(champion_snapshot.get("builds") or [], start=1):
        items = ", ".join(str(item) for item in build.get("items", []))
        suffix = _format_optional_rates(build)
        output.write(f"champion build #{index}: {items}{suffix}\n")
    opponent_snapshot = data.get("opponent_snapshot") or {}
    opponent_stats = opponent_snapshot.get("stats") or {}
    if opponent_stats:
        output.write("opponent stats:\n")
        for key, value in opponent_stats.items():
            metric_key, metric_value = _format_metric_value(key, value)
            output.write(f"  {metric_key}: {metric_value}\n")


def _print_chunks(chunks: list[dict[str, Any]], output: TextIO) -> None:
    if not chunks:
        output.write("no chunks\n")
        return
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {})
        retrieval = metadata.get("retrieval", "unknown")
        score = metadata.get("score")
        score_text = f" | score={float(score):.3f}" if score is not None else ""
        section = metadata.get("section")
        section_text = f" | section={section}" if section else ""
        output.write(f"[{index}] {chunk.get('id')} | retrieval={retrieval}{score_text}{section_text}\n")
        output.write(f"    text: {chunk.get('text', '')}\n")
        visible_metadata = {
            key: metadata[key]
            for key in ("champion", "champion_id", "role_label", "role", "opponent", "opponent_id", "patch", "source", "freshness")
            if metadata.get(key) is not None
        }
        if visible_metadata:
            output.write(f"    metadata: {_format_key_values(visible_metadata)}\n")


def _print_tool_calls(calls: list[dict[str, Any]], output: TextIO) -> None:
    for index, call in enumerate(calls, start=1):
        output.write(f"[{index}] {call.get('name', 'unknown')}\n")
        args = _normalize_tool_args(call.get("args"))
        if args:
            output.write(f"    args: {_format_key_values(args)}\n")
        output_payload = call.get("output")
        if isinstance(output_payload, dict):
            summary = _summarize_tool_output(output_payload)
            output.write(f"    output: {summary}\n")
        elif output_payload is not None:
            output.write(f"    output: {output_payload}\n")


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
    return f"{detail.title}: {detail.summary}" if detail.summary else detail.title


def _should_autoscroll(feed: VerticalScroll) -> bool:
    return feed.max_scroll_y == 0 or feed.is_vertical_scroll_end


def _scroll_end_if(feed: VerticalScroll, should_scroll: bool) -> None:
    if should_scroll:
        feed.scroll_end(animate=False, immediate=True)
        feed.app.call_after_refresh(feed.scroll_end, animate=False, immediate=True)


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


def _format_tool_detail_title(name: str, args: dict[str, Any]) -> str:
    clean_name = name if name and name != "None" else "unknown"
    label = _format_tool_arg_label(args)
    return f"Tool: {clean_name}({label})" if label else f"Tool: {clean_name}"


def _format_tool_arg_label(args: dict[str, Any]) -> str:
    if not args:
        return ""
    if "raw" in args and len(args) == 1:
        return str(args["raw"])
    preferred_keys = ("query", "champion", "opponent", "role", "patch")
    preferred_values = [args[key] for key in preferred_keys if args.get(key) is not None]
    if preferred_values:
        return ", ".join(str(value) for value in preferred_values)
    return _format_key_values(args)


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


def _summarize_tool_calls(calls: list[dict[str, Any]]) -> str:
    names = []
    for call in calls[:3]:
        name = str(call.get("name", "unknown"))
        args = _normalize_tool_args(call.get("args"))
        if args:
            name = f"{name}({_format_key_values(args)})"
        names.append(name)
    suffix = f", +{len(calls) - 3}" if len(calls) > 3 else ""
    return f"calls={len(calls)}, " + ", ".join(names) + suffix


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
