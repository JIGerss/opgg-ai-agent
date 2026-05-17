from __future__ import annotations

import json
import re
import shlex
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from config import Settings
from ingestion.models import normalize_role
from mcp_server.tools import LolTools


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
    run_repl()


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
    output.write("answer:\n")
    output.write(f"{_format_markdown_for_terminal(str(result['answer']))}\n")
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
    output.write(f"=== {title} ===\n")


def _print_stream(events, question: str, output: TextIO) -> None:
    current_round = None
    answer_started = False
    line_open = False
    answer_formatter = _TerminalMarkdownStreamFormatter()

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
            output.write("══ PREFETCH ══\n")
            output.write(f"mode: {event.get('mode', 'unknown')}\n")
            summary = event.get("summary")
            if summary:
                output.write(f"{_format_markdown_for_terminal(str(summary))}\n")
            continue
        if event_type in {"tool_call", "tool_result"}:
            flush_answer_pending()
            if line_open:
                output.write("\n")
                line_open = False
            round_number = event.get("round") or 0
            if round_number != current_round:
                current_round = round_number
                output.write(f"══ REACT ROUND {round_number} ══\n")
            if event_type == "tool_call":
                output.write(f"TOOL  {event.get('name', 'unknown')}\n")
                args = event.get("args") or {}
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


def _format_stream_answer_delta(text: str, formatter: "_TerminalMarkdownStreamFormatter | None" = None) -> str:
    if formatter is None:
        formatter = _TerminalMarkdownStreamFormatter()
    return formatter.push_stream(text)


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
        args = call.get("args") or {}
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


def _format_markdown_for_terminal(text: str) -> str:
    formatter = _TerminalMarkdownStreamFormatter()
    return (formatter.push(text) + formatter.flush()).strip()


class _TerminalMarkdownStreamFormatter:
    def __init__(self) -> None:
        self._line_buffer = ""
        self._table_lines: list[str] = []

    def push(self, text: str) -> str:
        if not text:
            return ""
        self._line_buffer += text.replace("\r\n", "\n").replace("\r", "\n")
        rendered: list[str] = []
        while "\n" in self._line_buffer:
            line, self._line_buffer = self._line_buffer.split("\n", 1)
            rendered.append(self._format_complete_line(line))
        return "".join(rendered)

    def push_stream(self, text: str) -> str:
        if not text:
            return ""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        if "\n" not in normalized:
            return _strip_inline_markdown(normalized)
        return self.push(normalized)

    def flush(self) -> str:
        rendered = []
        if self._line_buffer:
            rendered.append(self._format_partial_line(self._line_buffer))
            self._line_buffer = ""
        rendered.append(self._flush_table(trailing_newline=False))
        return "".join(rendered)

    def _format_complete_line(self, line: str) -> str:
        if _is_markdown_table_line(line):
            self._table_lines.append(line)
            return ""
        rendered = self._flush_table(trailing_newline=True)
        rendered += f"{_format_markdown_line(line)}\n"
        return rendered

    def _format_partial_line(self, line: str) -> str:
        if _is_markdown_table_line(line):
            self._table_lines.append(line)
            return ""
        return self._flush_table(trailing_newline=True) + _format_markdown_line(line)

    def _flush_table(self, trailing_newline: bool) -> str:
        if not self._table_lines:
            return ""
        table_lines = self._table_lines
        self._table_lines = []
        rendered = _format_markdown_table(table_lines)
        if rendered and trailing_newline:
            return f"{rendered}\n"
        return rendered


def _format_markdown_line(line: str) -> str:
    stripped = line.strip()
    heading_match = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", stripped)
    if heading_match:
        level = len(heading_match.group(1))
        title = _strip_inline_markdown(heading_match.group(2).strip())
        if level == 1:
            return f"== {title} =="
        if level == 2:
            return f"-- {title} --"
        return title

    bullet_match = re.match(r"^(\s*)[-*+]\s+(.+)$", line)
    if bullet_match:
        return f"{bullet_match.group(1)}- {_strip_inline_markdown(bullet_match.group(2).strip())}"

    numbered_match = re.match(r"^(\s*)(\d+[.)])\s+(.+)$", line)
    if numbered_match:
        return (
            f"{numbered_match.group(1)}{numbered_match.group(2)} "
            f"{_strip_inline_markdown(numbered_match.group(3).strip())}"
        )

    return _strip_inline_markdown(line)


def _strip_inline_markdown(text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*\*(.*?)\*\*\*", r"\1", text)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", text)
    text = re.sub(r"(?<!_)_([^_\n]+)_(?!_)", r"\1", text)
    return text


def _is_markdown_table_line(line: str) -> bool:
    stripped = line.strip()
    return "|" in stripped and (stripped.startswith("|") or stripped.endswith("|"))


def _format_markdown_table(lines: list[str]) -> str:
    rows = [_split_markdown_table_row(line) for line in lines]
    separator_index = next((index for index, row in enumerate(rows) if _is_markdown_table_separator(row)), None)
    if separator_index is None:
        return "\n".join(_format_markdown_line(line) for line in lines)

    visible_rows = rows[:separator_index] + rows[separator_index + 1 :]
    if not visible_rows:
        return ""
    column_count = max(len(row) for row in visible_rows)
    normalized_rows = [
        [_strip_inline_markdown(cell) for cell in row] + [""] * (column_count - len(row)) for row in visible_rows
    ]
    widths = [
        max(_display_width(row[column]) for row in normalized_rows)
        for column in range(column_count)
    ]
    return "\n".join(
        "   ".join(_pad_display_width(cell, widths[index]) for index, cell in enumerate(row)).rstrip()
        for row in normalized_rows
    )


def _split_markdown_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_markdown_table_separator(row: list[str]) -> bool:
    return bool(row) and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in row)


def _display_width(text: str) -> int:
    width = 0
    for char in text:
        width += 2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
    return width


def _pad_display_width(text: str, width: int) -> str:
    return text + " " * max(width - _display_width(text), 0)


if __name__ == "__main__":
    main()
