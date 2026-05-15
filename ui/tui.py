from __future__ import annotations

import json
import re
import shlex
import sys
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
    _print_section("RAG CONTEXT", output)
    rag = result.get("rag") or {}
    if rag:
        output.write(f"mode: {rag.get('mode', 'unknown')}\n")
    data = result.get("data")
    if data is not None:
        _print_chunk_summary(data, output)
        output.write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))
        output.write("\n")

    _print_section("METADATA", output)
    _print_metadata(result, output)

    _print_section("LLM OUTPUT", output)
    output.write("answer:\n")
    output.write(f"{result['answer']}\n")
    if result.get("error"):
        output.write(f"{result['error']}: {result.get('message', '')}\n")


def _print_search_result(result: dict[str, Any], output: TextIO) -> None:
    _print_section("RAG SEARCH RESULTS", output)
    output.write(f"query: {result.get('query', '')}\n")
    filters = result.get("filters") or {}
    output.write(f"filters: {json.dumps(filters, ensure_ascii=False, sort_keys=True)}\n")
    _print_chunk_summary(result, output)

    _print_section("RAG CHUNKS JSON", output)
    output.write(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    output.write("\n")


def _print_section(title: str, output: TextIO) -> None:
    output.write(f"=== {title} ===\n")


def _print_metadata(result: dict[str, Any], output: TextIO) -> None:
    for key in ("patch", "source", "freshness"):
        value = result.get(key)
        if value:
            output.write(f"{key}: {value}\n")
    generation = result.get("generation")
    if generation:
        output.write(f"generation: {json.dumps(generation, ensure_ascii=False, sort_keys=True)}\n")


def _print_chunk_summary(data: dict[str, Any], output: TextIO) -> None:
    for chunk in data.get("chunks", []):
        metadata = chunk.get("metadata", {})
        retrieval = metadata.get("retrieval")
        score = metadata.get("score")
        if retrieval is None or score is None:
            continue
        section = metadata.get("section")
        section_text = f" | section={section}" if section else ""
        output.write(f"{chunk.get('id')} | retrieval={retrieval} | score={float(score):.3f}{section_text}\n")


if __name__ == "__main__":
    main()
