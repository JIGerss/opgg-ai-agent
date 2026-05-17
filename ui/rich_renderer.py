from __future__ import annotations

import io
import re
import sys
from typing import Any, TextIO

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def make_console(output: TextIO, *, width: int = 100) -> Console:
    if output in {sys.stdout, sys.stderr} and hasattr(output, "reconfigure"):
        try:
            output.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    force_terminal = None if output in {sys.stdout, sys.stderr} else False
    color_system = "auto" if force_terminal is None else None
    return Console(
        file=output,
        force_terminal=force_terminal,
        color_system=color_system,
        width=width,
        highlight=False,
        markup=False,
    )


def render_markdown_to_text(markdown: str, *, width: int = 100) -> str:
    output = io.StringIO()
    console = make_console(output, width=width)
    console.print(Markdown(normalize_markdown_for_rich(markdown)))
    return output.getvalue().strip()


def normalize_markdown_for_rich(markdown: str) -> str:
    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"(?m)^(#{1,6})(?!#)\s*([^|\n#][^|\n]*?)\|", r"\1 \2\n|", normalized)
    normalized = re.sub(r"(?m)^(#{1,6})(?!#)(?=\S)", r"\1 ", normalized)
    normalized = re.sub(r"\|\s+\|", "|\n|", normalized)
    return normalized


class RichMarkdownStreamBuffer:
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
        rendered = render_markdown_to_text(self._buffer)
        self._buffer = ""
        if rendered:
            rendered = rendered.rstrip() + "\n\n"
        return rendered


class RichTuiRenderer:
    def __init__(self, output: TextIO) -> None:
        self.console = make_console(output)

    def print_section(self, title: str) -> None:
        self.console.print(Text(title, style="bold cyan"))

    def print_markdown(self, markdown: str) -> None:
        self.console.print(Markdown(normalize_markdown_for_rich(markdown)))

    def print_text(self, text: str, *, end: str = "\n") -> None:
        self.console.print(Text.from_ansi(text), end=end)

    def print_error(self, title: str, message: str = "") -> None:
        body = message if message else title
        self.console.print(Panel(body, title=title, border_style="red", box=box.ROUNDED))

    def print_key_values(self, title: str, values: dict[str, Any]) -> None:
        table = Table(title=title, box=box.SIMPLE_HEAVY, show_header=False, expand=False)
        table.add_column("Key", style="cyan", no_wrap=True)
        table.add_column("Value")
        for key, value in values.items():
            table.add_row(str(key), str(value))
        self.console.print(table)

    def print_rows(self, title: str, columns: list[str], rows: list[list[Any]]) -> None:
        table = Table(title=title, box=box.SIMPLE_HEAVY, show_lines=False, expand=False)
        for column in columns:
            table.add_column(column)
        for row in rows:
            table.add_row(*(str(cell) for cell in row))
        self.console.print(table)
