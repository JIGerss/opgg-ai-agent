from __future__ import annotations

import re
from dataclasses import dataclass

from ingestion.models import normalize_role

KNOWN_ROLES = {"top", "jungle", "mid", "bot", "adc", "support"}
STOP_WORDS = {
    "global",
    "emerald",
    "plus",
    "current",
    "version",
    "patch",
    "win",
    "rate",
    "build",
    "runes",
    "skills",
    "matchup",
}


@dataclass(frozen=True)
class ParsedQuestion:
    champion: str | None = None
    opponent: str | None = None
    role: str | None = None
    patch: str | None = None
    wants_build: bool = False
    wants_matchup: bool = False
    wants_top_list: bool = False


def parse_question(question: str) -> ParsedQuestion:
    lower = question.lower()
    role = _extract_role(lower)
    patch = _extract_patch(question)
    names = _extract_candidate_names(question)
    champion = names[0] if names else None
    opponent = names[1] if len(names) > 1 else None
    return ParsedQuestion(
        champion=champion,
        opponent=opponent,
        role=role,
        patch=patch,
        wants_build=any(word in lower for word in ["build", "出装", "推荐"]),
        wants_matchup=any(word in lower for word in ["matchup", "versus", "vs", "对线", "打"]) or opponent is not None,
        wants_top_list=any(word in lower for word in ["哪些", "strong", "强势", "top champions", "tier"]),
    )


def _extract_role(lower: str) -> str | None:
    for token in KNOWN_ROLES:
        if re.search(rf"\b{token}\b", lower):
            return normalize_role(token)
    return None


def _extract_patch(text: str) -> str | None:
    match = re.search(r"\b\d{1,2}\.\d{1,2}(?:\.\d+)?\b", text)
    return match.group(0) if match else None


def _extract_candidate_names(text: str) -> list[str]:
    names: list[str] = []
    for token in re.findall(r"\b[A-Z][A-Za-z']{2,}\b", text):
        normalized = token.strip()
        if normalized.lower() in STOP_WORDS or normalized.lower() in KNOWN_ROLES:
            continue
        if normalized not in names:
            names.append(normalized)
    return names
