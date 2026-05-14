from __future__ import annotations

import re
from dataclasses import dataclass

from ingestion.models import normalize_role
from retrieval.entity_aliases import ChampionAliasResolver, default_champion_alias_resolver

KNOWN_ROLES = {"top", "jungle", "mid", "bot", "adc", "support"}
ROLE_ALIASES = {
    "上单": "top",
    "上路": "top",
    "打野": "jungle",
    "野区": "jungle",
    "中单": "mid",
    "中路": "mid",
    "下路": "bot",
    "射手": "bot",
    "辅助": "support",
    "辅佐": "support",
}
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
BUILD_TERMS = {"build", "出装", "装备", "推荐", "出什么", "怎么出", "买什么"}
MATCHUP_TERMS = {"matchup", "versus", "vs", "对线", "打"}
TOP_LIST_TERMS = {"哪些", "strong", "强势", "top champions", "tier", "排行", "推荐英雄"}


@dataclass(frozen=True)
class ParsedQuestion:
    champion: str | None = None
    opponent: str | None = None
    role: str | None = None
    patch: str | None = None
    wants_build: bool = False
    wants_matchup: bool = False
    wants_top_list: bool = False


def parse_question(question: str, resolver: ChampionAliasResolver | None = None) -> ParsedQuestion:
    lower = question.lower()
    role = _extract_role(question, lower)
    patch = _extract_patch(question)
    names = _extract_candidate_names(question, resolver or default_champion_alias_resolver())
    champion = names[0] if names else None
    opponent = names[1] if len(names) > 1 else None
    return ParsedQuestion(
        champion=champion,
        opponent=opponent,
        role=role,
        patch=patch,
        wants_build=_contains_any(lower, BUILD_TERMS),
        wants_matchup=(_contains_any(lower, MATCHUP_TERMS) and opponent is not None) or "对线" in question or opponent is not None,
        wants_top_list=_contains_any(lower, TOP_LIST_TERMS),
    )


def _extract_role(text: str, lower: str) -> str | None:
    for alias, role in ROLE_ALIASES.items():
        if alias in text:
            return role
    for token in KNOWN_ROLES:
        if re.search(rf"\b{token}\b", lower):
            return normalize_role(token)
    return None


def _extract_patch(text: str) -> str | None:
    match = re.search(r"\b\d{1,2}\.\d{1,2}(?:\.\d+)?\b", text)
    return match.group(0) if match else None


def _extract_candidate_names(text: str, resolver: ChampionAliasResolver) -> list[str]:
    names: list[str] = resolver.find_champions(text)
    for token in re.findall(r"\b[A-Z][A-Za-z']{2,}\b", text):
        normalized = token.strip()
        if normalized.lower() in STOP_WORDS or normalized.lower() in KNOWN_ROLES:
            continue
        if normalized not in names:
            names.append(normalized)
    return names


def _contains_any(text: str, terms: set[str]) -> bool:
    return any(term in text for term in terms)
