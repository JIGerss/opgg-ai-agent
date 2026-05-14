from __future__ import annotations

import re
from dataclasses import dataclass

from ingestion.models import normalize_role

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
CHAMPION_ALIASES = {
    "阿狸": "Ahri",
    "九尾妖狐": "Ahri",
    "暗裔剑魔": "Aatrox",
    "剑魔": "Aatrox",
    "厄斐琉斯": "Aphelios",
    "寒冰": "Ashe",
    "艾希": "Ashe",
    "青钢影": "Camille",
    "卡蜜尔": "Camille",
    "女警": "Caitlyn",
    "凯特琳": "Caitlyn",
    "诺手": "Darius",
    "德莱厄斯": "Darius",
    "伊泽瑞尔": "Ezreal",
    "ez": "Ezreal",
    "剑姬": "Fiora",
    "菲奥娜": "Fiora",
    "盖伦": "Garen",
    "德玛西亚之力": "Garen",
    "男枪": "Graves",
    "格雷福斯": "Graves",
    "皇子": "Jarvan IV",
    "嘉文": "Jarvan IV",
    "金克丝": "Jinx",
    "暴走萝莉": "Jinx",
    "卡莎": "Kai'Sa",
    "卡兹克": "Kha'Zix",
    "螳螂": "Kha'Zix",
    "盲僧": "Lee Sin",
    "李青": "Lee Sin",
    "日女": "Leona",
    "蕾欧娜": "Leona",
    "拉克丝": "Lux",
    "光辉": "Lux",
    "女枪": "Miss Fortune",
    "赏金": "Miss Fortune",
    "泰坦": "Nautilus",
    "诺提勒斯": "Nautilus",
    "发条": "Orianna",
    "奥莉安娜": "Orianna",
    "洛": "Rakan",
    "锐雯": "Riven",
    "猪妹": "Sejuani",
    "瑟庄妮": "Sejuani",
    "辛德拉": "Syndra",
    "锤石": "Thresh",
    "佛耶戈": "Viego",
    "亚索": "Yasuo",
    "永恩": "Yone",
    "劫": "Zed",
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


def parse_question(question: str) -> ParsedQuestion:
    lower = question.lower()
    role = _extract_role(question, lower)
    patch = _extract_patch(question)
    names = _extract_candidate_names(question)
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


def _extract_candidate_names(text: str) -> list[str]:
    names: list[str] = []
    for _start, _end, champion in _extract_alias_matches(text):
        if champion not in names:
            names.append(champion)
    for token in re.findall(r"\b[A-Z][A-Za-z']{2,}\b", text):
        normalized = token.strip()
        if normalized.lower() in STOP_WORDS or normalized.lower() in KNOWN_ROLES:
            continue
        if normalized not in names:
            names.append(normalized)
    return names


def _extract_alias_matches(text: str) -> list[tuple[int, int, str]]:
    lower = text.lower()
    matches: list[tuple[int, int, str]] = []
    for alias, champion in CHAMPION_ALIASES.items():
        haystack = lower if _is_ascii(alias) else text
        needle = alias.lower() if _is_ascii(alias) else alias
        start = haystack.find(needle)
        while start != -1:
            matches.append((start, start + len(alias), champion))
            start = haystack.find(needle, start + len(alias))
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    return matches


def _contains_any(text: str, terms: set[str]) -> bool:
    return any(term in text for term in terms)


def _is_ascii(value: str) -> bool:
    return value.isascii()
