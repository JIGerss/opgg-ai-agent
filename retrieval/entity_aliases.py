from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

from ingestion.models import Champion


DEFAULT_CHAMPION_ALIAS_OVERLAY = {
    "阿狸": "Ahri",
    "九尾妖狐": "Ahri",
    "安妮": "Annie",
    "黑暗之女": "Annie",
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
    "皎月": "Diana",
    "黛安娜": "Diana",
    "皎月女神": "Diana",
    "伊泽瑞尔": "Ezreal",
    "ez": "Ezreal",
    "剑姬": "Fiora",
    "菲奥娜": "Fiora",
    "盖伦": "Garen",
    "德玛西亚之力": "Garen",
    "男枪": "Graves",
    "格雷福斯": "Graves",
    "皇子": "JarvanIV",
    "嘉文": "JarvanIV",
    "金克丝": "Jinx",
    "暴走萝莉": "Jinx",
    "卡莎": "Kaisa",
    "卡兹克": "Khazix",
    "螳螂": "Khazix",
    "盲僧": "LeeSin",
    "李青": "LeeSin",
    "日女": "Leona",
    "蕾欧娜": "Leona",
    "拉克丝": "Lux",
    "光辉": "Lux",
    "女枪": "MissFortune",
    "赏金": "MissFortune",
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


@dataclass(frozen=True)
class EntityAlias:
    entity_type: str
    alias: str
    canonical_id: str
    locale: str
    source: str


@dataclass(frozen=True)
class ChampionAliasResolver:
    aliases: dict[str, str]

    @classmethod
    def from_champions_by_locale(
        cls,
        champions_by_locale: Mapping[str, list[Champion]],
        overlay: Mapping[str, str] | None = None,
    ) -> "ChampionAliasResolver":
        aliases: dict[str, str] = {}
        canonical_ids = {champion.id for champions in champions_by_locale.values() for champion in champions}
        for champions in champions_by_locale.values():
            for champion in champions:
                _add_chinese_alias(aliases, champion.name, champion.id)
                _add_chinese_alias(aliases, champion.title, champion.id)
        for alias, champion_id in (overlay or {}).items():
            if _contains_cjk(alias) and (champion_id in canonical_ids or not canonical_ids):
                _add_alias(aliases, alias, champion_id)
        return cls(aliases=aliases)

    @classmethod
    def from_overlay(cls, overlay: Mapping[str, str]) -> "ChampionAliasResolver":
        aliases: dict[str, str] = {}
        for alias, champion_id in overlay.items():
            _add_chinese_alias(aliases, alias, champion_id)
        return cls(aliases=aliases)

    def resolve(self, alias: str) -> str | None:
        return self.aliases.get(_normalize_alias(alias))

    def find_champions(self, text: str) -> list[str]:
        matches: list[tuple[int, int, str]] = []
        normalized_text = _normalize_alias(text)
        for normalized_alias, champion_id in self.aliases.items():
            if not normalized_alias:
                continue
            if _contains_cjk(normalized_alias):
                start = normalized_text.find(normalized_alias)
                while start != -1:
                    matches.append((start, start + len(normalized_alias), champion_id))
                    start = normalized_text.find(normalized_alias, start + len(normalized_alias))
            else:
                pattern = rf"(?<![a-z0-9]){re.escape(normalized_alias)}(?![a-z0-9])"
                for match in re.finditer(pattern, normalized_text):
                    matches.append((match.start(), match.end(), champion_id))
        matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        found: list[str] = []
        occupied: list[tuple[int, int]] = []
        for start, end, champion_id in matches:
            if any(start < used_end and end > used_start for used_start, used_end in occupied):
                continue
            occupied.append((start, end))
            if champion_id not in found:
                found.append(champion_id)
        return found

    def display_name(self, canonical_id: str) -> str | None:
        aliases = [alias for alias, target in self.aliases.items() if target == canonical_id and _contains_cjk(alias)]
        if not aliases:
            return None
        return min(aliases, key=len)


def default_champion_alias_resolver() -> ChampionAliasResolver:
    return ChampionAliasResolver.from_overlay(DEFAULT_CHAMPION_ALIAS_OVERLAY)


def _add_alias(aliases: dict[str, str], alias: str, champion_id: str) -> None:
    normalized = _normalize_alias(alias)
    if normalized:
        aliases[normalized] = champion_id


def _add_chinese_alias(aliases: dict[str, str], alias: str, champion_id: str) -> None:
    if _contains_cjk(alias):
        _add_alias(aliases, alias, champion_id)


def _normalize_alias(value: str) -> str:
    return re.sub(r"[\s_\-'.]+", "", value.casefold())


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)
