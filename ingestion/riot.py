from __future__ import annotations

import html
import re
from typing import Any

import httpx

from .models import Champion, ChampionAbility, ChampionDetail, Item
from retrieval.entity_aliases import EntityAlias


class DataDragonAdapter:
    base_url = "https://ddragon.leagueoflegends.com"

    @staticmethod
    def parse_versions(payload: list[str]) -> list[str]:
        return list(payload)

    @staticmethod
    def parse_champions(payload: dict[str, Any]) -> list[Champion]:
        patch = str(payload["version"])
        champions: list[Champion] = []
        for raw in payload.get("data", {}).values():
            champions.append(
                Champion(
                    id=str(raw["id"]),
                    key=str(raw["key"]),
                    name=str(raw["name"]),
                    title=str(raw.get("title", "")),
                    tags=list(raw.get("tags", [])),
                    blurb=str(raw.get("blurb", "")),
                    patch=patch,
                )
            )
        return sorted(champions, key=lambda champion: champion.id)

    @staticmethod
    def parse_champion_details(payload: dict[str, Any], locale: str = "zh_CN") -> list[ChampionDetail]:
        patch = str(payload["version"])
        details: list[ChampionDetail] = []
        for raw in payload.get("data", {}).values():
            spells = list(raw.get("spells", []))
            passive = raw.get("passive") or {}
            details.append(
                ChampionDetail(
                    id=str(raw["id"]),
                    key=str(raw["key"]),
                    name=str(raw["name"]),
                    title=str(raw.get("title", "")),
                    tags=list(raw.get("tags", [])),
                    blurb=_clean_text(raw.get("blurb", "")),
                    lore=_clean_text(raw.get("lore", "")),
                    ally_tips=[_clean_text(tip) for tip in raw.get("allytips", []) if str(tip).strip()],
                    enemy_tips=[_clean_text(tip) for tip in raw.get("enemytips", []) if str(tip).strip()],
                    passive=ChampionAbility(
                        key="P",
                        name=str(passive.get("name", "")),
                        description=_clean_text(passive.get("description", "")),
                    ),
                    abilities=[
                        ChampionAbility(
                            key=key,
                            name=str(spell.get("name", "")),
                            description=_clean_text(spell.get("description", "")),
                        )
                        for key, spell in zip(["Q", "W", "E", "R"], spells, strict=False)
                    ],
                    patch=patch,
                    locale=locale,
                )
            )
        return sorted(details, key=lambda detail: detail.id)

    @staticmethod
    def parse_items(payload: dict[str, Any], locale: str = "zh_CN") -> list[Item]:
        patch = str(payload["version"])
        items: list[Item] = []
        for item_id, raw in payload.get("data", {}).items():
            name = str(raw.get("name", "")).strip()
            if not name:
                continue
            gold = raw.get("gold") or {}
            items.append(
                Item(
                    id=str(item_id),
                    name=name,
                    description=_clean_text(raw.get("description", "")),
                    plaintext=_clean_text(raw.get("plaintext", "")),
                    gold_base=int(gold.get("base") or 0),
                    gold_total=int(gold.get("total") or 0),
                    gold_sell=int(gold.get("sell") or 0),
                    purchasable=bool(gold.get("purchasable", False)),
                    tags=[str(tag) for tag in raw.get("tags", [])],
                    maps={str(key): bool(value) for key, value in (raw.get("maps") or {}).items()},
                    from_items=[str(value) for value in raw.get("from", [])],
                    into_items=[str(value) for value in raw.get("into", [])],
                    patch=patch,
                    locale=locale,
                )
            )
        return sorted(items, key=lambda item: item.id)

    @staticmethod
    def build_champion_aliases(champions_by_locale: dict[str, list[Champion]]) -> list[EntityAlias]:
        aliases: list[EntityAlias] = []
        seen: set[tuple[str, str, str, str]] = set()
        for locale, champions in champions_by_locale.items():
            if locale != "zh_CN":
                continue
            for champion in champions:
                for alias in [champion.name, champion.title]:
                    normalized = alias.strip()
                    if not normalized or not _contains_cjk(normalized) or normalized == champion.id:
                        continue
                    key = ("champion", normalized, locale, "datadragon")
                    if key in seen:
                        continue
                    seen.add(key)
                    aliases.append(
                        EntityAlias(
                            entity_type="champion",
                            alias=normalized,
                            canonical_id=champion.id,
                            locale=locale,
                            source="datadragon",
                        )
                    )
        return aliases

    def fetch_versions(self) -> list[str]:
        response = httpx.get(f"{self.base_url}/api/versions.json", timeout=20)
        response.raise_for_status()
        return self.parse_versions(response.json())

    def fetch_champions(self, patch: str | None = None, locale: str = "en_US") -> list[Champion]:
        version = patch or self.fetch_versions()[0]
        url = f"{self.base_url}/cdn/{version}/data/{locale}/champion.json"
        response = httpx.get(url, timeout=20)
        response.raise_for_status()
        return self.parse_champions(response.json())

    def fetch_champion_details(self, patch: str | None = None, locale: str = "zh_CN") -> list[ChampionDetail]:
        version = patch or self.fetch_versions()[0]
        champions = self.fetch_champions(patch=version, locale=locale)
        details: list[ChampionDetail] = []
        for champion in champions:
            url = f"{self.base_url}/cdn/{version}/data/{locale}/champion/{champion.id}.json"
            response = httpx.get(url, timeout=20)
            response.raise_for_status()
            details.extend(self.parse_champion_details(response.json(), locale=locale))
        return sorted(details, key=lambda detail: detail.id)

    def fetch_items(self, patch: str | None = None, locale: str = "zh_CN") -> list[Item]:
        version = patch or self.fetch_versions()[0]
        url = f"{self.base_url}/cdn/{version}/data/{locale}/item.json"
        response = httpx.get(url, timeout=20)
        response.raise_for_status()
        return self.parse_items(response.json(), locale=locale)

    def fetch_champions_by_locale(self, locales: list[str] | tuple[str, ...], patch: str | None = None) -> dict[str, list[Champion]]:
        version = patch or self.fetch_versions()[0]
        return {locale: self.fetch_champions(patch=version, locale=locale) for locale in locales}


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)


def _clean_text(value: Any) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", text).strip()
