from __future__ import annotations

from typing import Any

import httpx

from .models import Champion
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

    def fetch_champions_by_locale(self, locales: list[str] | tuple[str, ...], patch: str | None = None) -> dict[str, list[Champion]]:
        version = patch or self.fetch_versions()[0]
        return {locale: self.fetch_champions(patch=version, locale=locale) for locale in locales}


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)
