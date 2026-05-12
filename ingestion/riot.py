from __future__ import annotations

from typing import Any

import httpx

from .models import Champion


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
