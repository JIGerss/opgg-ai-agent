from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

import httpx

from .models import Build, ChampionSnapshot, ChampionStats, Matchup, RuneSet, SkillOrder, normalize_role


class OpggParseError(ValueError):
    pass


class OpggAdapter:
    def __init__(self, url_template: str = "https://www.op.gg/champions/{champion}/build/{role}") -> None:
        self.url_template = url_template

    @staticmethod
    def parse_champion_page(html: str) -> ChampionSnapshot:
        payload = _extract_next_data(html)
        data = _find_snapshot_payload(payload)
        if not data:
            raise OpggParseError("Could not find champion snapshot payload in OP.GG page")

        fetched_at = _parse_datetime(data.get("fetched_at"))
        stats = data.get("stats") or {}
        skills = data.get("skills")
        return ChampionSnapshot(
            patch=str(data["patch"]),
            region=str(data.get("region", "global")),
            tier=str(data.get("tier", "emerald_plus")),
            champion=str(data["champion"]),
            role=normalize_role(str(data["role"])) or str(data["role"]),
            fetched_at=fetched_at,
            stats=ChampionStats(
                win_rate=float(stats["win_rate"]),
                pick_rate=float(stats["pick_rate"]),
                ban_rate=float(stats["ban_rate"]),
                games=int(stats["games"]),
            )
            if stats
            else None,
            builds=[
                Build(items=list(build.get("items", [])), win_rate=float(build["win_rate"]), pick_rate=float(build["pick_rate"]))
                for build in data.get("builds", [])
            ],
            runes=[
                RuneSet(
                    primary=str(rune["primary"]),
                    keystone=str(rune["keystone"]),
                    secondary=str(rune["secondary"]),
                    win_rate=float(rune["win_rate"]),
                    pick_rate=float(rune["pick_rate"]),
                )
                for rune in data.get("runes", [])
            ],
            skills=SkillOrder(order=list(skills["order"]), win_rate=float(skills["win_rate"]), pick_rate=float(skills["pick_rate"]))
            if skills
            else None,
            matchups=[
                Matchup(opponent=str(matchup["opponent"]), win_rate=float(matchup["win_rate"]), games=int(matchup["games"]))
                for matchup in data.get("matchups", [])
            ],
        )

    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        url = self.url_template.format(champion=champion.lower().replace(" ", "-"), role=normalize_role(role) or role)
        response = httpx.get(url, timeout=30, headers={"User-Agent": "opgg-ai-agent/0.1"})
        response.raise_for_status()
        return self.parse_champion_page(response.text)


def _extract_next_data(html: str) -> dict[str, Any]:
    match = re.search(r'<script[^>]+id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>', html, re.DOTALL | re.IGNORECASE)
    if not match:
        raise OpggParseError("Missing __NEXT_DATA__ JSON script")
    return json.loads(match.group(1))


def _find_snapshot_payload(node: Any) -> dict[str, Any] | None:
    if isinstance(node, dict):
        if {"patch", "champion", "role", "stats"}.issubset(node):
            return node
        for value in node.values():
            found = _find_snapshot_payload(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_snapshot_payload(value)
            if found:
                return found
    return None


def _parse_datetime(value: Any) -> datetime:
    if not value:
        return datetime.now(UTC)
    text = str(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)
