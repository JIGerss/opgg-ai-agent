from __future__ import annotations

import ast
import asyncio
import json
import re
import threading
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

from .models import Build, ChampionSnapshot, ChampionStats, Matchup, RuneSet, SkillOrder, normalize_role


class OpggParseError(ValueError):
    pass


class OpggWebBlockedError(OpggParseError):
    pass


class OpggSnapshotAdapter(Protocol):
    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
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
        if _is_cloudfront_waf_challenge(response):
            action = response.headers.get("x-amzn-waf-action", "challenge")
            raise OpggWebBlockedError(
                f"OP.GG web fetch blocked by CloudFront WAF ({action}); status={response.status_code}; url={url}"
            )
        response.raise_for_status()
        return self.parse_champion_page(response.text)


class OpggFallbackAdapter:
    def __init__(self, primary: OpggSnapshotAdapter, fallback: OpggSnapshotAdapter) -> None:
        self.primary = primary
        self.fallback = fallback

    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        try:
            return self.primary.fetch_champion_snapshot(champion, role)
        except (OpggWebBlockedError, OpggParseError) as primary_error:
            try:
                return self.fallback.fetch_champion_snapshot(champion, role)
            except Exception as fallback_error:  # noqa: BLE001 - preserve both source failures for refresh status.
                raise OpggParseError(f"{primary_error}; MCP fallback failed: {fallback_error}") from fallback_error


class OpggMcpAdapter:
    DEFAULT_URL = "https://mcp-api.op.gg/mcp"
    DEFAULT_FIELDS = [
        "champion",
        "position",
        "data.summary.average_stats.{win_rate,pick_rate,ban_rate,play}",
        "data.core_items.{ids_names[],pick_rate,play,win}",
        "data.boots.{ids_names[],pick_rate,play,win}",
        "data.runes.{primary_page_name,secondary_page_name,primary_rune_names[],secondary_rune_names[],pick_rate,play,win}",
        "data.skills.{order[],pick_rate,play,win}",
        "data.skill_masteries.builds[].{order[],pick_rate,play,win}",
        "data.strong_counters[].{champion_name,play,win,win_rate}",
        "data.weak_counters[].{champion_name,play,win,win_rate}",
        "data.trends.win.{created_at,version,rate}",
    ]

    def __init__(
        self,
        url: str = DEFAULT_URL,
        lang: str = "zh_CN",
        game_mode: str = "ranked",
        timeout: int = 30,
    ) -> None:
        self.url = url
        self.lang = lang
        self.game_mode = game_mode
        self.timeout = timeout

    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        text = _run_async(
            self._call_champion_analysis(
                champion=_mcp_champion_name(champion),
                position=_mcp_position(role),
            )
        )
        return self.from_analysis_text(text, champion=champion, role=role)

    async def _call_champion_analysis(self, champion: str, position: str) -> str:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(self.url, timeout=self.timeout) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(
                    "lol_get_champion_analysis",
                    {
                        "game_mode": self.game_mode,
                        "champion": champion,
                        "position": position,
                        "lang": self.lang,
                        "desired_output_fields": self.DEFAULT_FIELDS,
                    },
                )
        if getattr(result, "isError", False):
            raise OpggParseError(_mcp_result_text(result) or "OP.GG MCP returned an error")
        text = _mcp_result_text(result)
        if not text:
            raise OpggParseError("OP.GG MCP returned an empty response")
        return text

    @staticmethod
    def from_analysis_text(text: str, champion: str, role: str) -> ChampionSnapshot:
        parsed = _parse_mcp_analysis_text(text)
        data = parsed.get("data") or {}
        summary = data.get("summary") or {}
        average_stats = summary.get("average_stats") or {}
        trends = data.get("trends") or {}
        trend_win = trends.get("win") or {}

        fetched_at = _parse_datetime(trend_win.get("created_at"))
        patch = str(trend_win.get("version") or "unknown")
        stats = None
        if average_stats:
            stats = ChampionStats(
                win_rate=_as_rate(average_stats.get("win_rate")),
                pick_rate=_as_rate(average_stats.get("pick_rate")),
                ban_rate=_as_rate(average_stats.get("ban_rate")),
                games=_as_int(average_stats.get("play")),
            )

        core_items = data.get("core_items") or {}
        boots = data.get("boots") or {}
        build_items = [*_as_str_list(core_items.get("ids_names")), *_as_str_list(boots.get("ids_names"))]
        builds = []
        if build_items:
            builds.append(
                Build(
                    items=build_items,
                    win_rate=_win_rate(core_items),
                    pick_rate=_as_rate(core_items.get("pick_rate")),
                )
            )

        rune = data.get("runes") or {}
        primary_runes = _as_str_list(rune.get("primary_rune_names"))
        runes = []
        if rune:
            runes.append(
                RuneSet(
                    primary=str(rune.get("primary_page_name") or ""),
                    keystone=primary_runes[0] if primary_runes else "",
                    secondary=str(rune.get("secondary_page_name") or ""),
                    win_rate=_win_rate(rune),
                    pick_rate=_as_rate(rune.get("pick_rate")),
                )
            )

        skills_data = data.get("skills") or {}
        skills = None
        if skills_data:
            skills = SkillOrder(
                order=_as_str_list(skills_data.get("order")),
                win_rate=_win_rate(skills_data),
                pick_rate=_as_rate(skills_data.get("pick_rate")),
            )

        matchups = [
            *_counter_matchups(data.get("strong_counters"), invert=True),
            *_counter_matchups(data.get("weak_counters"), invert=False),
        ]

        return ChampionSnapshot(
            patch=patch,
            region="global",
            tier="emerald_plus",
            champion=champion,
            role=normalize_role(role) or role,
            fetched_at=fetched_at,
            stats=stats,
            builds=builds,
            runes=runes,
            skills=skills,
            matchups=matchups,
            source="opgg-mcp",
        )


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


def _is_cloudfront_waf_challenge(response: httpx.Response) -> bool:
    action = response.headers.get("x-amzn-waf-action", "").lower()
    server = response.headers.get("server", "").lower()
    return bool(action) or (response.status_code == 202 and "cloudfront" in server and not response.content)


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: dict[str, Any] = {}

    def runner() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            result["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result["value"]


def _mcp_result_text(result: Any) -> str:
    parts: list[str] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            parts.append(str(text))
    return "\n".join(parts).strip()


def _mcp_champion_name(champion: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", champion.upper()).strip("_")


def _mcp_position(role: str) -> str:
    normalized = normalize_role(role) or role
    return "adc" if normalized == "bot" else normalized


def _parse_mcp_analysis_text(text: str) -> dict[str, Any]:
    schemas: dict[str, list[str]] = {}
    for match in re.finditer(r"^class\s+(\w+):\s+([^\n]+)$", text, re.MULTILINE):
        schemas[match.group(1)] = [field.strip() for field in match.group(2).split(",") if field.strip()]

    expression_match = re.search(r"(LolGetChampionAnalysis\(.*\))\s*$", text.strip(), re.DOTALL)
    if not expression_match:
        raise OpggParseError("OP.GG MCP response did not include LolGetChampionAnalysis payload")

    node = ast.parse(expression_match.group(1), mode="eval").body
    materialized = _materialize_mcp_node(node, schemas)
    if not isinstance(materialized, dict) or "data" not in materialized:
        raise OpggParseError("OP.GG MCP response payload has an unexpected shape")
    return materialized


def _materialize_mcp_node(node: ast.AST, schemas: dict[str, list[str]]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List | ast.Tuple):
        return [_materialize_mcp_node(item, schemas) for item in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        args = [_materialize_mcp_node(arg, schemas) for arg in node.args]
        fields = schemas.get(name)
        if fields:
            payload = {field: args[index] for index, field in enumerate(fields) if index < len(args)}
            payload["__type"] = name
            return payload
        return {"__type": name, "args": args}
    raise OpggParseError("OP.GG MCP response contains unsupported syntax")


def _as_rate(value: Any) -> float:
    return float(value or 0)


def _as_int(value: Any) -> int:
    return int(value or 0)


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    return []


def _win_rate(payload: dict[str, Any]) -> float:
    play = _as_int(payload.get("play"))
    win = _as_int(payload.get("win"))
    if play > 0 and win > 0:
        return win / play
    return _as_rate(payload.get("win_rate") or payload.get("rate"))


def _counter_matchups(value: Any, invert: bool) -> list[Matchup]:
    counters = value if isinstance(value, list) else []
    matchups: list[Matchup] = []
    for counter in counters:
        if not isinstance(counter, dict):
            continue
        raw_rate = _as_rate(counter.get("win_rate"))
        matchups.append(
            Matchup(
                opponent=str(counter.get("champion_name") or ""),
                win_rate=(1 - raw_rate) if invert and raw_rate else raw_rate,
                games=_as_int(counter.get("play")),
            )
        )
    return matchups
