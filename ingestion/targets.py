from __future__ import annotations

from collections.abc import Iterable

from config import Settings
from ingestion.models import Champion, normalize_role


POPULAR_TARGETS: list[tuple[str, str]] = [
    ("Ahri", "mid"),
    ("Aatrox", "top"),
    ("Jinx", "bot"),
    ("Lee Sin", "jungle"),
    ("Thresh", "support"),
    ("Yasuo", "mid"),
    ("Kai'Sa", "bot"),
    ("Ezreal", "bot"),
    ("Lux", "support"),
    ("Darius", "top"),
    ("Garen", "top"),
    ("Graves", "jungle"),
    ("Viego", "jungle"),
    ("Yone", "mid"),
    ("Caitlyn", "bot"),
    ("Leona", "support"),
    ("Fiora", "top"),
    ("Kha'Zix", "jungle"),
    ("Zed", "mid"),
    ("Ashe", "bot"),
    ("Nautilus", "support"),
    ("Riven", "top"),
    ("Jarvan IV", "jungle"),
    ("Orianna", "mid"),
    ("Miss Fortune", "bot"),
    ("Rakan", "support"),
    ("Camille", "top"),
    ("Sejuani", "jungle"),
    ("Syndra", "mid"),
    ("Aphelios", "bot"),
]

ROLES = ["top", "jungle", "mid", "bot", "support"]


def resolve_opgg_targets(
    settings: Settings,
    mode: str | None = None,
    limit: int | None = None,
    champions: Iterable[Champion] | None = None,
) -> list[tuple[str, str]]:
    selected_mode = (mode or settings.opgg_refresh_mode or "manual").lower()
    max_targets = limit if limit is not None else settings.opgg_max_targets
    if max_targets <= 0:
        return []

    if selected_mode == "manual":
        targets = settings.opgg_champion_roles or []
    elif selected_mode in {"popular", "conservative"}:
        targets = POPULAR_TARGETS
    elif selected_mode == "all":
        targets = _all_targets(champions or [])
    else:
        raise ValueError("OP.GG refresh mode must be one of: manual, popular, all")

    return _dedupe([(champion, normalize_role(role) or role) for champion, role in targets])[:max_targets]


def _all_targets(champions: Iterable[Champion]) -> list[tuple[str, str]]:
    return [(champion.name, role) for champion in champions for role in ROLES]


def _dedupe(targets: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen = set()
    deduped: list[tuple[str, str]] = []
    for champion, role in targets:
        key = (champion.lower(), role)
        if key in seen:
            continue
        seen.add(key)
        deduped.append((champion, role))
    return deduped
