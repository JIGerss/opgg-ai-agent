from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any


def utc_now() -> datetime:
    return datetime.now(UTC)


def normalize_role(role: str | None) -> str | None:
    if role is None:
        return None
    mapping = {
        "middle": "mid",
        "midlane": "mid",
        "jungle": "jungle",
        "jg": "jungle",
        "adc": "bot",
        "bottom": "bot",
        "botlane": "bot",
        "support": "support",
        "sup": "support",
        "top": "top",
    }
    key = role.strip().lower()
    return mapping.get(key, key)


def normalize_champion(name: str) -> str:
    return " ".join(part.capitalize() for part in name.replace("_", " ").split())


@dataclass(frozen=True)
class Champion:
    id: str
    key: str
    name: str
    title: str
    tags: list[str]
    blurb: str
    patch: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChampionStats:
    win_rate: float
    pick_rate: float
    ban_rate: float
    games: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Build:
    items: list[str]
    win_rate: float
    pick_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuneSet:
    primary: str
    keystone: str
    secondary: str
    win_rate: float
    pick_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SkillOrder:
    order: list[str]
    win_rate: float
    pick_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Matchup:
    opponent: str
    win_rate: float
    games: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChampionSnapshot:
    patch: str
    region: str
    tier: str
    champion: str
    role: str
    fetched_at: datetime = field(default_factory=utc_now)
    stats: ChampionStats | None = None
    builds: list[Build] = field(default_factory=list)
    runes: list[RuneSet] = field(default_factory=list)
    skills: SkillOrder | None = None
    matchups: list[Matchup] = field(default_factory=list)
    source: str = "opgg"

    def freshness(self) -> str:
        return self.fetched_at.astimezone(UTC).isoformat()


@dataclass(frozen=True)
class DocumentChunk:
    id: str
    text: str
    metadata: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text, "metadata": dict(self.metadata)}
