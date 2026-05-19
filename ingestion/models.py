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


ROLE_LABELS = {
    "top": "上单",
    "jungle": "打野",
    "mid": "中单",
    "bot": "下路",
    "support": "辅助",
}


def role_label(role: str | None) -> str | None:
    normalized = normalize_role(role)
    if normalized is None:
        return None
    return ROLE_LABELS.get(normalized, role)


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
class ChampionAbility:
    key: str
    name: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChampionDetail:
    id: str
    key: str
    name: str
    title: str
    tags: list[str]
    blurb: str
    lore: str
    ally_tips: list[str]
    enemy_tips: list[str]
    passive: ChampionAbility
    abilities: list[ChampionAbility]
    patch: str
    locale: str = "zh_CN"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    description: str
    plaintext: str
    gold_base: int
    gold_total: int
    gold_sell: int
    purchasable: bool
    tags: list[str]
    maps: dict[str, bool]
    from_items: list[str]
    into_items: list[str]
    patch: str
    locale: str = "zh_CN"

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
    opponent_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data["opponent_id"] is None:
            data.pop("opponent_id")
        return data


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
