from __future__ import annotations

from dataclasses import dataclass

from config import Settings
from storage.sqlite_store import SQLiteStore
from storage.vector_index import LocalVectorIndex

from .opgg import OpggAdapter
from .riot import DataDragonAdapter


@dataclass(frozen=True)
class RefreshResult:
    source: str
    riot_champions: int = 0
    opgg_snapshots: int = 0
    errors: list[str] | None = None

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "riot_champions": self.riot_champions,
            "opgg_snapshots": self.opgg_snapshots,
            "errors": self.errors or [],
        }


class RefreshPipeline:
    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        vector_index: LocalVectorIndex,
        riot: DataDragonAdapter | None = None,
        opgg: OpggAdapter | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.vector_index = vector_index
        self.riot = riot or DataDragonAdapter()
        self.opgg = opgg or OpggAdapter(settings.opgg_url_template)

    def refresh(self, source: str = "all", champion_roles: list[tuple[str, str]] | None = None) -> RefreshResult:
        source = source.lower()
        if source not in {"riot", "opgg", "all"}:
            raise ValueError("source must be one of: riot, opgg, all")

        self.store.initialize()
        riot_count = 0
        opgg_count = 0
        errors: list[str] = []

        if source in {"riot", "all"}:
            try:
                champions = self.riot.fetch_champions()
                self.store.upsert_champions(champions)
                riot_count = len(champions)
            except Exception as exc:  # noqa: BLE001 - refresh reports source failures without destroying old data.
                errors.append(f"riot: {exc}")

        if source in {"opgg", "all"}:
            targets = champion_roles or _champion_roles_from_env_default()
            for champion, role in targets:
                try:
                    snapshot = self.opgg.fetch_champion_snapshot(champion, role)
                    self.store.upsert_snapshot(snapshot)
                    self.store.upsert_chunks(self.vector_index.upsert_chunks_from_snapshot(snapshot))
                    opgg_count += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"opgg:{champion}:{role}: {exc}")

        return RefreshResult(source=source, riot_champions=riot_count, opgg_snapshots=opgg_count, errors=errors)


def _champion_roles_from_env_default() -> list[tuple[str, str]]:
    import os

    raw = os.getenv("OPGG_CHAMPION_ROLES", "")
    targets: list[tuple[str, str]] = []
    for item in raw.split(","):
        if not item.strip():
            continue
        champion, _, role = item.partition(":")
        if champion and role:
            targets.append((champion.strip(), role.strip()))
    return targets
