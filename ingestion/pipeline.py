from __future__ import annotations

from dataclasses import dataclass

from config import Settings
from storage.sqlite_store import SQLiteStore
from storage.vector_index import LocalVectorIndex

from .opgg import OpggAdapter, OpggFallbackAdapter, OpggMcpAdapter, OpggSnapshotAdapter
from .riot import DataDragonAdapter
from .targets import resolve_opgg_targets


@dataclass(frozen=True)
class RefreshResult:
    source: str
    riot_champions: int = 0
    opgg_targets: int = 0
    opgg_snapshots: int = 0
    opgg_failures: int = 0
    errors: list[str] | None = None

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "riot_champions": self.riot_champions,
            "opgg_targets": self.opgg_targets,
            "opgg_snapshots": self.opgg_snapshots,
            "opgg_failures": self.opgg_failures,
            "errors": self.errors or [],
        }


class RefreshPipeline:
    def __init__(
        self,
        settings: Settings,
        store: SQLiteStore,
        vector_index: LocalVectorIndex,
        riot: DataDragonAdapter | None = None,
        opgg: OpggSnapshotAdapter | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.vector_index = vector_index
        self.riot = riot or DataDragonAdapter()
        self.opgg = opgg or self._build_opgg_adapter(settings)

    def refresh(
        self,
        source: str = "all",
        champion_roles: list[tuple[str, str]] | None = None,
        mode: str | None = None,
        limit: int | None = None,
    ) -> RefreshResult:
        source = source.lower()
        if source not in {"riot", "opgg", "all"}:
            raise ValueError("source must be one of: riot, opgg, all")

        self.store.initialize()
        riot_count = 0
        opgg_count = 0
        opgg_targets = 0
        opgg_failures = 0
        errors: list[str] = []
        champions = []

        if source in {"riot", "all"}:
            try:
                champions = self.riot.fetch_champions()
                self.store.upsert_champions(champions)
                riot_count = len(champions)
                try:
                    champions_by_locale = self.riot.fetch_champions_by_locale(self.settings.riot_locales)
                    self.store.upsert_entity_aliases(DataDragonAdapter.build_champion_aliases(champions_by_locale))
                except Exception as exc:  # noqa: BLE001 - aliases are helpful, static champions are still usable.
                    errors.append(f"riot aliases: {exc}")
            except Exception as exc:  # noqa: BLE001 - refresh reports source failures without destroying old data.
                errors.append(f"riot: {exc}")

        if source in {"opgg", "all"}:
            if not champions and (mode or self.settings.opgg_refresh_mode) == "all":
                champions = self.store.list_champions()
            targets = champion_roles or resolve_opgg_targets(self.settings, mode=mode, limit=limit, champions=champions)
            opgg_targets = len(targets)
            for champion, role in targets:
                self.store.record_refresh_attempt(source="opgg", champion=champion, role=role, status="running")
                try:
                    snapshot = self.opgg.fetch_champion_snapshot(champion, role)
                    snapshot = self.store.canonicalize_snapshot(snapshot)
                    champion_label = self.store.champion_display_name(snapshot.champion)
                    self.store.upsert_snapshot(snapshot)
                    self.store.upsert_chunks(self.vector_index.upsert_chunks_from_snapshot(snapshot, champion_label=champion_label))
                    self.store.record_refresh_attempt(
                        source="opgg",
                        champion=champion,
                        role=role,
                        status="success",
                        patch=snapshot.patch,
                    )
                    opgg_count += 1
                except Exception as exc:  # noqa: BLE001
                    self.store.record_refresh_attempt(
                        source="opgg",
                        champion=champion,
                        role=role,
                        status="failed",
                        message=str(exc),
                    )
                    opgg_failures += 1
                    errors.append(f"opgg:{champion}:{role}: {exc}")

        return RefreshResult(
            source=source,
            riot_champions=riot_count,
            opgg_targets=opgg_targets,
            opgg_snapshots=opgg_count,
            opgg_failures=opgg_failures,
            errors=errors,
        )

    @staticmethod
    def _build_opgg_adapter(settings: Settings) -> OpggSnapshotAdapter:
        web_adapter = OpggAdapter(settings.opgg_url_template)
        mcp_adapter = OpggMcpAdapter(url=settings.opgg_mcp_url, lang=settings.opgg_mcp_lang)
        if settings.opgg_data_source == "mcp" and settings.opgg_mcp_enabled:
            return mcp_adapter
        if settings.opgg_data_source == "web" or not settings.opgg_mcp_enabled:
            return web_adapter
        return OpggFallbackAdapter(
            web_adapter,
            mcp_adapter,
        )
