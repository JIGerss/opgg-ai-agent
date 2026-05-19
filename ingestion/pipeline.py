from __future__ import annotations

from dataclasses import dataclass

from config import Settings
from ingestion.models import ChampionSnapshot
from storage.sqlite_store import SQLiteStore
from storage.vector_index import LocalVectorIndex

from .chunker import build_chunks_for_champion_detail, build_chunks_for_item
from .opgg import OpggAdapter, OpggFallbackAdapter, OpggMcpAdapter, OpggSnapshotAdapter
from .riot import DataDragonAdapter
from .targets import resolve_opgg_targets


@dataclass(frozen=True)
class RefreshResult:
    datadragon_aliases: int = 0
    datadragon_champion_chunks: int = 0
    datadragon_item_chunks: int = 0
    opgg_targets: int = 0
    opgg_snapshots: int = 0
    opgg_chunks: int = 0
    opgg_failures: int = 0
    errors: list[str] | None = None

    def to_dict(self) -> dict:
        return {
            "datadragon_aliases": self.datadragon_aliases,
            "datadragon_champion_chunks": self.datadragon_champion_chunks,
            "datadragon_item_chunks": self.datadragon_item_chunks,
            "opgg_targets": self.opgg_targets,
            "opgg_snapshots": self.opgg_snapshots,
            "opgg_chunks": self.opgg_chunks,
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
        champion_roles: list[tuple[str, str]] | None = None,
        mode: str | None = None,
        limit: int | None = None,
    ) -> RefreshResult:
        self.store.initialize()
        datadragon_aliases = 0
        datadragon_champion_chunks = 0
        datadragon_item_chunks = 0
        opgg_count = 0
        opgg_chunks = 0
        opgg_targets = 0
        opgg_failures = 0
        errors: list[str] = []

        try:
            champions = self.riot.fetch_champions(locale="zh_CN")
            aliases = DataDragonAdapter.build_champion_aliases({"zh_CN": champions})
            self.store.upsert_entity_aliases(aliases)
            datadragon_aliases = len(aliases)
        except Exception as exc:  # noqa: BLE001 - refresh should keep trying OP.GG with existing aliases/settings.
            errors.append(f"datadragon aliases: {exc}")

        try:
            chunks = []
            for detail in self.riot.fetch_champion_details(locale="zh_CN"):
                aliases = [alias.alias for alias in self.store.list_entity_aliases("champion") if alias.canonical_id == detail.id]
                chunks.extend(build_chunks_for_champion_detail(detail, aliases=aliases))
            if chunks:
                self.store.upsert_chunks(chunks)
                self.vector_index.upsert(chunks)
            datadragon_champion_chunks = len(chunks)
        except Exception as exc:  # noqa: BLE001 - item and OP.GG refresh should still run.
            errors.append(f"datadragon champions: {exc}")

        try:
            chunks = []
            for item in self.riot.fetch_items(locale="zh_CN"):
                chunks.extend(build_chunks_for_item(item))
            if chunks:
                self.store.upsert_chunks(chunks)
                self.vector_index.upsert(chunks)
            datadragon_item_chunks = len(chunks)
        except Exception as exc:  # noqa: BLE001 - OP.GG refresh should still run.
            errors.append(f"datadragon items: {exc}")

        selected_mode = (mode or self.settings.opgg_refresh_mode or "manual").lower()
        champion_ids = self.store.list_alias_champion_ids() if selected_mode == "all" else None
        targets = champion_roles if champion_roles is not None else resolve_opgg_targets(self.settings, mode=mode, limit=limit, champion_ids=champion_ids)
        opgg_targets = len(targets)
        if selected_mode == "all" and champion_roles is None:
            opgg_count, opgg_chunks, opgg_failures = self._refresh_all_targets(targets, errors)
        else:
            for champion, role in targets:
                self.store.record_refresh_attempt(source="opgg", champion=champion, role=role, status="running")
                try:
                    snapshot = self.opgg.fetch_champion_snapshot(champion, role)
                    chunks_count = self._persist_opgg_snapshot(snapshot)
                    self.store.record_refresh_attempt(
                        source="opgg",
                        champion=champion,
                        role=role,
                        status="success",
                        patch=snapshot.patch,
                    )
                    opgg_count += 1
                    opgg_chunks += chunks_count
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
            datadragon_aliases=datadragon_aliases,
            datadragon_champion_chunks=datadragon_champion_chunks,
            datadragon_item_chunks=datadragon_item_chunks,
            opgg_targets=opgg_targets,
            opgg_snapshots=opgg_count,
            opgg_chunks=opgg_chunks,
            opgg_failures=opgg_failures,
            errors=errors,
        )

    def _refresh_all_targets(self, targets: list[tuple[str, str]], errors: list[str]) -> tuple[int, int, int]:
        candidates: dict[str, list[tuple[ChampionSnapshot, str, str]]] = {}
        failures = 0
        for champion, role in targets:
            self.store.record_refresh_attempt(source="opgg", champion=champion, role=role, status="running")
            try:
                snapshot = self.opgg.fetch_champion_snapshot(champion, role)
                snapshot = self.store.canonicalize_snapshot(snapshot)
                candidates.setdefault(snapshot.champion, []).append((snapshot, champion, role))
            except Exception as exc:  # noqa: BLE001
                self.store.record_refresh_attempt(
                    source="opgg",
                    champion=champion,
                    role=role,
                    status="failed",
                    message=str(exc),
                )
                failures += 1
                errors.append(f"opgg:{champion}:{role}: {exc}")

        saved = 0
        chunks_total = 0
        max_roles = max(1, self.settings.opgg_max_roles_per_champion)
        for entries in candidates.values():
            selected = set(
                id(entry)
                for entry in sorted(entries, key=lambda item: _snapshot_pick_rate(item[0]), reverse=True)[:max_roles]
            )
            for entry in entries:
                snapshot, champion, role = entry
                if id(entry) in selected:
                    chunks_total += self._persist_opgg_snapshot(snapshot)
                    self.store.record_refresh_attempt(
                        source="opgg",
                        champion=champion,
                        role=role,
                        status="success",
                        patch=snapshot.patch,
                    )
                    saved += 1
                    continue
                self.store.record_refresh_attempt(
                    source="opgg",
                    champion=champion,
                    role=role,
                    status="skipped",
                    patch=snapshot.patch,
                    message=f"pick_rate lower than top {max_roles} roles for this champion",
                )
        return saved, chunks_total, failures

    def _persist_opgg_snapshot(self, snapshot: ChampionSnapshot) -> int:
        snapshot = self.store.canonicalize_snapshot(snapshot)
        champion_label = self.store.champion_display_name(snapshot.champion)
        aliases = self.store.champion_aliases(snapshot.champion)
        self.store.upsert_snapshot(snapshot)
        chunks = self.vector_index.upsert_chunks_from_snapshot(snapshot, champion_label=champion_label, aliases=aliases)
        self.store.upsert_chunks(chunks)
        return len(chunks)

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


def _snapshot_pick_rate(snapshot: ChampionSnapshot) -> float:
    return snapshot.stats.pick_rate if snapshot.stats else 0.0
