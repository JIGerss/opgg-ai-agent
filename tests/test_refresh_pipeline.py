from __future__ import annotations

from datetime import UTC, datetime

from config import Settings
from ingestion.models import Champion, ChampionSnapshot, ChampionStats
from ingestion.pipeline import RefreshPipeline
from ingestion.targets import resolve_opgg_targets
from storage.sqlite_store import SQLiteStore
from storage.vector_index import LocalVectorIndex


def test_resolve_opgg_targets_uses_manual_targets_by_default():
    settings = Settings(opgg_champion_roles=[("Ahri", "mid"), ("Aatrox", "top")])

    targets = resolve_opgg_targets(settings)

    assert targets == [("Ahri", "mid"), ("Aatrox", "top")]


def test_resolve_opgg_targets_uses_conservative_popular_list_with_limit():
    settings = Settings(opgg_refresh_mode="popular", opgg_max_targets=3)

    targets = resolve_opgg_targets(settings)

    assert targets == [("Ahri", "mid"), ("Aatrox", "top"), ("Jinx", "bot")]


def test_resolve_opgg_targets_can_expand_all_roles_from_champions():
    settings = Settings(opgg_refresh_mode="all", opgg_max_targets=6)
    champions = [
        Champion(id="Ahri", key="103", name="Ahri", title="", tags=[], blurb="", patch="14.10"),
        Champion(id="Aatrox", key="266", name="Aatrox", title="", tags=[], blurb="", patch="14.10"),
    ]

    targets = resolve_opgg_targets(settings, champions=champions)

    assert targets == [
        ("Ahri", "top"),
        ("Ahri", "jungle"),
        ("Ahri", "mid"),
        ("Ahri", "bot"),
        ("Ahri", "support"),
        ("Aatrox", "top"),
    ]


def test_refresh_pipeline_records_success_and_failure_attempts(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    settings = Settings(opgg_refresh_mode="popular", opgg_max_targets=3)
    pipeline = RefreshPipeline(settings, store, index, opgg=FakeOpggAdapter(failures={("Aatrox", "top")}))

    result = pipeline.refresh(source="opgg")
    status = store.refresh_status()

    assert result.opgg_targets == 3
    assert result.opgg_snapshots == 2
    assert result.opgg_failures == 1
    assert len(result.errors) == 1
    assert status["summary"] == {"failed": 1, "success": 2}
    assert [(item["champion"], item["role"], item["status"]) for item in status["attempts"]] == [
        ("Ahri", "mid", "success"),
        ("Aatrox", "top", "failed"),
        ("Jinx", "bot", "success"),
    ]


class FakeOpggAdapter:
    def __init__(self, failures: set[tuple[str, str]] | None = None) -> None:
        self.failures = failures or set()

    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        if (champion, role) in self.failures:
            raise RuntimeError("fixture failure")
        return ChampionSnapshot(
            patch="14.10",
            region="global",
            tier="emerald_plus",
            champion=champion,
            role=role,
            fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
            stats=ChampionStats(win_rate=0.51, pick_rate=0.1, ban_rate=0.03, games=1000),
        )
