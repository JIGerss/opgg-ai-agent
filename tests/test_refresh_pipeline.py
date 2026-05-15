from __future__ import annotations

from datetime import UTC, datetime

from config import Settings
from ingestion.models import Champion, ChampionSnapshot, ChampionStats
from ingestion.opgg import OpggAdapter, OpggFallbackAdapter, OpggMcpAdapter, OpggWebBlockedError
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


def test_refresh_pipeline_records_success_when_opgg_web_falls_back_to_mcp(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    settings = Settings(opgg_champion_roles=[("Ahri", "mid")])
    opgg = OpggFallbackAdapter(BlockedAdapter(), FakeOpggAdapter())
    pipeline = RefreshPipeline(settings, store, index, opgg=opgg)

    result = pipeline.refresh(source="opgg")
    status = store.refresh_status()
    snapshot = store.latest_snapshot(champion="Ahri", role="mid")

    assert result.opgg_snapshots == 1
    assert result.opgg_failures == 0
    assert status["summary"] == {"success": 1}
    assert snapshot["source"] == "opgg"


def test_refresh_pipeline_records_clear_message_when_web_and_mcp_fail(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    settings = Settings(opgg_champion_roles=[("Ahri", "mid")])
    opgg = OpggFallbackAdapter(BlockedAdapter(), FailingAdapter())
    pipeline = RefreshPipeline(settings, store, index, opgg=opgg)

    result = pipeline.refresh(source="opgg")
    status = store.refresh_status()

    assert result.opgg_snapshots == 0
    assert result.opgg_failures == 1
    assert "CloudFront WAF" in result.errors[0]
    assert "MCP fallback failed" in result.errors[0]
    assert status["attempts"][0]["status"] == "failed"
    assert "MCP fallback failed" in status["attempts"][0]["message"]


def test_refresh_pipeline_uses_mcp_as_default_opgg_data_source(tmp_path):
    pipeline = RefreshPipeline(Settings(), SQLiteStore(tmp_path / "lol.db"), LocalVectorIndex(tmp_path / "vectors.json"))

    assert isinstance(pipeline.opgg, OpggMcpAdapter)


def test_refresh_pipeline_can_still_use_web_then_mcp_fallback_strategy(tmp_path):
    settings = Settings(opgg_data_source="web_then_mcp")
    pipeline = RefreshPipeline(settings, SQLiteStore(tmp_path / "lol.db"), LocalVectorIndex(tmp_path / "vectors.json"))

    assert isinstance(pipeline.opgg, OpggFallbackAdapter)


def test_refresh_pipeline_can_still_use_web_only_strategy(tmp_path):
    settings = Settings(opgg_data_source="web")
    pipeline = RefreshPipeline(settings, SQLiteStore(tmp_path / "lol.db"), LocalVectorIndex(tmp_path / "vectors.json"))

    assert isinstance(pipeline.opgg, OpggAdapter)


def test_riot_refresh_persists_multilingual_champion_aliases(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    pipeline = RefreshPipeline(Settings(), store, index, riot=FakeRiotAdapter())

    result = pipeline.refresh(source="riot")
    resolver = store.champion_alias_resolver()

    assert result.riot_champions == 1
    assert all(alias.locale == "zh_CN" for alias in store.list_entity_aliases())
    assert all(alias.alias != alias.canonical_id for alias in store.list_entity_aliases())
    assert resolver.resolve("Aurora") is None
    assert resolver.resolve("欧洛拉") == "Aurora"
    assert resolver.resolve("迷途灵巫") == "Aurora"


def test_riot_refresh_keeps_champions_when_alias_refresh_fails(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    pipeline = RefreshPipeline(Settings(), store, index, riot=AliasFailingRiotAdapter())

    result = pipeline.refresh(source="riot")

    assert result.riot_champions == 1
    assert store.list_champions()[0].id == "Aurora"
    assert "riot aliases:" in result.errors[0]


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


class BlockedAdapter:
    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        raise OpggWebBlockedError("OP.GG web fetch blocked by CloudFront WAF")


class FailingAdapter:
    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        raise RuntimeError("remote MCP unavailable")


class FakeRiotAdapter:
    def fetch_champions(self) -> list[Champion]:
        return [Champion(id="Aurora", key="893", name="Aurora", title="the Witch Between Worlds", tags=[], blurb="", patch="16.10")]

    def fetch_champions_by_locale(self, locales: list[str]) -> dict[str, list[Champion]]:
        return {
            "en_US": [Champion(id="Aurora", key="893", name="Aurora", title="the Witch Between Worlds", tags=[], blurb="", patch="16.10")],
            "zh_CN": [Champion(id="Aurora", key="893", name="欧洛拉", title="迷途灵巫", tags=[], blurb="", patch="16.10")],
        }


class AliasFailingRiotAdapter(FakeRiotAdapter):
    def fetch_champions_by_locale(self, locales: list[str]) -> dict[str, list[Champion]]:
        raise RuntimeError("zh_CN unavailable")
