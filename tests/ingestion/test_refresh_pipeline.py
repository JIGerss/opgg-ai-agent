from __future__ import annotations

from datetime import UTC, datetime

from config import Settings
from ingestion.models import Build, Champion, ChampionAbility, ChampionDetail, ChampionSnapshot, ChampionStats, Item
from ingestion.opgg import OpggAdapter, OpggFallbackAdapter, OpggMcpAdapter, OpggWebBlockedError
from ingestion.pipeline import RefreshPipeline
from ingestion.targets import resolve_opgg_targets
from retrieval.entity_aliases import EntityAlias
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


def test_resolve_opgg_targets_can_expand_all_roles_from_champion_ids():
    settings = Settings(opgg_refresh_mode="all", opgg_max_targets=6)

    targets = resolve_opgg_targets(settings, champion_ids=["Ahri", "Aatrox"])

    assert targets == [
        ("Ahri", "top"),
        ("Ahri", "jungle"),
        ("Ahri", "mid"),
        ("Ahri", "bot"),
        ("Ahri", "support"),
        ("Aatrox", "top"),
        ("Aatrox", "jungle"),
        ("Aatrox", "mid"),
        ("Aatrox", "bot"),
        ("Aatrox", "support"),
    ]


def test_refresh_pipeline_records_success_and_failure_attempts(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    settings = Settings(opgg_refresh_mode="popular", opgg_max_targets=3)
    pipeline = RefreshPipeline(settings, store, index, riot=FakeRiotAdapter(), opgg=FakeOpggAdapter(failures={("Aatrox", "top")}))

    result = pipeline.refresh()
    status = store.refresh_status()

    assert result.datadragon_aliases == 2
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
    pipeline = RefreshPipeline(settings, store, index, riot=FakeRiotAdapter(), opgg=opgg)

    result = pipeline.refresh()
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
    pipeline = RefreshPipeline(settings, store, index, riot=FakeRiotAdapter(), opgg=opgg)

    result = pipeline.refresh()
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


def test_refresh_persists_zh_cn_datadragon_aliases_before_opgg(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    settings = Settings(opgg_refresh_mode="popular", opgg_max_targets=3)
    pipeline = RefreshPipeline(settings, store, index, riot=FakeRiotAdapter(), opgg=FakeOpggAdapter())

    result = pipeline.refresh(mode="popular", limit=3)
    resolver = store.champion_alias_resolver()
    payload = result.to_dict()

    assert payload["datadragon_aliases"] == 2
    assert "riot_champions" not in payload
    assert result.opgg_targets == 3
    assert result.opgg_snapshots == 3
    assert all(alias.locale == "zh_CN" for alias in store.list_entity_aliases())
    assert all(alias.alias != alias.canonical_id for alias in store.list_entity_aliases())
    assert resolver.resolve("Aurora") is None
    assert resolver.resolve("欧洛拉") == "Aurora"
    assert resolver.resolve("迷途灵巫") == "Aurora"


def test_refresh_imports_datadragon_champion_and_item_chunks(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    pipeline = RefreshPipeline(Settings(opgg_champion_roles=[]), store, index, riot=FakeRiotAdapter(), opgg=FakeOpggAdapter())

    result = pipeline.refresh(champion_roles=[])
    chunks = store.search_chunks(limit=100)
    sections = {chunk.metadata["section"] for chunk in chunks}
    source_types = {chunk.metadata["source_type"] for chunk in chunks}

    assert result.datadragon_champion_chunks > 0
    assert result.datadragon_item_chunks == 1
    assert "profile" in sections
    assert "ability" in sections
    assert "item" in sections
    assert "datadragon_champion" in source_types
    assert "datadragon_item" in source_types


def test_refresh_continues_when_datadragon_items_fail(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    pipeline = RefreshPipeline(Settings(opgg_champion_roles=[("Ahri", "mid")]), store, index, riot=ItemFailingRiotAdapter(), opgg=FakeOpggAdapter())

    result = pipeline.refresh()
    chunks = store.search_chunks(limit=100)

    assert result.datadragon_champion_chunks > 0
    assert result.datadragon_item_chunks == 0
    assert result.opgg_snapshots == 1
    assert any(chunk.metadata.get("source_type") == "opgg_snapshot" for chunk in chunks)
    assert "datadragon items:" in result.errors[0]


def test_refresh_all_keeps_top_two_roles_per_champion_by_pick_rate(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    settings = Settings(opgg_refresh_mode="all")
    opgg = PickRateOpggAdapter(
        {
            ("Ahri", "top"): 0.02,
            ("Ahri", "jungle"): 0.01,
            ("Ahri", "mid"): 0.31,
            ("Ahri", "bot"): 0.08,
            ("Ahri", "support"): 0.12,
            ("Aatrox", "top"): 0.28,
            ("Aatrox", "jungle"): 0.06,
            ("Aatrox", "mid"): 0.04,
            ("Aatrox", "bot"): 0.01,
            ("Aatrox", "support"): 0.03,
        }
    )
    pipeline = RefreshPipeline(settings, store, index, riot=TwoChampionRiotAdapter(), opgg=opgg)

    result = pipeline.refresh(mode="all")
    status = store.refresh_status()

    assert result.datadragon_aliases == 4
    assert result.opgg_targets == 10
    assert result.opgg_snapshots == 4
    assert sorted((snapshot["champion_id"], snapshot["role"]) for snapshot in store.list_snapshots(limit=10)) == [
        ("Aatrox", "jungle"),
        ("Aatrox", "top"),
        ("Ahri", "mid"),
        ("Ahri", "support"),
    ]
    assert [opgg.calls.count((champion, role)) for champion, role in opgg.calls] == [1] * 10
    assert status["summary"] == {"skipped": 6, "success": 4}


def test_refresh_continues_with_existing_alias_targets_when_datadragon_fails(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="阿狸", canonical_id="Ahri", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="九尾妖狐", canonical_id="Ahri", locale="zh_CN", source="datadragon"),
        ]
    )
    pipeline = RefreshPipeline(Settings(opgg_refresh_mode="all", opgg_max_targets=2), store, index, riot=FailingRiotAdapter(), opgg=FakeOpggAdapter())

    result = pipeline.refresh(mode="all")

    assert result.datadragon_aliases == 0
    assert result.opgg_targets == 5
    assert result.opgg_snapshots == 2
    assert "datadragon aliases:" in result.errors[0]


def test_persist_opgg_snapshot_includes_datadragon_aliases_in_chunks(tmp_path):
    store = SQLiteStore(tmp_path / "lol.db")
    index = LocalVectorIndex(tmp_path / "vectors.json")
    store.initialize()
    store.upsert_entity_aliases(
        [
            EntityAlias(entity_type="champion", alias="\u4f0a\u6cfd\u745e\u5c14", canonical_id="Ezreal", locale="zh_CN", source="datadragon"),
            EntityAlias(entity_type="champion", alias="\u63a2\u9669\u5bb6", canonical_id="Ezreal", locale="zh_CN", source="datadragon"),
        ]
    )
    pipeline = RefreshPipeline(Settings(), store, index, riot=FailingRiotAdapter(), opgg=FakeOpggAdapter())

    pipeline._persist_opgg_snapshot(
        ChampionSnapshot(
            patch="16.10",
            region="global",
            tier="emerald_plus",
            champion="Ezreal",
            role="bot",
            fetched_at=datetime(2026, 5, 17, 13, 36, tzinfo=UTC),
            builds=[Build(items=["\u5973\u795e\u4e4b\u6cea", "\u4e09\u76f8\u4e4b\u529b", "\u9b54\u5207"], win_rate=0.538, pick_rate=0.45)],
        )
    )

    build_chunk = next(chunk for chunk in store.search_chunks(limit=100) if chunk.metadata["section"] == "build")
    assert "\u4f0a\u6cfd\u745e\u5c14" in build_chunk.text
    assert build_chunk.metadata["champion_aliases"] == "\u4f0a\u6cfd\u745e\u5c14, \u63a2\u9669\u5bb6"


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


class PickRateOpggAdapter:
    def __init__(self, pick_rates: dict[tuple[str, str], float]) -> None:
        self.pick_rates = pick_rates
        self.calls: list[tuple[str, str]] = []

    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        self.calls.append((champion, role))
        return ChampionSnapshot(
            patch="14.10",
            region="global",
            tier="emerald_plus",
            champion=champion,
            role=role,
            fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
            stats=ChampionStats(win_rate=0.51, pick_rate=self.pick_rates[(champion, role)], ban_rate=0.03, games=1000),
        )


class BlockedAdapter:
    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        raise OpggWebBlockedError("OP.GG web fetch blocked by CloudFront WAF")


class FailingAdapter:
    def fetch_champion_snapshot(self, champion: str, role: str) -> ChampionSnapshot:
        raise RuntimeError("remote MCP unavailable")


class FakeRiotAdapter:
    def fetch_champions(self, patch: str | None = None, locale: str = "zh_CN") -> list[Champion]:
        assert locale == "zh_CN"
        return [Champion(id="Aurora", key="893", name="欧洛拉", title="迷途灵巫", tags=[], blurb="", patch="16.10")]

    def fetch_champion_details(self, patch: str | None = None, locale: str = "zh_CN") -> list[ChampionDetail]:
        assert locale == "zh_CN"
        return [
            ChampionDetail(
                id="Aurora",
                key="893",
                name="欧洛拉",
                title="迷途灵巫",
                tags=["Mage"],
                blurb="欧洛拉简介。",
                lore="欧洛拉故事。",
                ally_tips=["保持距离。"],
                enemy_tips=["躲开技能。"],
                passive=ChampionAbility(key="P", name="灵界脉冲", description="被动说明。"),
                abilities=[
                    ChampionAbility(key="Q", name="双界合一", description="Q说明。"),
                    ChampionAbility(key="W", name="越界奇术", description="W说明。"),
                    ChampionAbility(key="E", name="怪奇喷涌", description="E说明。"),
                    ChampionAbility(key="R", name="灵界裂隙", description="R说明。"),
                ],
                patch="16.10",
                locale=locale,
            )
        ]

    def fetch_items(self, patch: str | None = None, locale: str = "zh_CN") -> list[Item]:
        assert locale == "zh_CN"
        return [
            Item(
                id="1001",
                name="速度之靴",
                description="提升移动速度。",
                plaintext="略微提升移动速度",
                gold_base=300,
                gold_total=300,
                gold_sell=210,
                purchasable=True,
                tags=["Boots"],
                maps={"11": True},
                from_items=[],
                into_items=["3006"],
                patch="16.10",
                locale=locale,
            )
        ]


class TwoChampionRiotAdapter:
    def fetch_champions(self, patch: str | None = None, locale: str = "zh_CN") -> list[Champion]:
        assert locale == "zh_CN"
        return [
            Champion(id="Ahri", key="103", name="阿狸", title="九尾妖狐", tags=[], blurb="", patch="16.10"),
            Champion(id="Aatrox", key="266", name="亚托克斯", title="暗裔剑魔", tags=[], blurb="", patch="16.10"),
        ]


class FailingRiotAdapter:
    def fetch_champions(self, patch: str | None = None, locale: str = "zh_CN") -> list[Champion]:
        raise RuntimeError("zh_CN unavailable")

    def fetch_champion_details(self, patch: str | None = None, locale: str = "zh_CN") -> list[ChampionDetail]:
        raise RuntimeError("zh_CN details unavailable")

    def fetch_items(self, patch: str | None = None, locale: str = "zh_CN") -> list[Item]:
        return []


class ItemFailingRiotAdapter(FakeRiotAdapter):
    def fetch_items(self, patch: str | None = None, locale: str = "zh_CN") -> list[Item]:
        raise RuntimeError("items unavailable")
