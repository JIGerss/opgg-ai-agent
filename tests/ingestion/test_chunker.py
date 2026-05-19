from datetime import UTC, datetime

from ingestion.chunker import build_chunks_for_champion_detail, build_chunks_for_item, build_chunks_for_snapshot
from ingestion.models import (
    Build,
    ChampionAbility,
    ChampionDetail,
    ChampionSnapshot,
    ChampionStats,
    Item,
    Matchup,
    RuneSet,
    SkillOrder,
)


def test_snapshot_chunks_have_required_metadata_and_stable_ids():
    snapshot = ChampionSnapshot(
        patch="14.10",
        region="global",
        tier="emerald_plus",
        champion="Ahri",
        role="mid",
        fetched_at=datetime(2026, 5, 12, 7, 0, tzinfo=UTC),
        stats=ChampionStats(win_rate=0.518, pick_rate=0.094, ban_rate=0.071, games=186543),
        builds=[Build(items=["Malignance"], win_rate=0.541, pick_rate=0.284)],
        runes=[RuneSet(primary="Domination", keystone="Electrocute", secondary="Sorcery", win_rate=0.526, pick_rate=0.402)],
        skills=SkillOrder(order=["Q", "W", "E"], win_rate=0.522, pick_rate=0.633),
        matchups=[Matchup(opponent="Syndra", win_rate=0.492, games=8132)],
    )

    chunks = build_chunks_for_snapshot(snapshot)

    assert {chunk.metadata["section"] for chunk in chunks} == {"stats", "build", "runes", "skills", "matchup"}
    for chunk in chunks:
        assert chunk.id.startswith("14.10:Ahri:mid:")
        assert chunk.metadata["patch"] == "14.10"
        assert chunk.metadata["source"] == "opgg"
        assert chunk.metadata["champion"] == "Ahri"
        assert chunk.metadata["role"] == "mid"
        assert chunk.metadata["tier"] == "emerald_plus"
        assert chunk.metadata["region"] == "global"
        assert chunk.metadata["freshness"] == "2026-05-12T07:00:00+00:00"


def test_champion_detail_chunks_cover_profile_lore_abilities_and_tips():
    detail = ChampionDetail(
        id="Ahri",
        key="103",
        name="Ahri",
        title="the Nine-Tailed Fox",
        tags=["Mage", "Assassin"],
        blurb="Ahri blurb.",
        lore="Ahri lore.",
        ally_tips=["Charm first."],
        enemy_tips=["Dodge charm."],
        passive=ChampionAbility(key="P", name="Essence Theft", description="Passive text."),
        abilities=[
            ChampionAbility(key="Q", name="Orb of Deception", description="Q text."),
            ChampionAbility(key="W", name="Fox-Fire", description="W text."),
            ChampionAbility(key="E", name="Charm", description="E text."),
            ChampionAbility(key="R", name="Spirit Rush", description="R text."),
        ],
        patch="16.10.1",
        locale="en_US",
    )

    chunks = build_chunks_for_champion_detail(detail, aliases=["Nine-Tailed Fox"])
    by_section = {chunk.metadata["section"]: chunk for chunk in chunks}

    assert {"profile", "lore", "passive", "tips"}.issubset(by_section)
    assert [chunk.metadata["section"] for chunk in chunks].count("ability") == 4
    assert all(chunk.metadata["source_type"] == "datadragon_champion" for chunk in chunks)
    assert all(chunk.metadata["champion_id"] == "Ahri" for chunk in chunks)
    assert all(chunk.metadata["locale"] == "en_US" for chunk in chunks)
    assert "Ahri" in by_section["profile"].text
    assert "Nine-Tailed Fox" in by_section["profile"].text
    assert "Essence Theft" in by_section["passive"].text
    assert any("Spirit Rush" in chunk.text for chunk in chunks)


def test_item_chunks_include_price_tags_maps_and_build_path():
    item = Item(
        id="1001",
        name="Boots",
        description="Move faster.",
        plaintext="Slightly increases Move Speed",
        gold_base=300,
        gold_total=300,
        gold_sell=210,
        purchasable=True,
        tags=["Boots"],
        maps={"11": True, "12": False},
        from_items=[],
        into_items=["3006"],
        patch="16.10.1",
        locale="en_US",
    )

    chunks = build_chunks_for_item(item, aliases=["Speed boots"])

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.id == "16.10.1:item:1001"
    assert chunk.metadata["source_type"] == "datadragon_item"
    assert chunk.metadata["section"] == "item"
    assert chunk.metadata["item_id"] == "1001"
    assert chunk.metadata["item_name"] == "Boots"
    assert chunk.metadata["locale"] == "en_US"
    assert "Boots" in chunk.text
    assert "300" in chunk.text
    assert "3006" in chunk.text
