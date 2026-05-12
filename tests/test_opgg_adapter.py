from pathlib import Path

from ingestion.opgg import OpggAdapter


def test_parse_opgg_fixture_extracts_stats_builds_and_matchups():
    html = Path("tests/fixtures/opgg_ahri_mid.html").read_text()

    snapshot = OpggAdapter.parse_champion_page(html)

    assert snapshot.champion == "Ahri"
    assert snapshot.role == "mid"
    assert snapshot.patch == "14.10"
    assert snapshot.tier == "emerald_plus"
    assert snapshot.stats.win_rate == 0.518
    assert snapshot.builds[0].items[:2] == ["Malignance", "Sorcerer's Shoes"]
    assert snapshot.runes[0].keystone == "Electrocute"
    assert snapshot.skills.order == ["Q", "W", "E"]
    assert snapshot.matchups[0].opponent == "Syndra"
