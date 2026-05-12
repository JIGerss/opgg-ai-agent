from datetime import UTC, datetime

from ingestion.chunker import build_chunks_for_snapshot
from ingestion.models import (
    Build,
    ChampionSnapshot,
    ChampionStats,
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
