from __future__ import annotations

from .models import ChampionSnapshot, DocumentChunk


def build_chunks_for_snapshot(snapshot: ChampionSnapshot) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    if snapshot.stats:
        chunks.append(
            _chunk(
                snapshot,
                "stats",
                f"{snapshot.champion} {snapshot.role} on patch {snapshot.patch}: "
                f"win rate {snapshot.stats.win_rate:.1%}, pick rate {snapshot.stats.pick_rate:.1%}, "
                f"ban rate {snapshot.stats.ban_rate:.1%}, games {snapshot.stats.games}.",
            )
        )
    for index, build in enumerate(snapshot.builds):
        chunks.append(
            _chunk(
                snapshot,
                "build",
                f"{snapshot.champion} {snapshot.role} recommended build #{index + 1}: "
                f"{', '.join(build.items)}. Win rate {build.win_rate:.1%}, pick rate {build.pick_rate:.1%}.",
                suffix=str(index),
            )
        )
    for index, rune in enumerate(snapshot.runes):
        chunks.append(
            _chunk(
                snapshot,
                "runes",
                f"{snapshot.champion} {snapshot.role} rune page #{index + 1}: {rune.keystone} in {rune.primary} "
                f"with {rune.secondary}. Win rate {rune.win_rate:.1%}, pick rate {rune.pick_rate:.1%}.",
                suffix=str(index),
            )
        )
    if snapshot.skills:
        chunks.append(
            _chunk(
                snapshot,
                "skills",
                f"{snapshot.champion} {snapshot.role} skill order: {' > '.join(snapshot.skills.order)}. "
                f"Win rate {snapshot.skills.win_rate:.1%}, pick rate {snapshot.skills.pick_rate:.1%}.",
            )
        )
    for matchup in snapshot.matchups:
        chunks.append(
            _chunk(
                snapshot,
                "matchup",
                f"{snapshot.champion} {snapshot.role} versus {matchup.opponent}: "
                f"win rate {matchup.win_rate:.1%} over {matchup.games} games.",
                opponent=matchup.opponent,
            )
        )
    return chunks


def _chunk(
    snapshot: ChampionSnapshot,
    section: str,
    text: str,
    suffix: str | None = None,
    opponent: str | None = None,
) -> DocumentChunk:
    id_parts = [snapshot.patch, snapshot.champion, snapshot.role, section]
    if opponent:
        id_parts.append(opponent)
    if suffix:
        id_parts.append(suffix)
    metadata = {
        "patch": snapshot.patch,
        "source": snapshot.source,
        "champion": snapshot.champion,
        "role": snapshot.role,
        "tier": snapshot.tier,
        "region": snapshot.region,
        "freshness": snapshot.freshness(),
        "section": section,
    }
    if opponent:
        metadata["opponent"] = opponent
    return DocumentChunk(id=":".join(id_parts), text=text, metadata=metadata)
