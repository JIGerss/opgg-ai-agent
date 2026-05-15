from __future__ import annotations

from .models import ChampionSnapshot, DocumentChunk, role_label


def build_chunks_for_snapshot(snapshot: ChampionSnapshot, champion_label: str | None = None) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    champion_text = champion_label or snapshot.champion
    role_text = role_label(snapshot.role) or snapshot.role
    if snapshot.stats:
        chunks.append(
            _chunk(
                snapshot,
                "stats",
                f"{champion_text} {role_text} 在版本 {snapshot.patch}："
                f"胜率 {snapshot.stats.win_rate:.1%}，登场率 {snapshot.stats.pick_rate:.1%}，"
                f"禁用率 {snapshot.stats.ban_rate:.1%}，样本 {snapshot.stats.games} 场。",
                champion_label=champion_label,
            )
        )
    for index, build in enumerate(snapshot.builds):
        chunks.append(
            _chunk(
                snapshot,
                "build",
                f"{champion_text} {role_text} 推荐出装 #{index + 1}："
                f"{', '.join(build.items)}。胜率 {build.win_rate:.1%}，登场率 {build.pick_rate:.1%}。",
                suffix=str(index),
                champion_label=champion_label,
            )
        )
    for index, rune in enumerate(snapshot.runes):
        chunks.append(
            _chunk(
                snapshot,
                "runes",
                f"{champion_text} {role_text} 符文页 #{index + 1}：主系 {rune.primary}，"
                f"基石 {rune.keystone}，副系 {rune.secondary}。胜率 {rune.win_rate:.1%}，登场率 {rune.pick_rate:.1%}。",
                suffix=str(index),
                champion_label=champion_label,
            )
        )
    if snapshot.skills:
        chunks.append(
            _chunk(
                snapshot,
                "skills",
                f"{champion_text} {role_text} 技能顺序：{' > '.join(snapshot.skills.order)}。"
                f"胜率 {snapshot.skills.win_rate:.1%}，登场率 {snapshot.skills.pick_rate:.1%}。",
                champion_label=champion_label,
            )
        )
    for matchup in snapshot.matchups:
        opponent_id = matchup.opponent_id or matchup.opponent
        chunks.append(
            _chunk(
                snapshot,
                "matchup",
                f"{champion_text} {role_text} 对线 {matchup.opponent}："
                f"胜率 {matchup.win_rate:.1%}，样本 {matchup.games} 场。",
                opponent=matchup.opponent,
                opponent_id=opponent_id,
                champion_label=champion_label,
            )
        )
    return chunks


def _chunk(
    snapshot: ChampionSnapshot,
    section: str,
    text: str,
    suffix: str | None = None,
    opponent: str | None = None,
    opponent_id: str | None = None,
    champion_label: str | None = None,
) -> DocumentChunk:
    id_parts = [snapshot.patch, snapshot.champion, snapshot.role, section]
    if opponent:
        id_parts.append(opponent_id or opponent)
    if suffix:
        id_parts.append(suffix)
    visible_role = role_label(snapshot.role) or snapshot.role
    metadata = {
        "patch": snapshot.patch,
        "source": snapshot.source,
        "champion": champion_label or snapshot.champion,
        "champion_id": snapshot.champion,
        "role": snapshot.role,
        "role_label": visible_role,
        "tier": snapshot.tier,
        "region": snapshot.region,
        "freshness": snapshot.freshness(),
        "section": section,
    }
    if champion_label:
        metadata["champion_label"] = champion_label
    if opponent:
        metadata["opponent"] = opponent
        metadata["opponent_id"] = opponent_id or opponent
    return DocumentChunk(id=":".join(id_parts), text=text, metadata=metadata)
