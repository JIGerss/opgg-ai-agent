from __future__ import annotations

from .models import ChampionDetail, ChampionSnapshot, DocumentChunk, Item, role_label


def build_chunks_for_snapshot(
    snapshot: ChampionSnapshot,
    champion_label: str | None = None,
    aliases: list[str] | None = None,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    champion_text = _entity_text(champion_label or snapshot.champion, snapshot.champion, aliases)
    role_text = role_label(snapshot.role) or snapshot.role
    if snapshot.stats:
        chunks.append(
            _snapshot_chunk(
                snapshot,
                "stats",
                (
                    f"{champion_text} {role_text} 在版本 {snapshot.patch}，"
                    f"胜率 {snapshot.stats.win_rate:.1%}，登场率 {snapshot.stats.pick_rate:.1%}，"
                    f"禁用率 {snapshot.stats.ban_rate:.1%}，样本 {snapshot.stats.games} 场。"
                ),
                champion_label=champion_label,
                aliases=aliases,
            )
        )
    for index, build in enumerate(snapshot.builds):
        chunks.append(
            _snapshot_chunk(
                snapshot,
                "build",
                (
                    f"{champion_text} {role_text} 出什么装备参考，推荐出装 #{index + 1}："
                    f"{', '.join(build.items)}。胜率 {build.win_rate:.1%}，登场率 {build.pick_rate:.1%}。"
                ),
                suffix=str(index),
                champion_label=champion_label,
                aliases=aliases,
            )
        )
    for index, rune in enumerate(snapshot.runes):
        chunks.append(
            _snapshot_chunk(
                snapshot,
                "runes",
                (
                    f"{champion_text} {role_text} 符文页 #{index + 1}：主系 {rune.primary}，"
                    f"基石 {rune.keystone}，副系 {rune.secondary}。胜率 {rune.win_rate:.1%}，登场率 {rune.pick_rate:.1%}。"
                ),
                suffix=str(index),
                champion_label=champion_label,
                aliases=aliases,
            )
        )
    if snapshot.skills:
        chunks.append(
            _snapshot_chunk(
                snapshot,
                "skills",
                (
                    f"{champion_text} {role_text} 技能顺序：{' > '.join(snapshot.skills.order)}。"
                    f"胜率 {snapshot.skills.win_rate:.1%}，登场率 {snapshot.skills.pick_rate:.1%}。"
                ),
                champion_label=champion_label,
                aliases=aliases,
            )
        )
    for matchup in snapshot.matchups:
        opponent_id = matchup.opponent_id or matchup.opponent
        chunks.append(
            _snapshot_chunk(
                snapshot,
                "matchup",
                f"{champion_text} {role_text} 对线 {matchup.opponent}：胜率 {matchup.win_rate:.1%}，样本 {matchup.games} 场。",
                opponent=matchup.opponent,
                opponent_id=opponent_id,
                champion_label=champion_label,
                aliases=aliases,
            )
        )
    return chunks


def build_chunks_for_champion_detail(detail: ChampionDetail, aliases: list[str] | None = None) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    champion_text = _entity_text(detail.name, detail.id, [detail.title, *(aliases or [])])
    metadata = _datadragon_champion_metadata(detail, aliases)
    chunks.append(
        DocumentChunk(
            id=f"{detail.patch}:champion:{detail.id}:profile",
            text=(
                f"{champion_text} 是《英雄联盟》英雄，称号 {detail.title or '无'}，"
                f"定位标签 {', '.join(detail.tags) or '无'}。简介：{detail.blurb}"
            ),
            metadata={**metadata, "section": "profile"},
        )
    )
    if detail.lore:
        chunks.append(
            DocumentChunk(
                id=f"{detail.patch}:champion:{detail.id}:lore",
                text=f"{champion_text} 背景故事：{detail.lore}",
                metadata={**metadata, "section": "lore"},
            )
        )
    if detail.passive.name or detail.passive.description:
        chunks.append(
            DocumentChunk(
                id=f"{detail.patch}:champion:{detail.id}:passive",
                text=f"{champion_text} 被动技能 {detail.passive.name}：{detail.passive.description}",
                metadata={**metadata, "section": "passive", "ability_key": "P"},
            )
        )
    for ability in detail.abilities:
        chunks.append(
            DocumentChunk(
                id=f"{detail.patch}:champion:{detail.id}:ability:{ability.key}",
                text=f"{champion_text} {ability.key} 技能 {ability.name}：{ability.description}",
                metadata={**metadata, "section": "ability", "ability_key": ability.key},
            )
        )
    tips = []
    if detail.ally_tips:
        tips.append("己方技巧：" + " ".join(detail.ally_tips))
    if detail.enemy_tips:
        tips.append("对抗技巧：" + " ".join(detail.enemy_tips))
    if tips:
        chunks.append(
            DocumentChunk(
                id=f"{detail.patch}:champion:{detail.id}:tips",
                text=f"{champion_text} 使用与对抗提示：" + " ".join(tips),
                metadata={**metadata, "section": "tips"},
            )
        )
    return chunks


def build_chunks_for_item(item: Item, aliases: list[str] | None = None) -> list[DocumentChunk]:
    item_text = _entity_text(item.name, item.id, aliases)
    tags = ", ".join(item.tags) or "无"
    enabled_maps = ", ".join(key for key, enabled in item.maps.items() if enabled) or "无"
    from_text = ", ".join(item.from_items) or "无"
    into_text = ", ".join(item.into_items) or "无"
    return [
        DocumentChunk(
            id=f"{item.patch}:item:{item.id}",
            text=(
                f"{item_text} 是《英雄联盟》装备。说明：{item.plaintext or item.description} "
                f"总价 {item.gold_total}，基础价格 {item.gold_base}，出售价格 {item.gold_sell}。"
                f"标签 {tags}，可用地图 {enabled_maps}，合成来源 {from_text}，可合成为 {into_text}。"
            ),
            metadata={
                "source_type": "datadragon_item",
                "section": "item",
                "patch": item.patch,
                "source": "datadragon",
                "freshness": item.patch,
                "locale": item.locale,
                "item_id": item.id,
                "item_name": item.name,
                "item_aliases": ", ".join(aliases or []),
            },
        )
    ]


def _snapshot_chunk(
    snapshot: ChampionSnapshot,
    section: str,
    text: str,
    suffix: str | None = None,
    opponent: str | None = None,
    opponent_id: str | None = None,
    champion_label: str | None = None,
    aliases: list[str] | None = None,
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
        "source_type": "opgg_snapshot",
        "locale": "zh_CN",
        "champion": champion_label or snapshot.champion,
        "champion_id": snapshot.champion,
        "champion_aliases": ", ".join(aliases or []),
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


def _datadragon_champion_metadata(detail: ChampionDetail, aliases: list[str] | None) -> dict[str, str]:
    return {
        "source_type": "datadragon_champion",
        "patch": detail.patch,
        "source": "datadragon",
        "freshness": detail.patch,
        "locale": detail.locale,
        "champion": detail.name,
        "champion_id": detail.id,
        "champion_aliases": ", ".join(alias for alias in [detail.title, *(aliases or [])] if alias),
    }


def _entity_text(name: str, canonical_id: str, aliases: list[str] | None = None) -> str:
    parts = [name]
    if canonical_id and canonical_id != name:
        parts.append(canonical_id)
    for alias in aliases or []:
        if alias and alias not in parts:
            parts.append(alias)
    return " / ".join(parts)
