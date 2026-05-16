from __future__ import annotations

from typing import Any


def summarize_structured(data: dict[str, Any]) -> str:
    if data.get("type") == "matchup_analysis":
        role = data.get("role_label") or data.get("role")
        matchups = data.get("matchups") or []
        matchup = matchups[0].get("matchup", {}) if matchups else {}
        rate = matchup.get("win_rate")
        games = matchup.get("games")
        rate_text = f"胜率 {rate:.1%}" if isinstance(rate, int | float) else "暂无胜率"
        games_text = f"，样本 {games} 场" if games is not None else ""
        build_text = ""
        champion_snapshot = data.get("champion_snapshot") or {}
        if champion_snapshot.get("builds"):
            build_text = f"推荐出装可先参考：{', '.join(champion_snapshot['builds'][0]['items'])}。"
        missing_text = "当前本地数据缺少这组英雄的直接对线样本，以下建议主要来自双方同位置快照。" if data.get("missing_direct_matchup") else ""
        return (
            f"对线建议：{data['champion']} {role} 打 {data['opponent']} 的本地直接数据为{rate_text}{games_text}。"
            f"{missing_text}{build_text}"
            f"数据版本 {data.get('patch')}，来源 {data.get('source')}，更新时间 {data.get('freshness')}。"
        )
    if "matchup" in data:
        rate = data["matchup"]["win_rate"]
        role = data.get("role_label") or data.get("role")
        opponent = data.get("opponent_label") or data.get("opponent")
        return (
            f"{data['champion']} {role} 对线 {opponent} 的胜率是 {rate:.1%}。"
            f"数据版本 {data.get('patch')}，来源 {data.get('source')}，更新时间 {data.get('freshness')}。"
        )
    if data.get("type") == "top_champions":
        names = ", ".join(item["champion"] for item in data["champions"])
        return (
            f"按胜率排序的强势英雄：{names}。"
            f"数据版本 {data.get('patch')}，来源 {data.get('source')}，更新时间 {data.get('freshness')}。"
        )
    stats = data.get("stats") or {}
    build_text = ""
    if data.get("builds"):
        build_text = f" 推荐出装：{', '.join(data['builds'][0]['items'])}。"
    role = data.get("role_label") or data.get("role")
    return (
        f"{data['champion']} {role} 在版本 {data.get('patch')} 的胜率是 "
        f"{stats.get('win_rate', 0):.1%}。{build_text}"
        f"数据来源 {data.get('source')}，更新时间 {data.get('freshness')}。"
    )


def summarize_chunks(question: str, chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return f"没有找到与“{question}”精确匹配的本地结构化数据；请先刷新数据或放宽英雄、位置、版本筛选。"
    return " ".join(chunk["text"] for chunk in chunks[:3])


def metadata_from_chunks(chunks: list[dict[str, Any]]) -> dict[str, str] | None:
    if not chunks:
        return None
    return chunks[0]["metadata"]
