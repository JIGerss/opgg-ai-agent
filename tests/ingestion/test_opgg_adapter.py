from pathlib import Path

import httpx
import pytest

from ingestion.opgg import OpggAdapter, OpggFallbackAdapter, OpggMcpAdapter, OpggWebBlockedError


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


def test_fetch_opgg_page_reports_cloudfront_waf_challenge(monkeypatch):
    def fake_get(url, timeout, headers):  # noqa: ANN001
        return httpx.Response(
            202,
            headers={"server": "CloudFront", "x-amzn-waf-action": "challenge"},
            content=b"",
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    with pytest.raises(OpggWebBlockedError, match="CloudFront WAF"):
        OpggAdapter().fetch_champion_snapshot("Ahri", "mid")


def test_mcp_adapter_parses_champion_analysis_text_into_snapshot():
    text = """
class LolGetChampionAnalysis: champion,position,data
class Data: summary,core_items,boots,runes,skills,skill_masteries,strong_counters,trends
class Summary: average_stats
class AverageStats: win_rate,pick_rate,ban_rate,play
class CoreItems: ids_names,pick_rate,play,win
class Runes: primary_page_name,secondary_page_name,primary_rune_names,secondary_rune_names,pick_rate,play,win
class Skills: order,pick_rate,play,win
class SkillMasteries: builds
class StrongCounter: champion_name,play,win,win_rate
class Trends: win
class Win: created_at,version,rate

LolGetChampionAnalysis("AHRI","MID",Data(Summary(AverageStats(0.52,0.11,0.04,260607)),CoreItems(["残疫","影焰","中娅沙漏"],0.13,1198,636),CoreItems(["法师之靴"],0.53,7862,4128),Runes("主宰","巫术",["电刑","血之滋味","可怖纪念品","终极猎人"],["超然","法力流系带"],0.49,7063,3648),Skills(["W","Q","E","Q","Q","R"],0.55,5953,3500),SkillMasteries([Skills(["W","Q","E"],0.6,5953,3500)]),[StrongCounter("奥术先驱",706,372,0.53)],Trends(Win("2026-05-13T22:34:48+09:00","16.10",0.52))))
"""

    snapshot = OpggMcpAdapter.from_analysis_text(text, champion="Ahri", role="mid")

    assert snapshot.source == "opgg-mcp"
    assert snapshot.patch == "16.10"
    assert snapshot.champion == "Ahri"
    assert snapshot.role == "mid"
    assert snapshot.stats.win_rate == 0.52
    assert snapshot.stats.games == 260607
    assert snapshot.builds[0].items == ["残疫", "影焰", "中娅沙漏", "法师之靴"]
    assert snapshot.builds[0].win_rate == pytest.approx(636 / 1198)
    assert snapshot.runes[0].keystone == "电刑"
    assert snapshot.skills.order == ["W", "Q", "E", "Q", "Q", "R"]
    assert snapshot.matchups[0].opponent == "奥术先驱"
    assert snapshot.matchups[0].win_rate == pytest.approx(0.47)


def test_fallback_adapter_uses_mcp_when_web_is_blocked():
    snapshot = OpggFallbackAdapter(BlockedOpggAdapter(), SuccessfulOpggAdapter()).fetch_champion_snapshot("Ahri", "mid")

    assert snapshot.source == "opgg-mcp"
    assert snapshot.champion == "Ahri"


class BlockedOpggAdapter:
    def fetch_champion_snapshot(self, champion: str, role: str):  # noqa: ANN201
        raise OpggWebBlockedError("OP.GG web fetch blocked by CloudFront WAF")


class SuccessfulOpggAdapter:
    def fetch_champion_snapshot(self, champion: str, role: str):  # noqa: ANN201
        return OpggMcpAdapter.from_analysis_text(
            """
class LolGetChampionAnalysis: champion,position,data
class Data: summary,trends
class Summary: average_stats
class AverageStats: win_rate,pick_rate,ban_rate,play
class Trends: win
class Win: created_at,version,rate

LolGetChampionAnalysis("AHRI","MID",Data(Summary(AverageStats(0.52,0.11,0.04,260607)),Trends(Win("2026-05-13T22:34:48+09:00","16.10",0.52))))
""",
            champion=champion,
            role=role,
        )
