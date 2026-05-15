from ingestion.models import Champion
from retrieval.entity_aliases import ChampionAliasResolver


def test_champion_alias_resolver_builds_chinese_only_datadragon_aliases():
    resolver = ChampionAliasResolver.from_champions_by_locale(
        {
            "en_US": [
                Champion(id="Garen", key="86", name="Garen", title="The Might of Demacia", tags=[], blurb="", patch="16.10"),
                Champion(id="Fiora", key="114", name="Fiora", title="the Grand Duelist", tags=[], blurb="", patch="16.10"),
            ],
            "zh_CN": [
                Champion(id="Garen", key="86", name="盖伦", title="德玛西亚之力", tags=[], blurb="", patch="16.10"),
                Champion(id="Fiora", key="114", name="菲奥娜", title="无双剑姬", tags=[], blurb="", patch="16.10"),
            ],
        }
    )

    assert resolver.resolve("Garen") is None
    assert resolver.resolve("garen") is None
    assert resolver.find_champions("Garen top build") == []
    assert resolver.resolve("盖伦") == "Garen"
    assert resolver.resolve("德玛西亚之力") == "Garen"
    assert resolver.resolve("菲奥娜") == "Fiora"
    assert resolver.resolve("无双剑姬") == "Fiora"


def test_champion_alias_resolver_applies_player_slang_overlay():
    resolver = ChampionAliasResolver.from_champions_by_locale(
        {
            "en_US": [Champion(id="Fiora", key="114", name="Fiora", title="the Grand Duelist", tags=[], blurb="", patch="16.10")],
            "zh_CN": [Champion(id="Fiora", key="114", name="菲奥娜", title="无双剑姬", tags=[], blurb="", patch="16.10")],
        },
        overlay={"剑姬": "Fiora"},
    )

    assert resolver.resolve("剑姬") == "Fiora"


def test_champion_alias_resolver_ignores_non_chinese_overlay_aliases():
    resolver = ChampionAliasResolver.from_champions_by_locale(
        {
            "zh_CN": [Champion(id="Ezreal", key="81", name="伊泽瑞尔", title="探险家", tags=[], blurb="", patch="16.10")],
        },
        overlay={"ez": "Ezreal", "伊泽": "Ezreal"},
    )

    assert resolver.resolve("ez") is None
    assert resolver.resolve("伊泽") == "Ezreal"


def test_champion_alias_resolver_finds_mentions_in_user_question_order():
    resolver = ChampionAliasResolver.from_champions_by_locale(
        {
            "en_US": [
                Champion(id="Garen", key="86", name="Garen", title="The Might of Demacia", tags=[], blurb="", patch="16.10"),
                Champion(id="Fiora", key="114", name="Fiora", title="the Grand Duelist", tags=[], blurb="", patch="16.10"),
            ],
            "zh_CN": [
                Champion(id="Garen", key="86", name="盖伦", title="德玛西亚之力", tags=[], blurb="", patch="16.10"),
                Champion(id="Fiora", key="114", name="菲奥娜", title="无双剑姬", tags=[], blurb="", patch="16.10"),
            ],
        },
        overlay={"剑姬": "Fiora"},
    )

    assert resolver.find_champions("盖伦上单打剑姬怎么样") == ["Garen", "Fiora"]
