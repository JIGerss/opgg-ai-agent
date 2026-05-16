from ingestion.models import Champion
from retrieval.entity_aliases import ChampionAliasResolver
from retrieval.query_parser import parse_question


def test_parse_question_recognizes_chinese_role_champion_and_build_intent():
    parsed = parse_question("上单盖伦出什么？")

    assert parsed.champion == "Garen"
    assert parsed.role == "top"
    assert parsed.wants_build is True
    assert parsed.opponent is None


def test_parse_question_recognizes_chinese_matchup_aliases():
    parsed = parse_question("盖伦上单打剑姬怎么样")

    assert parsed.champion == "Garen"
    assert parsed.opponent == "Fiora"
    assert parsed.role == "top"
    assert parsed.wants_matchup is True


def test_parse_question_recognizes_syndra_into_annie_matchup():
    parsed = parse_question("辛德拉怎么打安妮？")

    assert parsed.champion == "Syndra"
    assert parsed.opponent == "Annie"
    assert parsed.role is None
    assert parsed.wants_matchup is True


def test_parse_question_recognizes_zed_into_diana_matchup_aliases():
    parsed = parse_question("劫怎么打皎月？")

    assert parsed.champion == "Zed"
    assert parsed.opponent == "Diana"
    assert parsed.role is None
    assert parsed.wants_matchup is True


def test_parse_question_can_use_datadragon_backed_alias_resolver():
    resolver = ChampionAliasResolver.from_champions_by_locale(
        {
            "en_US": [Champion(id="Garen", key="86", name="Garen", title="The Might of Demacia", tags=[], blurb="", patch="16.10")],
            "zh_CN": [Champion(id="Garen", key="86", name="盖伦", title="德玛西亚之力", tags=[], blurb="", patch="16.10")],
        }
    )

    parsed = parse_question("德玛西亚之力上单出什么", resolver=resolver)

    assert parsed.champion == "Garen"
    assert parsed.role == "top"


def test_parse_question_does_not_guess_english_champion_names():
    parsed = parse_question("Garen top build")

    assert parsed.champion is None
    assert parsed.role == "top"
    assert parsed.wants_build is True
