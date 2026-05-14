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
