import json
from pathlib import Path

from ingestion.riot import DataDragonAdapter


def test_parse_champions_from_datadragon_payload():
    payload = json.loads(Path("tests/fixtures/ddragon_champions.json").read_text())

    champions = DataDragonAdapter.parse_champions(payload)

    assert champions[0].id == "Ahri"
    assert champions[0].name == "Ahri"
    assert champions[0].tags == ["Mage", "Assassin"]
    assert champions[0].patch == "14.10.1"
    assert champions[1].id == "Syndra"


def test_build_entity_aliases_from_multilingual_champions():
    aliases = DataDragonAdapter.build_champion_aliases(
        {
            "en_US": [
                _champion("Garen", "Garen", "The Might of Demacia"),
                _champion("Fiora", "Fiora", "the Grand Duelist"),
            ],
            "zh_CN": [
                _champion("Garen", "盖伦", "德玛西亚之力"),
                _champion("Fiora", "菲奥娜", "无双剑姬"),
            ],
        }
    )

    assert all(alias.locale == "zh_CN" for alias in aliases)
    assert all(alias.alias != alias.canonical_id for alias in aliases)
    by_alias = {alias.alias: alias.canonical_id for alias in aliases}
    assert by_alias["盖伦"] == "Garen"
    assert by_alias["德玛西亚之力"] == "Garen"
    assert by_alias["无双剑姬"] == "Fiora"


def _champion(champion_id: str, name: str, title: str):
    from ingestion.models import Champion

    return Champion(id=champion_id, key="0", name=name, title=title, tags=[], blurb="", patch="16.10")
