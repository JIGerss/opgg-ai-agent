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


def test_parse_champion_details_from_datadragon_payload():
    payload = {
        "version": "16.10.1",
        "data": {
            "Ahri": {
                "id": "Ahri",
                "key": "103",
                "name": "Ahri",
                "title": "the Nine-Tailed Fox",
                "tags": ["Mage", "Assassin"],
                "blurb": "Ahri blurb.",
                "lore": "Ahri lore.",
                "allytips": ["Charm first."],
                "enemytips": ["Dodge charm."],
                "passive": {"name": "Essence Theft", "description": "Passive text."},
                "spells": [
                    {"id": "AhriOrbofDeception", "name": "Orb of Deception", "description": "Q text."},
                    {"id": "AhriFoxFire", "name": "Fox-Fire", "description": "W text."},
                    {"id": "AhriSeduce", "name": "Charm", "description": "E text."},
                    {"id": "AhriTumble", "name": "Spirit Rush", "description": "R text."},
                ],
            }
        },
    }

    details = DataDragonAdapter.parse_champion_details(payload, locale="en_US")

    assert len(details) == 1
    detail = details[0]
    assert detail.id == "Ahri"
    assert detail.locale == "en_US"
    assert detail.patch == "16.10.1"
    assert detail.passive.name == "Essence Theft"
    assert [ability.key for ability in detail.abilities] == ["Q", "W", "E", "R"]
    assert detail.abilities[2].name == "Charm"
    assert detail.ally_tips == ["Charm first."]
    assert detail.enemy_tips == ["Dodge charm."]


def test_parse_items_from_datadragon_payload_skips_hidden_or_empty_items():
    payload = {
        "version": "16.10.1",
        "data": {
            "1001": {
                "name": "Boots",
                "description": "<mainText>Move faster.</mainText>",
                "plaintext": "Slightly increases Move Speed",
                "gold": {"base": 300, "total": 300, "sell": 210, "purchasable": True},
                "tags": ["Boots"],
                "maps": {"11": True, "12": False},
                "into": ["3006"],
            },
            "9999": {"name": "", "description": "", "gold": {"purchasable": False}},
        },
    }

    items = DataDragonAdapter.parse_items(payload, locale="en_US")

    assert len(items) == 1
    item = items[0]
    assert item.id == "1001"
    assert item.name == "Boots"
    assert item.patch == "16.10.1"
    assert item.locale == "en_US"
    assert item.gold_total == 300
    assert item.gold_sell == 210
    assert item.purchasable is True
    assert item.maps == {"11": True, "12": False}
    assert item.from_items == []
    assert item.into_items == ["3006"]


def _champion(champion_id: str, name: str, title: str):
    from ingestion.models import Champion

    return Champion(id=champion_id, key="0", name=name, title=title, tags=[], blurb="", patch="16.10")
