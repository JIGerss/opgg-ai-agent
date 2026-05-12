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
