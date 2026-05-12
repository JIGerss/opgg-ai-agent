from pathlib import Path

from config import Settings


def test_settings_loads_project_dotenv_without_setting_os_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_DATA_DIR", raising=False)
    monkeypatch.delenv("OPGG_CHAMPION_ROLES", raising=False)
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "LOL_AGENT_DATA_DIR=.local-data",
                "OPGG_TIER=diamond_plus",
                "OPENAI_MODEL=local-meta-model",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings.from_env()

    assert settings.data_dir == Path(".local-data")
    assert settings.sqlite_path == Path(".local-data/lol_meta.db")
    assert settings.opgg_tier == "diamond_plus"
    assert settings.openai_model == "local-meta-model"


def test_real_environment_overrides_dotenv_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPGG_TIER", "master_plus")
    (tmp_path / ".env").write_text("OPGG_TIER=diamond_plus\n", encoding="utf-8")

    settings = Settings.from_env()

    assert settings.opgg_tier == "master_plus"
