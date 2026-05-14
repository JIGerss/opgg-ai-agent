from pathlib import Path

from config import Settings


def test_settings_loads_project_dotenv_without_setting_os_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    monkeypatch.delenv("LOL_AGENT_DATA_DIR", raising=False)
    monkeypatch.delenv("LOL_AGENT_SQLITE_PATH", raising=False)
    monkeypatch.delenv("LOL_AGENT_VECTOR_INDEX_PATH", raising=False)
    monkeypatch.delenv("LOL_AGENT_CHROMA_DIR", raising=False)
    monkeypatch.delenv("OPGG_CHAMPION_ROLES", raising=False)
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "LOL_AGENT_DATA_DIR=.local-data",
                "OPGG_TIER=diamond_plus",
                "OPGG_CHAMPION_ROLES=Ahri:mid,Aatrox:top",
                "OPGG_REFRESH_MODE=popular",
                "OPGG_MAX_TARGETS=12",
                "OPGG_DATA_SOURCE=web_then_mcp",
                "OPENAI_MODEL=local-meta-model",
                "OPENAI_EMBEDDING_BASE_URL=http://127.0.0.1:8000/v1",
                "OPENAI_EMBEDDING_API_KEY=local-bge-key",
                "OPENAI_EMBEDDING_MODEL=text-embedding-3-small",
                "LOL_AGENT_CHROMA_DIR=.local-data/chroma",
                "CHROMA_COLLECTION=lol-meta-test",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings.from_env()

    assert settings.data_dir == tmp_path / ".local-data"
    assert settings.sqlite_path == tmp_path / ".local-data/lol_meta.db"
    assert settings.opgg_tier == "diamond_plus"
    assert settings.opgg_champion_roles == [("Ahri", "mid"), ("Aatrox", "top")]
    assert settings.opgg_refresh_mode == "popular"
    assert settings.opgg_max_targets == 12
    assert settings.opgg_data_source == "web_then_mcp"
    assert settings.openai_model == "local-meta-model"
    assert settings.openai_embedding_base_url == "http://127.0.0.1:8000/v1"
    assert settings.openai_embedding_api_key == "local-bge-key"
    assert settings.openai_embedding_model == "text-embedding-3-small"
    assert settings.chroma_dir == tmp_path / ".local-data/chroma"
    assert settings.chroma_collection == "lol-meta-test"


def test_settings_can_load_project_root_dotenv_when_started_outside_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    monkeypatch.delenv("LOL_AGENT_DATA_DIR", raising=False)
    monkeypatch.delenv("LOL_AGENT_SQLITE_PATH", raising=False)
    monkeypatch.delenv("LOL_AGENT_VECTOR_INDEX_PATH", raising=False)
    monkeypatch.delenv("LOL_AGENT_CHROMA_DIR", raising=False)
    monkeypatch.delenv("OPENAI_EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_EMBEDDING_MODEL", raising=False)

    settings = Settings.from_env()
    project_root = Path(__file__).resolve().parents[1]

    assert settings.sqlite_path == project_root / "data/lol_meta.db"
    assert settings.vector_index_path == project_root / "data/vector_index.json"
    assert settings.chroma_dir == project_root / "data/chroma"
    assert settings.openai_embedding_base_url == "http://127.0.0.1:8000/v1"
    assert settings.openai_embedding_model == "bge-m3"


def test_real_environment_overrides_dotenv_values(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    monkeypatch.setenv("OPGG_TIER", "master_plus")
    (tmp_path / ".env").write_text("OPGG_TIER=diamond_plus\n", encoding="utf-8")

    settings = Settings.from_env()

    assert settings.opgg_tier == "master_plus"


def test_opgg_champion_roles_ignores_malformed_entries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    monkeypatch.delenv("OPGG_CHAMPION_ROLES", raising=False)
    (tmp_path / ".env").write_text("OPGG_CHAMPION_ROLES=Ahri:mid,bad-entry,Fiora:top\n", encoding="utf-8")

    settings = Settings.from_env()

    assert settings.opgg_champion_roles == [("Ahri", "mid"), ("Fiora", "top")]


def test_bge_m3_embedding_config_defaults_dummy_key_for_local_services(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    monkeypatch.delenv("OPENAI_EMBEDDING_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "OPENAI_EMBEDDING_BASE_URL=http://127.0.0.1:8000/v1/embeddings",
                "OPENAI_EMBEDDING_MODEL=bge-m3",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings.from_env()

    assert settings.openai_embedding_base_url == "http://127.0.0.1:8000/v1/embeddings"
    assert settings.openai_embedding_api_key == "dummy"
    assert settings.openai_embedding_model == "bge-m3"


def test_opgg_data_source_defaults_to_mcp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    monkeypatch.delenv("OPGG_DATA_SOURCE", raising=False)
    (tmp_path / ".env").write_text("", encoding="utf-8")

    settings = Settings.from_env()

    assert settings.opgg_data_source == "mcp"
