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
    project_root = Path(__file__).resolve().parents[2]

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


def test_agent_tool_call_limit_defaults_to_five_and_can_be_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    monkeypatch.delenv("AGENT_MAX_TOOL_CALLS_PER_TOOL", raising=False)
    (tmp_path / ".env").write_text("", encoding="utf-8")

    assert Settings.from_env().agent_max_tool_calls_per_tool == 5

    (tmp_path / ".env").write_text("AGENT_MAX_TOOL_CALLS_PER_TOOL=3\n", encoding="utf-8")

    assert Settings.from_env().agent_max_tool_calls_per_tool == 3


def test_opgg_max_roles_per_champion_defaults_to_two_and_can_be_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    monkeypatch.delenv("OPGG_MAX_ROLES_PER_CHAMPION", raising=False)
    (tmp_path / ".env").write_text("", encoding="utf-8")

    assert Settings.from_env().opgg_max_roles_per_champion == 2

    (tmp_path / ".env").write_text("OPGG_MAX_ROLES_PER_CHAMPION=3\n", encoding="utf-8")

    assert Settings.from_env().opgg_max_roles_per_champion == 3


def test_rag_retrieval_settings_default_and_can_be_configured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOL_AGENT_ENV_FILE", raising=False)
    for key in [
        "RAG_CANDIDATE_LIMIT",
        "RAG_FINAL_LIMIT",
        "RAG_RRF_K",
        "RAG_BM25_WEIGHT",
        "RAG_VECTOR_WEIGHT",
        "RAG_RERANK_BASE_URL",
        "RAG_RERANK_MODEL",
        "RAG_RERANK_TOP_N",
        "RAG_RERANK_TIMEOUT_SECONDS",
    ]:
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text("", encoding="utf-8")

    defaults = Settings.from_env()
    assert defaults.rag_candidate_limit == 30
    assert defaults.rag_final_limit == 8
    assert defaults.rag_rrf_k == 60
    assert defaults.rag_bm25_weight == 1.0
    assert defaults.rag_vector_weight == 1.0
    assert defaults.rag_rerank_base_url is None
    assert defaults.rag_rerank_model is None
    assert defaults.rag_rerank_top_n == defaults.rag_final_limit
    assert defaults.rag_rerank_timeout_seconds == 10.0

    (tmp_path / ".env").write_text(
        "\n".join(
            [
                "RAG_CANDIDATE_LIMIT=42",
                "RAG_FINAL_LIMIT=12",
                "RAG_RRF_K=25",
                "RAG_BM25_WEIGHT=1.2",
                "RAG_VECTOR_WEIGHT=0.8",
                "RAG_RERANK_BASE_URL=http://127.0.0.1:8001/v1",
                "RAG_RERANK_MODEL=BAAI/bge-reranker-v2-m3",
                "RAG_RERANK_TOP_N=6",
                "RAG_RERANK_TIMEOUT_SECONDS=2.5",
            ]
        ),
        encoding="utf-8",
    )

    configured = Settings.from_env()
    assert configured.rag_candidate_limit == 42
    assert configured.rag_final_limit == 12
    assert configured.rag_rrf_k == 25
    assert configured.rag_bm25_weight == 1.2
    assert configured.rag_vector_weight == 0.8
    assert configured.rag_rerank_base_url == "http://127.0.0.1:8001/v1"
    assert configured.rag_rerank_model == "BAAI/bge-reranker-v2-m3"
    assert configured.rag_rerank_top_n == 6
    assert configured.rag_rerank_timeout_seconds == 2.5
