from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    sqlite_path: Path = Path("data/lol_meta.db")
    vector_index_path: Path = Path("data/vector_index.json")
    chroma_dir: Path = Path("data/chroma")
    chroma_collection: str = "lol_meta_chunks"
    riot_api_key: str | None = None
    riot_locales: tuple[str, ...] = ("zh_CN",)
    opgg_url_template: str = "https://www.op.gg/champions/{champion}/build/{role}"
    opgg_champion_roles: list[tuple[str, str]] | None = None
    opgg_refresh_mode: str = "manual"
    opgg_max_targets: int = 30
    opgg_max_roles_per_champion: int = 2
    opgg_tier: str = "emerald_plus"
    opgg_region: str = "global"
    opgg_mcp_url: str = "https://mcp-api.op.gg/mcp"
    opgg_mcp_lang: str = "zh_CN"
    opgg_mcp_enabled: bool = True
    opgg_data_source: str = "mcp"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_model: str | None = None
    openai_embedding_api_key: str | None = None
    openai_embedding_base_url: str | None = None
    openai_embedding_model: str | None = None
    agent_max_tool_calls_per_tool: int = 5
    rag_candidate_limit: int = 30
    rag_final_limit: int = 8
    rag_rrf_k: int = 60
    rag_bm25_weight: float = 1.0
    rag_vector_weight: float = 1.0
    rag_rerank_base_url: str | None = None
    rag_rerank_model: str | None = None
    rag_rerank_top_n: int = 8
    rag_rerank_timeout_seconds: float = 10.0

    @classmethod
    def from_env(cls) -> "Settings":
        dotenv_path = _find_dotenv()
        dotenv_base = dotenv_path.parent
        config = _merged_env(dotenv_path)
        data_dir = _path_from_config(config, "LOL_AGENT_DATA_DIR", "data", dotenv_base)
        rag_final_limit = _parse_int(config.get("RAG_FINAL_LIMIT"), cls.rag_final_limit)
        return cls(
            data_dir=data_dir,
            sqlite_path=_path_from_config(config, "LOL_AGENT_SQLITE_PATH", data_dir / "lol_meta.db", dotenv_base),
            vector_index_path=_path_from_config(config, "LOL_AGENT_VECTOR_INDEX_PATH", data_dir / "vector_index.json", dotenv_base),
            chroma_dir=_path_from_config(config, "LOL_AGENT_CHROMA_DIR", data_dir / "chroma", dotenv_base),
            chroma_collection=config.get("CHROMA_COLLECTION") or cls.chroma_collection,
            riot_api_key=config.get("RIOT_API_KEY"),
            riot_locales=_parse_csv_tuple(config.get("RIOT_LOCALES"), cls.riot_locales),
            opgg_url_template=config.get("OPGG_URL_TEMPLATE") or cls.opgg_url_template,
            opgg_champion_roles=_parse_champion_roles(config.get("OPGG_CHAMPION_ROLES")),
            opgg_refresh_mode=config.get("OPGG_REFRESH_MODE") or cls.opgg_refresh_mode,
            opgg_max_targets=_parse_int(config.get("OPGG_MAX_TARGETS"), cls.opgg_max_targets),
            opgg_max_roles_per_champion=_parse_int(
                config.get("OPGG_MAX_ROLES_PER_CHAMPION"),
                cls.opgg_max_roles_per_champion,
            ),
            opgg_tier=config.get("OPGG_TIER") or cls.opgg_tier,
            opgg_region=config.get("OPGG_REGION") or cls.opgg_region,
            opgg_mcp_url=config.get("OPGG_MCP_URL") or cls.opgg_mcp_url,
            opgg_mcp_lang=config.get("OPGG_MCP_LANG") or cls.opgg_mcp_lang,
            opgg_mcp_enabled=_parse_bool(config.get("OPGG_MCP_ENABLED"), cls.opgg_mcp_enabled),
            opgg_data_source=_parse_opgg_data_source(config.get("OPGG_DATA_SOURCE") or cls.opgg_data_source),
            openai_api_key=config.get("OPENAI_API_KEY"),
            openai_base_url=config.get("OPENAI_BASE_URL"),
            openai_model=config.get("OPENAI_MODEL"),
            openai_embedding_api_key=config.get("OPENAI_EMBEDDING_API_KEY") or "dummy",
            openai_embedding_base_url=config.get("OPENAI_EMBEDDING_BASE_URL"),
            openai_embedding_model=config.get("OPENAI_EMBEDDING_MODEL"),
            agent_max_tool_calls_per_tool=_parse_int(config.get("AGENT_MAX_TOOL_CALLS_PER_TOOL"), cls.agent_max_tool_calls_per_tool),
            rag_candidate_limit=_parse_int(config.get("RAG_CANDIDATE_LIMIT"), cls.rag_candidate_limit),
            rag_final_limit=rag_final_limit,
            rag_rrf_k=_parse_int(config.get("RAG_RRF_K"), cls.rag_rrf_k),
            rag_bm25_weight=_parse_float(config.get("RAG_BM25_WEIGHT"), cls.rag_bm25_weight),
            rag_vector_weight=_parse_float(config.get("RAG_VECTOR_WEIGHT"), cls.rag_vector_weight),
            rag_rerank_base_url=config.get("RAG_RERANK_BASE_URL") or cls.rag_rerank_base_url,
            rag_rerank_model=config.get("RAG_RERANK_MODEL") or cls.rag_rerank_model,
            rag_rerank_top_n=_parse_int(config.get("RAG_RERANK_TOP_N"), rag_final_limit),
            rag_rerank_timeout_seconds=_parse_float(
                config.get("RAG_RERANK_TIMEOUT_SECONDS"),
                cls.rag_rerank_timeout_seconds,
            ),
        )


def _find_dotenv() -> Path:
    explicit = os.environ.get("LOL_AGENT_ENV_FILE")
    if explicit:
        return Path(explicit).expanduser().resolve()

    cwd_dotenv = Path.cwd() / ".env"
    if cwd_dotenv.exists():
        return cwd_dotenv.resolve()

    return Path(__file__).resolve().parents[1] / ".env"


def _merged_env(dotenv_path: Path) -> dict[str, str]:
    dotenv_config = {key: value for key, value in dotenv_values(dotenv_path).items() if value is not None}
    return {**dotenv_config, **os.environ}


def _path_from_config(config: dict[str, str], key: str, default: str | Path, dotenv_base: Path) -> Path:
    raw = config.get(key)
    path = Path(raw) if raw else Path(default)
    if path.is_absolute() or key in os.environ:
        return path
    return dotenv_base / path


def _parse_champion_roles(raw: str | None) -> list[tuple[str, str]]:
    targets: list[tuple[str, str]] = []
    for item in (raw or "").split(","):
        champion, separator, role = item.partition(":")
        if separator and champion.strip() and role.strip():
            targets.append((champion.strip(), role.strip()))
    return targets


def _parse_csv_tuple(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if raw is None:
        return default
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    return values or default


def _parse_int(raw: str | None, default: int) -> int:
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


def _parse_float(raw: str | None, default: float) -> float:
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        return default


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _parse_opgg_data_source(raw: str) -> str:
    value = raw.strip().lower().replace("-", "_")
    return value if value in {"mcp", "web", "web_then_mcp"} else "mcp"
