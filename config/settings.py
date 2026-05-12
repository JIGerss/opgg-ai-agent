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
    riot_api_key: str | None = None
    opgg_url_template: str = "https://www.op.gg/champions/{champion}/build/{role}"
    opgg_tier: str = "emerald_plus"
    opgg_region: str = "global"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_model: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        config = _merged_env(Path(".env"))
        data_dir = Path(config.get("LOL_AGENT_DATA_DIR") or "data")
        return cls(
            data_dir=data_dir,
            sqlite_path=Path(config.get("LOL_AGENT_SQLITE_PATH") or str(data_dir / "lol_meta.db")),
            vector_index_path=Path(config.get("LOL_AGENT_VECTOR_INDEX_PATH") or str(data_dir / "vector_index.json")),
            riot_api_key=config.get("RIOT_API_KEY"),
            opgg_url_template=config.get("OPGG_URL_TEMPLATE") or cls.opgg_url_template,
            opgg_tier=config.get("OPGG_TIER") or cls.opgg_tier,
            opgg_region=config.get("OPGG_REGION") or cls.opgg_region,
            openai_api_key=config.get("OPENAI_API_KEY"),
            openai_base_url=config.get("OPENAI_BASE_URL"),
            openai_model=config.get("OPENAI_MODEL"),
        )


def _merged_env(dotenv_path: Path) -> dict[str, str]:
    dotenv_config = {key: value for key, value in dotenv_values(dotenv_path).items() if value is not None}
    return {**dotenv_config, **os.environ}
