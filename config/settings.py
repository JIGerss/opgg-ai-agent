from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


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
        load_dotenv(dotenv_path=Path(".env"), override=False)
        data_dir = Path(os.getenv("LOL_AGENT_DATA_DIR", "data"))
        return cls(
            data_dir=data_dir,
            sqlite_path=Path(os.getenv("LOL_AGENT_SQLITE_PATH", str(data_dir / "lol_meta.db"))),
            vector_index_path=Path(os.getenv("LOL_AGENT_VECTOR_INDEX_PATH", str(data_dir / "vector_index.json"))),
            riot_api_key=os.getenv("RIOT_API_KEY"),
            opgg_url_template=os.getenv("OPGG_URL_TEMPLATE", cls.opgg_url_template),
            opgg_tier=os.getenv("OPGG_TIER", cls.opgg_tier),
            opgg_region=os.getenv("OPGG_REGION", cls.opgg_region),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_base_url=os.getenv("OPENAI_BASE_URL"),
            openai_model=os.getenv("OPENAI_MODEL"),
        )
