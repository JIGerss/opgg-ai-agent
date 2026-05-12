# OPGG AI Agent

Local stdio MCP server and LangChain agent for League of Legends meta questions. It stores Riot/Data Dragon static data and OP.GG-style Global Emerald+ snapshots in SQLite, builds local retrieval chunks, and exposes MCP tools, LangChain tools, and a command-line TUI for stats, builds, matchups, refreshes, and hybrid search.

## Setup

```powershell
python -m pip install -e .[dev]
```

Optional environment variables:

- `RIOT_API_KEY`: reserved for Riot API expansion. Data Dragon endpoints do not require it.
- `LOL_AGENT_DATA_DIR`: default `data`.
- `LOL_AGENT_SQLITE_PATH`: default `data/lol_meta.db`.
- `LOL_AGENT_VECTOR_INDEX_PATH`: default `data/vector_index.json`.
- `OPGG_URL_TEMPLATE`: default `https://www.op.gg/champions/{champion}/build/{role}`.
- `OPGG_CHAMPION_ROLES`: comma-separated manual refresh targets, for example `Ahri:mid,Aatrox:top`.
- `OPGG_TIER`: default `emerald_plus`.
- `OPGG_REGION`: default `global`.
- `OPENAI_API_KEY`: enables model-generated wording for `ask_lol_meta`.
- `OPENAI_MODEL`: required with `OPENAI_API_KEY`, for example an OpenAI model or compatible provider model name.
- `OPENAI_BASE_URL`: optional OpenAI-compatible API base URL. Defaults to `https://api.openai.com/v1`. A full `/chat/completions` endpoint also works.

The project automatically loads `.env` from the project root. Real process environment variables take precedence over values in `.env`.

## Run

```powershell
opgg-ai-agent
```

The default transport is stdio through the MCP Python SDK.

For the local command-line chat UI:

```powershell
opgg-ai-agent-tui
```

TUI commands:

- Ask normally by typing a question, for example `Ahri mid 胜率怎么样`.
- `/refresh [riot|opgg|all]`
- `/stats <champion> [role] [patch]`
- `/build <champion> <role> [patch]`
- `/matchup <champion> <opponent> <role> [patch]`
- `/search <query>`
- `/help`
- `/exit`

## Tools

- `refresh_data(source="riot" | "opgg" | "all")`
- `get_champion_stats(champion, role?, patch?)`
- `get_build_recommendation(champion, role, patch?)`
- `get_matchup(champion, opponent, role, patch?)`
- `ask_lol_meta(question)`
- `search_lol_knowledge(query, filters?)`

All successful answers include `patch`, `source`, `tier`, `region`, and `freshness` when a local snapshot is available.

`ask_lol_meta` uses a LangGraph workflow: structured data first, hybrid retrieval second, then optional LangChain model generation. When `OPENAI_API_KEY` and `OPENAI_MODEL` are configured, the workflow uses `langchain-openai` against the configured OpenAI-compatible base URL. If the model call fails or no model is configured, it returns the deterministic local fallback answer.

## LangChain

The `langchain_agent` package is the primary agent layer:

- `models`: builds a LangChain `ChatOpenAI` model from `.env`.
- `tools`: exposes local champion stats, builds, matchups, and knowledge search as LangChain tools.
- `workflow`: runs the LangGraph retrieval and answer-generation workflow used by `ask_lol_meta`.
- `mcp`: provides a local stdio MCP config and loader for `langchain-mcp-adapters`.

The existing MCP server and TUI remain stable entrypoints; they now call the LangChain workflow internally.
