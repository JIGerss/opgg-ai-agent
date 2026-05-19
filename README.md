# OPGG AI Agent

Local stdio MCP server and LangChain agent for League of Legends meta questions. It imports zh_CN Data Dragon champion and item knowledge plus OP.GG-style Global Emerald+ snapshots, turns them into local retrieval chunks, and exposes MCP tools, LangChain tools, and a Textual TUI for stats, builds, matchups, refreshes, and hybrid search.

## Setup

```powershell
python -m pip install -e .[dev]
```

Optional environment variables:

- `RIOT_API_KEY`: reserved for Riot API expansion. Data Dragon endpoints do not require it.
- Data Dragon refresh uses `zh_CN` champion and item data. The local alias table stores Chinese champion aliases only; English Riot/Data Dragon IDs remain internal `champion_id` keys.
- `LOL_AGENT_DATA_DIR`: default `data`.
- `LOL_AGENT_SQLITE_PATH`: default `data/lol_meta.db`.
- `LOL_AGENT_VECTOR_INDEX_PATH`: default `data/vector_index.json`.
- `LOL_AGENT_CHROMA_DIR`: default `data/chroma`.
- `CHROMA_COLLECTION`: default `lol_meta_chunks`.
- `OPGG_URL_TEMPLATE`: default `https://www.op.gg/champions/{champion}/build/{role}`.
- `OPGG_CHAMPION_ROLES`: comma-separated manual refresh targets, for example `Ahri:mid,Aatrox:top`.
- `OPGG_REFRESH_MODE`: `manual`, `popular`, or `all`. `manual` uses `OPGG_CHAMPION_ROLES`; `popular` uses a conservative built-in champion/role target list.
- `OPGG_MAX_TARGETS`: caps OP.GG batch refresh targets for `manual` and `popular` refreshes. Default `30`. `all` refreshes all champion-role candidates unless a `/refresh --all --limit N` limit is provided.
- `OPGG_MAX_ROLES_PER_CHAMPION`: when using `OPGG_REFRESH_MODE=all` or `/refresh --all`, keep only the top N roles per champion by OP.GG pick rate. Default `2`.
- `OPGG_TIER`: default `emerald_plus`.
- `OPGG_REGION`: default `global`.
- `OPGG_DATA_SOURCE`: `mcp`, `web`, or `web_then_mcp`. Default `mcp` uses the OP.GG MCP endpoint as the primary data source and avoids hitting WAF-protected champion pages during refresh.
- `OPGG_MCP_URL`: default `https://mcp-api.op.gg/mcp`.
- `OPGG_MCP_LANG`: default `zh_CN`.
- `OPGG_MCP_ENABLED`: default `true`. Set `false` only when using `OPGG_DATA_SOURCE=web`.
- `OPENAI_API_KEY`: enables model-generated wording for `ask_lol_meta`.
- `OPENAI_MODEL`: required with `OPENAI_API_KEY`, for example an OpenAI model or compatible provider model name.
- `OPENAI_BASE_URL`: optional OpenAI-compatible chat API base URL. Defaults to `https://api.openai.com/v1`. A full `/chat/completions` endpoint also works.
- `OPENAI_EMBEDDING_BASE_URL`: OpenAI-compatible embedding API base URL for local BGE-M3, for example `http://127.0.0.1:8000/v1`.
- `OPENAI_EMBEDDING_MODEL`: embedding model name, for example `bge-m3` or the exact name your local service exposes.
- `OPENAI_EMBEDDING_API_KEY`: embedding API key. Use `dummy` when the local service does not validate keys.
- `AGENT_MAX_TOOL_CALLS_PER_TOOL`: hard per-turn cap for each model-visible ReAct tool. Default `5`.
- `RAG_CANDIDATE_LIMIT`: per-retriever candidate count before hybrid fusion. Default `30`.
- `RAG_FINAL_LIMIT`: default number of chunks returned when a caller does not pass an explicit limit. Default `8`.
- `RAG_RRF_K`: Reciprocal Rank Fusion smoothing constant. Larger values reduce the gap between adjacent ranks. Default `60`.
- `RAG_BM25_WEIGHT`: BM25 contribution weight in RRF fusion. Default `1.0`.
- `RAG_VECTOR_WEIGHT`: vector-search contribution weight in RRF fusion. Default `1.0`.
- `RAG_RERANK_BASE_URL`: optional OpenAI/vLLM-compatible rerank API base URL, for example `http://127.0.0.1:8001/v1`. Leave unset to use RRF ordering only.
- `RAG_RERANK_MODEL`: optional reranker model name, for example `BAAI/bge-reranker-v2-m3`. Reranking is enabled only when both base URL and model are set.
- `RAG_RERANK_TOP_N`: number of fused candidates requested from the reranker. Defaults to `RAG_FINAL_LIMIT`.
- `RAG_RERANK_TIMEOUT_SECONDS`: HTTP timeout for the local reranker. Default `10`.

The project automatically loads `.env` from the project root. Real process environment variables take precedence over values in `.env`.

## Run

```powershell
opgg-ai-agent
```

The default transport is stdio through the MCP Python SDK.

For the local Textual chat UI:

```powershell
opgg-ai-agent-tui
```

The TUI shows a scrollable chat feed with a fixed command input at the bottom. Natural-language answers are rendered as Markdown. Retrieval, structured data, tool calls, tool results, and metadata are shown as collapsed detail panels so the final answer stays separate from process output.

TUI commands:

- Ask normally by typing a Chinese question, for example `阿狸中单胜率怎么样`.
- `/refresh [--popular|--all] [--limit N]`
- `/refresh-status`
- `/rebuild-index`
- `/stats <champion> [role] [patch]`
- `/matchup <champion> <opponent> <role> [patch]`
- `/search <query>`
- `/help`
- `/exit`

`/search` shows retrieval source and score in an expandable retrieval detail panel.

Typical local RAG flow:

```powershell
opgg-ai-agent-tui
> /refresh
> /rebuild-index
> /search 上单盖伦出什么？
> 上单盖伦出什么？
```

`/refresh` first imports zh_CN Data Dragon champion details and item knowledge as RAG chunks, then stores OP.GG snapshots and OP.GG chunks in SQLite according to `OPGG_REFRESH_MODE` / `OPGG_CHAMPION_ROLES`. `/rebuild-index` rebuilds the local Chroma collection from SQLite chunks using the configured BGE-M3 OpenAI-compatible embedding service.

For a conservative batch import, run:

```powershell
opgg-ai-agent-tui
> /refresh --popular --limit 30
> /refresh-status
> /rebuild-index
```

Each champion/role target is recorded independently. A failed OP.GG target does not delete older successful snapshots and does not stop the rest of the batch.

## BGE-M3 vLLM Service

This repo includes WSL helper scripts for serving BGE-M3 through vLLM's OpenAI-compatible embeddings API. The scripts target Windows + WSL2 + NVIDIA GPU and install vLLM into a WSL conda environment instead of the Windows Python 3.13 environment.

Install vLLM inside the existing WSL conda environment named `python3`:

```powershell
.\scripts\vllm\install_bge_m3_wsl.ps1
```

The install script does not create conda environments. It defaults to the CUDA 13.0 `cu130` vLLM wheel and PyTorch CUDA 13.0 index. To target a different existing conda environment, pass `-CondaEnv <name>`. To override the CUDA wheel family, pass `-CudaVersion <version>`, for example `-CudaVersion 129`.

Start the BGE-M3 service in the background:

```powershell
.\scripts\vllm\start_bge_m3_wsl.ps1
```

Check the embedding endpoint:

```powershell
.\scripts\vllm\healthcheck_bge_m3.ps1
```

Then configure `.env`:

```env
OPENAI_EMBEDDING_BASE_URL=http://127.0.0.1:8000/v1
OPENAI_EMBEDDING_MODEL=bge-m3
OPENAI_EMBEDDING_API_KEY=dummy
```

After OP.GG data is refreshed, run `/rebuild-index` in the TUI or call the `rebuild_vector_index()` MCP tool to populate Chroma with BGE-M3 vectors.

## BGE Reranker vLLM Service

Hybrid retrieval can optionally rerank the BM25 + Chroma RRF candidate pool through a local vLLM/OpenAI-style `/v1/rerank` endpoint. If the reranker is not configured or the HTTP call fails, search silently falls back to the original RRF order.

Example `.env`:

```env
RAG_RERANK_BASE_URL=http://127.0.0.1:8001/v1
RAG_RERANK_MODEL=BAAI/bge-reranker-v2-m3
RAG_RERANK_TOP_N=8
RAG_RERANK_TIMEOUT_SECONDS=10
```

The request body uses `model`, `query`, `documents`, and `top_n`; responses are read from `results[].index` and `results[].relevance_score`.

## Tools

- `refresh_status()`
- `rebuild_vector_index()`
- `get_champion_stats(champion, role?, patch?)`
- `get_matchup(champion, opponent, role, patch?)`
- `get_datadragon_champion(champion, patch?)`
- `ask_lol_meta(question)`
- `search_lol_knowledge(query, filters?)`

Refresh is intentionally a local manual operation through the TUI/CLI (`/refresh [--popular|--all] [--limit N]`) rather than an MCP tool.

Answers include `patch`, `source`, and `freshness` from the top retrieved chunk when that metadata is available. OP.GG chunks also carry `tier` and `region`.

`ask_lol_meta` uses a pure RAG-first LangGraph workflow: the raw user question goes directly to BM25 + Chroma hybrid retrieval over SQLite `document_chunks`, then optional LangChain model generation. Hybrid retrieval uses weighted Reciprocal Rank Fusion (RRF), so BM25 and vector results are combined by rank instead of incomparable raw scores. It does not automatically parse the question or short-circuit to structured SQLite answers. The model-visible ReAct tools are limited to single-champion stats lookup and knowledge search, with `AGENT_MAX_TOOL_CALLS_PER_TOOL` enforcing a hard per-turn cap for each tool. Admin/index tools, matchup lookup, and Data Dragon direct lookup remain MCP/local capabilities rather than model tools. If the model call fails or no model is configured, it returns a deterministic fallback based only on retrieved chunks.

## LangChain

The `langchain_agent` package is the primary agent layer:

- `models`: builds a LangChain `ChatOpenAI` model from `.env`.
- `tools`: exposes only model-safe local champion stats and knowledge search as LangChain/ReAct tools.
- `workflow`: runs the LangGraph retrieval and answer-generation workflow used by `ask_lol_meta`.
- `mcp`: provides a local stdio MCP config and loader for `langchain-mcp-adapters`.

The existing MCP server and TUI remain stable entrypoints; they now call the LangChain workflow internally.
