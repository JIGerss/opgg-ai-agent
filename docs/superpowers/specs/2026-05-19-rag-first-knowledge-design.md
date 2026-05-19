# RAG-First LoL Knowledge Design

Date: 2026-05-19

## Goal

The system will move from structured lookup as the default answer path to a pure RAG-first knowledge path. All normal user answers should be grounded in retrieved `document_chunks`. Structured data remains in SQLite because it is still useful as import material, refresh state, graph data, and explicit tool-call output, but it must not be used automatically by the default `ask_lol_meta` path.

The first implementation phase imports official Data Dragon champion and item knowledge, converts existing OP.GG snapshots into higher-quality Chinese chunks, and keeps future League Universe long-form lore as an extension point.

## Confirmed Product Decisions

- Default answers are pure RAG.
- `ask_lol_meta(question)` does not call `parse_question()`.
- `ask_lol_meta(question)` does not call `answer_structured()`.
- The default answer context contains retrieved chunks only.
- Structured champion stats, builds, and matchups remain available through explicit MCP and LangChain tools.
- Data Dragon champion and item knowledge is imported as chunks.
- OP.GG snapshots are still stored structurally, then converted into chunks for retrieval.
- Hero long stories from League Universe are not imported in the first phase, but the metadata model leaves room for them.

## Architecture

The central concept is a unified knowledge document layer implemented through the existing `document_chunks` table. Each imported knowledge source writes searchable, readable chunks with consistent metadata. The retriever searches those chunks through BM25 and vector similarity. The workflow passes the retrieved chunks to the model or local fallback.

SQLite structured tables are not removed. They remain responsible for OP.GG snapshot persistence, refresh status, graph edges, aliases, and explicit tools. They are not allowed to short-circuit the normal answer path.

The first-phase source types are:

- `datadragon_champion`: champion profile, title, tags, blurb, lore, passive, abilities, ally tips, and enemy tips.
- `datadragon_item`: item name, description, plain text, price, tags, maps, build path, and build targets.
- `opgg_snapshot`: role-specific stats, item builds, runes, skill order, and matchups.
- `future_lore`: reserved for later long-form story imports.

## Data Models

`ingestion.models` should add small typed models for Data Dragon knowledge:

- `ChampionDetail`: id, key, name, title, tags, blurb, lore, ally tips, enemy tips, passive, abilities, patch, locale.
- `ChampionAbility`: key, name, description.
- `Item`: id, name, description, plaintext, gold fields, tags, maps, from item ids, into item ids, patch, locale.

`ChampionSnapshot` remains the OP.GG source model. It is not the primary answer model.

`DocumentChunk` remains the common retrieval unit. Its metadata should be normalized enough that all source types can coexist:

- `source_type`
- `section`
- `patch`
- `source`
- `freshness`
- `locale`
- `champion_id`
- `champion`
- `champion_aliases`
- `role`
- `role_label`
- `opponent_id`
- `opponent`
- `item_id`
- `item_name`

Only relevant metadata keys need to be present on each chunk. Values should stay simple strings so Chroma filters continue to work.

## Chunking

`ingestion.chunker` becomes a multi-source chunk builder:

- `build_chunks_for_snapshot(snapshot, champion_label=None, aliases=None)`
- `build_chunks_for_champion_detail(detail, aliases=None)`
- `build_chunks_for_item(item, aliases=None)`

Chunks must be readable Chinese fact snippets, not raw JSON. Each snippet should include enough lexical anchors to retrieve without query parsing, such as Chinese champion name, title, English champion id, item name, role label, patch, and source. This is important because the main answer path will send the raw user question directly to retrieval.

Example chunk sections:

- `profile`: champion identity, title, tags, and short summary.
- `lore`: Data Dragon lore or blurb.
- `passive`: passive name and description.
- `ability`: Q/W/E/R skill name and description.
- `tips`: ally and enemy tips.
- `item`: item description, price, tags, and build path.
- `stats`: OP.GG win rate, pick rate, ban rate, games, patch, tier, and region.
- `build`: OP.GG item build.
- `runes`: OP.GG rune page.
- `skills`: OP.GG skill order.
- `matchup`: OP.GG matchup result.

## Data Dragon Ingestion

`ingestion.riot.DataDragonAdapter` should be extended with:

- `fetch_champion_details(locale="zh_CN", patch=None)`
- `fetch_items(locale="zh_CN", patch=None)`
- parsing helpers for champion detail JSON
- parsing helpers for item JSON

The existing alias import continues for `zh_CN` champion names and titles. Item aliases can be added as `entity_type="item"` in `entity_aliases` if the first implementation needs explicit item lookup tools. Otherwise item names in chunk text are enough for default RAG.

## Refresh Flow

`RefreshPipeline.refresh()` runs independent source stages:

1. Fetch Data Dragon champion details, update champion aliases, generate champion chunks, and upsert chunks.
2. Fetch Data Dragon items, generate item chunks, and upsert chunks.
3. Resolve OP.GG targets, fetch snapshots, store snapshots, generate OP.GG chunks, and upsert chunks.

Failures are isolated by source. A Data Dragon champion failure should not stop items or OP.GG. A Data Dragon item failure should not stop OP.GG. An OP.GG target failure should not delete an older successful snapshot or unrelated chunks.

Refresh results should include counts such as:

- `datadragon_aliases`
- `datadragon_champion_chunks`
- `datadragon_item_chunks`
- `opgg_targets`
- `opgg_snapshots`
- `opgg_chunks`
- `opgg_failures`
- `errors`

## Rebuild Index Flow

`rebuild_vector_index()` should treat SQLite `document_chunks` as the source of truth for Chroma rebuilds. It must not call `replace_chunks()` in a way that deletes Data Dragon chunks.

If OP.GG chunks need regeneration from stored snapshots, that regeneration should replace only OP.GG snapshot chunks or upsert over matching OP.GG ids. It must preserve Data Dragon champion and item chunks.

When Chroma embeddings are unavailable, SQLite chunks and the local lexical fallback still work.

## Retrieval Flow

`HybridRetriever.search(query, filters=None, limit=5)` remains the main retrieval API. For default `ask_lol_meta`, filters are not generated automatically.

Default search behavior:

1. Use the raw user question.
2. Run BM25 over all matching chunks.
3. Run vector search over all matching chunks.
4. Fuse results.
5. Return chunks and metadata.

Explicit filters remain supported for MCP tools, TUI `/search`, tests, and future advanced commands. Query parsing can stay in the repository for older structured tools or explicit filtered search, but it must not be part of the default RAG answer path.

Graph expansion can remain disabled in the default path until chunk text quality is strong enough. If retained, it should not depend on automatic query parsing.

## Answer Workflow

`LangChainLolWorkflow` changes to a simpler graph:

1. `retrieve`: call `retriever.search(question)`.
2. `generate`: answer from chunks through the model, or use local fallback.

The workflow should no longer contain `structured_lookup` as a default node. Response payloads should use RAG modes such as:

- `hybrid`
- `hybrid_react`

They should not use:

- `structured`
- `structured_hybrid`

In ReAct mode, the agent may call tools such as `get_champion_stats`, `get_matchup`, `find_matchups`, or future `get_item` when it wants to verify exact numbers. Tool results are auxiliary evidence. They do not replace the retrieved chunk context.

The system prompt should clearly say:

- Answer in Chinese.
- Use retrieved local knowledge chunks first.
- Do not invent when chunks are missing.
- Mention patch, source, and freshness when chunk metadata provides them.
- Use tools only for explicit numeric verification or structured lookup.

## Local Fallback

When no model is configured or generation fails, fallback should summarize the top chunks. It must not call structured lookup. If there are no chunks, it should say that the local knowledge base has no matching content and suggest refreshing or rebuilding the index.

## Error Handling

Refresh errors should be source-scoped and recorded in the refresh result:

- Champion detail fetch failure: record and continue.
- Item fetch failure: record and continue.
- OP.GG target failure: record and continue.
- Chunk generation failure: record the source type and entity id, then continue when possible.
- Chroma failure: return an index rebuild error, but keep SQLite chunks available.

Answer errors should be conservative:

- No chunks: say the local knowledge base lacks matching evidence.
- Mixed versions or sources: mention the source and patch shown by chunk metadata.
- Tool failure in ReAct mode: continue with RAG chunks if available.

## Testing Plan

Chunker tests:

- Champion details generate `profile`, `lore`, `passive`, `ability`, and `tips` chunks.
- Items generate `item` chunks with `item_id`, `item_name`, `source_type`, `patch`, and `locale`.
- OP.GG snapshot chunks use unified metadata and readable Chinese text.

Refresh tests:

- Refresh imports Data Dragon champion chunks.
- Refresh imports Data Dragon item chunks.
- Data Dragon champion failure does not stop item or OP.GG stages.
- Data Dragon item failure does not stop OP.GG.
- OP.GG refresh does not delete Data Dragon chunks.
- Refresh result exposes source-specific chunk counts.

Workflow tests:

- `ask_lol_meta` does not call `answer_structured()`.
- `ask_lol_meta` does not call `parse_question()`.
- RAG mode is `hybrid` or `hybrid_react`, never `structured`.
- No-model fallback is based only on chunks.
- ReAct still exposes structured tools.

Retrieval and storage tests:

- `search_lol_knowledge` finds champion ability chunks.
- `search_lol_knowledge` finds item chunks.
- `search_lol_knowledge` finds OP.GG build and matchup chunks.
- `rebuild_vector_index` uses existing `document_chunks` and preserves non-OP.GG chunks.

## Implementation Order

1. Add Data Dragon champion detail and item models plus parser tests.
2. Add champion and item chunk builders.
3. Extend refresh to import Data Dragon chunks while preserving existing OP.GG behavior.
4. Change vector rebuild to use stored chunks as source of truth.
5. Simplify workflow to retrieve then generate.
6. Keep structured tools working for explicit tool calls.
7. Update README commands and behavior notes.

## Out Of Scope

- League Universe long-form story scraping.
- Web article ingestion.
- Automatic query parsing in the default answer path.
- Deleting structured SQLite tables.
- Replacing BM25 or Chroma with a new retrieval engine.
