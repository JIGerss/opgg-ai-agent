# RAG-First Knowledge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make normal LoL answers use pure RAG chunks while importing Data Dragon champion and item knowledge into the local knowledge base.

**Architecture:** Data Dragon and OP.GG sources all produce unified `DocumentChunk` records. The workflow retrieves chunks directly from the raw user question and only uses structured stats/matchups through explicit tools.

**Tech Stack:** Python 3.11, pytest, SQLite, local JSON vector fallback, optional Chroma/LangChain.

---

### Task 1: Data Dragon Models And Parsers

**Files:**
- Modify: `ingestion/models.py`
- Modify: `ingestion/riot.py`
- Test: `tests/test_riot_adapter.py`

- [ ] Add failing tests for parsing champion details and items from Data Dragon-style payloads.
- [ ] Run `pytest tests/test_riot_adapter.py -v` and verify the new tests fail because the parser APIs do not exist.
- [ ] Add `ChampionAbility`, `ChampionDetail`, and `Item` dataclasses.
- [ ] Add `DataDragonAdapter.parse_champion_details()`, `parse_items()`, `fetch_champion_details()`, and `fetch_items()`.
- [ ] Run `pytest tests/test_riot_adapter.py -v` and verify the parser tests pass.

### Task 2: Unified Chunk Builders

**Files:**
- Modify: `ingestion/chunker.py`
- Test: `tests/test_chunker.py`

- [ ] Add failing tests for champion detail chunks, item chunks, and OP.GG snapshot chunk metadata.
- [ ] Run `pytest tests/test_chunker.py -v` and verify the new tests fail for missing chunk builders or metadata.
- [ ] Implement `build_chunks_for_champion_detail()` and `build_chunks_for_item()`.
- [ ] Update `build_chunks_for_snapshot()` to include `source_type`, `locale`, and lexical anchors.
- [ ] Run `pytest tests/test_chunker.py -v` and verify the chunk tests pass.

### Task 3: Refresh Pipeline Imports Knowledge Chunks

**Files:**
- Modify: `ingestion/pipeline.py`
- Test: `tests/test_refresh_pipeline.py`

- [ ] Add failing tests showing refresh imports champion chunks, imports item chunks, and continues when one Data Dragon stage fails.
- [ ] Run `pytest tests/test_refresh_pipeline.py -v` and verify the new tests fail because refresh does not import these chunks.
- [ ] Extend `RefreshResult` with Data Dragon chunk counts and OP.GG chunk counts.
- [ ] Update `RefreshPipeline.refresh()` to fetch champion details, item data, and OP.GG snapshots as isolated stages.
- [ ] Run `pytest tests/test_refresh_pipeline.py -v` and verify the refresh tests pass.

### Task 4: Preserve Knowledge During Vector Rebuild

**Files:**
- Modify: `mcp_server/tools.py`
- Modify: `storage/sqlite_store.py`
- Test: `tests/test_mcp_tools.py`
- Test: `tests/test_storage_and_retrieval.py`

- [ ] Add a failing test showing rebuild does not delete Data Dragon chunks.
- [ ] Run the focused test and verify it fails because rebuild replaces chunks from snapshots.
- [ ] Add store helpers for deleting or replacing chunks by `source_type` only if needed.
- [ ] Update rebuild to use existing `document_chunks` as the source of truth.
- [ ] Run the focused tests and verify they pass.

### Task 5: Pure RAG Workflow

**Files:**
- Modify: `langchain_agent/workflow.py`
- Test: `tests/test_langchain_agent.py`

- [ ] Add failing tests showing `ask_lol_meta()` does not call `parse_question()` or `answer_structured()`.
- [ ] Run `pytest tests/test_langchain_agent.py -v` and verify the tests fail on the current structured path.
- [ ] Simplify the workflow graph to retrieve then generate.
- [ ] Ensure fallback summaries use only chunks.
- [ ] Run `pytest tests/test_langchain_agent.py -v` and verify workflow tests pass.

### Task 6: Retrieval API Stays Filter-Capable But Default Is Raw Query

**Files:**
- Modify: `retrieval/hybrid.py`
- Test: `tests/test_storage_and_retrieval.py`

- [ ] Add tests that raw search finds champion ability chunks, item chunks, and OP.GG chunks without parser-generated filters.
- [ ] Run `pytest tests/test_storage_and_retrieval.py -v` and verify new tests fail where current retrieval over-filters or lacks chunks.
- [ ] Update `HybridRetriever.search()` so parser-derived filters are not used unless explicit filters are supplied by the caller.
- [ ] Keep `answer_structured()` available for tools.
- [ ] Run `pytest tests/test_storage_and_retrieval.py -v` and verify retrieval tests pass.

### Task 7: Documentation And Full Verification

**Files:**
- Modify: `README.md`

- [ ] Update README to describe pure RAG default answers and Data Dragon champion/item knowledge import.
- [ ] Run `pytest`.
- [ ] Report any remaining failures with exact test names and error causes.
