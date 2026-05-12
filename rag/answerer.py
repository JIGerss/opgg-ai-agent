from __future__ import annotations

from typing import Any

from langchain_agent.formatting import metadata_from_chunks, summarize_chunks, summarize_structured
from langchain_agent.workflow import LangChainLolWorkflow
from retrieval.hybrid import HybridRetriever


class Answerer:
    def __init__(self, retriever: HybridRetriever, generator: Any | None = None) -> None:
        self.workflow = LangChainLolWorkflow(retriever, model=generator)

    def ask(self, question: str) -> dict[str, Any]:
        return self.workflow.ask(question)


_summarize_structured = summarize_structured


_summarize_chunks = summarize_chunks


_metadata_from_chunks = metadata_from_chunks
