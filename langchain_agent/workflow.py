from __future__ import annotations

import json
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from langchain_agent.formatting import metadata_from_chunks, summarize_chunks, summarize_structured
from retrieval.hybrid import HybridRetriever


class WorkflowState(TypedDict, total=False):
    question: str
    context: dict[str, Any]
    fallback_answer: str
    answer: str
    patch: str | None
    source: str | None
    freshness: str | None
    generation_used: bool


class LangChainLolWorkflow:
    def __init__(self, retriever: HybridRetriever, model: Any | None = None) -> None:
        self.retriever = retriever
        self.model = model
        self.graph = self._build_graph()

    def ask(self, question: str) -> dict[str, Any]:
        state = self.graph.invoke({"question": question})
        return {
            "answer": state["answer"],
            "data": state["context"],
            "patch": state.get("patch"),
            "source": state.get("source"),
            "freshness": state.get("freshness"),
            "generation": {"used": bool(state.get("generation_used")), "provider": "langchain"},
        }

    def _build_graph(self):
        graph = StateGraph(WorkflowState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    def _retrieve(self, state: WorkflowState) -> WorkflowState:
        question = state["question"]
        structured = self.retriever.answer_structured(question)
        if structured:
            return {
                "context": structured,
                "fallback_answer": summarize_structured(structured),
                "patch": structured.get("patch"),
                "source": structured.get("source"),
                "freshness": structured.get("freshness"),
            }

        chunks = self.retriever.search(question)
        metadata = metadata_from_chunks(chunks) or self.retriever.latest_metadata() or {}
        return {
            "context": {"chunks": chunks},
            "fallback_answer": summarize_chunks(question, chunks),
            "patch": metadata.get("patch"),
            "source": metadata.get("source"),
            "freshness": metadata.get("freshness"),
        }

    def _generate(self, state: WorkflowState) -> WorkflowState:
        fallback_answer = state["fallback_answer"]
        if self.model is None:
            return {"answer": fallback_answer, "generation_used": False}

        messages = [
            SystemMessage(
                content=(
                    "You answer League of Legends meta questions from supplied local data only. "
                    "Always mention patch/source/freshness when available. "
                    "If data is missing, say what is missing instead of guessing."
                )
            ),
            HumanMessage(
                content=(
                    f"Question:\n{state['question']}\n\n"
                    f"Local data JSON:\n{json.dumps(state['context'], ensure_ascii=False, indent=2)}\n\n"
                    f"Deterministic fallback answer:\n{fallback_answer}"
                )
            ),
        ]
        try:
            response = self.model.invoke(messages)
            answer = getattr(response, "content", response)
            answer_text = str(answer).strip()
            return {"answer": answer_text or fallback_answer, "generation_used": True}
        except Exception:
            return {"answer": fallback_answer, "generation_used": False}
