from __future__ import annotations

import json
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from langchain_agent.formatting import metadata_from_chunks, summarize_chunks, summarize_structured
from retrieval.query_parser import ParsedQuestion, parse_question
from retrieval.hybrid import HybridRetriever


class WorkflowState(TypedDict, total=False):
    question: str
    parsed: ParsedQuestion
    context: dict[str, Any]
    structured_found: bool
    fallback_answer: str
    answer: str
    patch: str | None
    source: str | None
    freshness: str | None
    generation_used: bool
    rag_mode: str
    llm_input: dict[str, Any] | None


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
            "rag": {"mode": state.get("rag_mode", "unknown"), "context": state["context"]},
            "llm": {
                "input": state.get("llm_input"),
                "output": {
                    "used": bool(state.get("generation_used")),
                    "provider": "langchain",
                    "answer": state["answer"],
                },
            },
        }

    def _build_graph(self):
        graph = StateGraph(WorkflowState)
        graph.add_node("parse_query", self._parse_query)
        graph.add_node("structured_lookup", self._structured_lookup)
        graph.add_node("hybrid_retrieve", self._hybrid_retrieve)
        graph.add_node("generate", self._generate)
        graph.add_edge(START, "parse_query")
        graph.add_edge("parse_query", "structured_lookup")
        graph.add_conditional_edges(
            "structured_lookup",
            self._route_after_structured_lookup,
            {True: "generate", False: "hybrid_retrieve"},
        )
        graph.add_edge("hybrid_retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    def _parse_query(self, state: WorkflowState) -> WorkflowState:
        return {"parsed": parse_question(state["question"])}

    def _structured_lookup(self, state: WorkflowState) -> WorkflowState:
        question = state["question"]
        structured = self.retriever.answer_structured(question)
        if structured:
            return {
                "context": structured,
                "structured_found": True,
                "fallback_answer": summarize_structured(structured),
                "patch": structured.get("patch"),
                "source": structured.get("source"),
                "freshness": structured.get("freshness"),
                "rag_mode": "structured",
            }
        return {"structured_found": False, "rag_mode": "none"}

    def _route_after_structured_lookup(self, state: WorkflowState) -> bool:
        context = state.get("context") or {}
        if context.get("type") == "matchup_analysis":
            return False
        return bool(state.get("structured_found"))

    def _hybrid_retrieve(self, state: WorkflowState) -> WorkflowState:
        question = state["question"]
        chunks = self.retriever.search(question)
        metadata = metadata_from_chunks(chunks) or self.retriever.latest_metadata() or {}
        structured = state.get("context") if state.get("structured_found") else None
        if structured:
            return {
                "context": {"structured": structured, "chunks": chunks},
                "structured_found": True,
                "fallback_answer": f"{summarize_structured(structured)} {summarize_chunks(question, chunks)}",
                "patch": structured.get("patch") or metadata.get("patch"),
                "source": structured.get("source") or metadata.get("source"),
                "freshness": structured.get("freshness") or metadata.get("freshness"),
                "rag_mode": "structured_hybrid",
            }
        return {
            "context": {"chunks": chunks},
            "structured_found": False,
            "fallback_answer": summarize_chunks(question, chunks),
            "patch": metadata.get("patch"),
            "source": metadata.get("source"),
            "freshness": metadata.get("freshness"),
            "rag_mode": "hybrid",
        }

    def _generate(self, state: WorkflowState) -> WorkflowState:
        fallback_answer = state["fallback_answer"]
        if self.model is None:
            return {"answer": fallback_answer, "generation_used": False, "llm_input": None}

        system_prompt = (
            "你只根据提供的本地数据回答英雄联盟版本与英雄强度问题，默认使用中文回答。"
            "当 patch/source/freshness 可用时必须说明版本、数据来源和更新时间。"
            "分段口径必须准确翻译：emerald_plus 表示翡翠及以上，global 表示全球。"
            "遇到对线、打法、怎么打这类综合问题时，先给结论，再结合胜率、样本、出装、符文、技能和检索证据给建议。"
            "不要只罗列事实；需要把本地数据组织成可执行的中文建议。"
            "如果数据缺失，直接说明缺少什么，不要猜测。"
        )
        llm_input = {
            "system_prompt": system_prompt,
            "question": state["question"],
            "local_data": state["context"],
            "fallback_answer": fallback_answer,
        }
        messages = [
            SystemMessage(content=system_prompt),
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
            return {"answer": answer_text or fallback_answer, "generation_used": True, "llm_input": llm_input}
        except Exception:
            return {"answer": fallback_answer, "generation_used": False, "llm_input": llm_input}
