from __future__ import annotations

import json
from typing import Any, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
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
    generation_provider: str
    rag_mode: str
    llm_input: dict[str, Any] | None
    tool_calls: list[dict[str, Any]]


class LangChainLolWorkflow:
    def __init__(self, retriever: HybridRetriever, model: Any | None = None, tools: list[Any] | None = None) -> None:
        self.retriever = retriever
        self.model = model
        self.tools = tools or []
        self.react_agent = create_agent(model, self.tools, system_prompt=_SYSTEM_PROMPT) if model is not None and self.tools else None
        self.graph = self._build_graph()

    def ask(self, question: str) -> dict[str, Any]:
        state = self.graph.invoke({"question": question})
        return {
            "answer": state["answer"],
            "data": state["context"],
            "patch": state.get("patch"),
            "source": state.get("source"),
            "freshness": state.get("freshness"),
            "generation": {
                "used": bool(state.get("generation_used")),
                "provider": state.get("generation_provider", "langchain"),
            },
            "rag": {"mode": state.get("rag_mode", "unknown"), "context": state["context"]},
            "tools": {"calls": state.get("tool_calls", [])},
            "llm": {
                "input": state.get("llm_input"),
                "output": {
                    "used": bool(state.get("generation_used")),
                    "provider": state.get("generation_provider", "langchain"),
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
            return {"answer": fallback_answer, "generation_used": False, "generation_provider": "langchain", "llm_input": None, "tool_calls": []}

        system_prompt = _SYSTEM_PROMPT
        llm_input = {
            "system_prompt": system_prompt,
            "question": state["question"],
            "local_data": state["context"],
            "fallback_answer": fallback_answer,
        }
        if self.react_agent is not None:
            return self._generate_with_react(state, llm_input)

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
            return {
                "answer": answer_text or fallback_answer,
                "generation_used": True,
                "generation_provider": "langchain",
                "llm_input": llm_input,
                "tool_calls": [],
            }
        except Exception:
            return {
                "answer": fallback_answer,
                "generation_used": False,
                "generation_provider": "langchain",
                "llm_input": llm_input,
                "tool_calls": [],
            }

    def _generate_with_react(self, state: WorkflowState, llm_input: dict[str, Any]) -> WorkflowState:
        assert self.react_agent is not None
        result = self.react_agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"用户问题：\n{state['question']}\n\n"
                            f"预检索本地数据 JSON：\n{json.dumps(state['context'], ensure_ascii=False, indent=2)}\n\n"
                            f"确定性摘要：\n{state['fallback_answer']}\n\n"
                            "请根据需要主动调用工具核对英雄实体、对线、出装、统计或知识片段，然后给出中文答案。"
                        )
                    )
                ]
            }
        )
        messages = result.get("messages", [])
        final_message = messages[-1] if messages else None
        answer = getattr(final_message, "content", "") or state["fallback_answer"]
        rag_mode = state.get("rag_mode", "unknown")
        return {
            "answer": str(answer).strip(),
            "generation_used": True,
            "generation_provider": "langchain-react",
            "llm_input": llm_input,
            "tool_calls": _extract_tool_calls(messages),
            "rag_mode": f"{rag_mode}_react" if not rag_mode.endswith("_react") else rag_mode,
        }


_SYSTEM_PROMPT = (
    "你是一个基于本地 OP.GG/Riot 数据的英雄联盟 ReAct Agent，默认使用中文回答。"
    "你必须优先使用提供的本地数据和工具；遇到别名、简称、对线、出装、胜率、强度解释等不确定点时，主动调用工具核对。"
    "可用工具包括英雄实体候选、单英雄统计、出装符文技能、matchup 查询和知识检索。"
    "当 patch/source/freshness 可用时必须说明版本、数据来源和更新时间。"
    "分段口径必须准确翻译：emerald_plus 表示翡翠及以上，global 表示全球。"
    "遇到对线、打法、怎么打这类综合问题时，先给结论，再结合胜率、样本、出装、符文、技能和检索证据给建议。"
    "不要只罗列事实；需要把本地数据组织成可执行的中文建议。"
    "如果数据缺失，直接说明缺少什么，不要猜测。"
)


def _extract_tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    tool_outputs: dict[str, ToolMessage] = {
        message.tool_call_id: message for message in messages if isinstance(message, ToolMessage)
    }
    calls: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for tool_call in message.tool_calls:
            call_id = tool_call.get("id")
            output = tool_outputs.get(call_id)
            calls.append(
                {
                    "id": call_id,
                    "name": tool_call.get("name"),
                    "args": tool_call.get("args", {}),
                    "output": _decode_tool_output(output.content if output else None),
                }
            )
    return calls


def _decode_tool_output(content: Any) -> Any:
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content
