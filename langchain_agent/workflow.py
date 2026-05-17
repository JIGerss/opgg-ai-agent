from __future__ import annotations

import json
from typing import Any, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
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
        return _build_answer_payload(state)

    def stream(self, question: str):
        pre_state = self.graph.invoke({"question": question}, interrupt_before=["generate"])
        yield {
            "type": "prefetch",
            "mode": pre_state.get("rag_mode", "unknown"),
            "summary": pre_state.get("fallback_answer", ""),
            "context": pre_state.get("context", {}),
        }
        if self.react_agent is None:
            yield {"type": "answer_start"}
            yield {"type": "answer_delta", "content": pre_state.get("fallback_answer", "")}
            yield {"type": "answer_end"}
            return

        message = HumanMessage(
            content=(
                f"用户问题：\n{question}\n\n"
                f"预检索本地数据 JSON：\n{json.dumps(pre_state.get('context', {}), ensure_ascii=False, indent=2)}\n\n"
                f"确定性摘要：\n{pre_state.get('fallback_answer', '')}\n\n"
                "请根据需要主动调用工具核对英雄实体、对线、出装、统计或知识片段，然后给出中文答案。"
            )
        )
        yield from _stream_react_events(self.react_agent, message)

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

    def _generate_with_react(
        self,
        state: WorkflowState,
        llm_input: dict[str, Any],
    ) -> WorkflowState:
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


def _build_answer_payload(state: WorkflowState) -> dict[str, Any]:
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


_SYSTEM_PROMPT = (
    "你是一个基于本地 OP.GG/Riot 数据的英雄联盟 ReAct Agent，默认使用中文回答。"
    "你必须优先使用提供的本地数据和工具；遇到别名、简称、对线、出装、胜率、强度解释等不确定点时，主动调用工具核对。"
    "可用工具包括英雄实体候选、单英雄统计、出装符文技能、matchup 查询和知识检索。"
    "查询对线时优先调用 get_matchup 或 find_matchups。"
    "如果 get_matchup(champion=A, opponent=B) 或 find_matchups(A,B) 返回 not_found/空结果，必须再用反向参数查询 get_matchup(champion=B, opponent=A) 或 find_matchups(B,A)。"
    "使用反向参数结果回答原问题时，需要把胜率换成原视角：原视角胜率 = 1 - win_rate，并明确这是由反向 matchup 数据换算得到。"
    "当 patch/source/freshness 可用时必须说明版本、数据来源和更新时间。"
    "分段口径必须准确翻译：emerald_plus 表示翡翠及以上，global 表示全球。"
    "遇到对线、打法、怎么打这类综合问题时，先给结论，再结合胜率、样本、出装、符文、技能和检索证据给建议。"
    "不要只罗列事实；需要把本地数据组织成可执行的中文建议。"
    "如果数据缺失，直接说明缺少什么，不要猜测。"
    "最终答案只能包含给用户看的结论、依据和建议，不要输出工具调用过程说明、检索状态说明或自我确认。"
    "不要说“好的，数据齐全了”“我先确认一下”“我已经查询完毕”这类过程话。"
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


def _stream_react_events(agent: Any, message: HumanMessage):
    final_answer_started = False
    seen_tool_call_ids: set[str] = set()
    for mode, event in agent.stream({"messages": [message]}, stream_mode=["updates", "messages"]):
        if mode != "messages":
            continue
        message_event, metadata = event
        round_number = int(metadata.get("langgraph_step", 0) or 0)
        if isinstance(message_event, AIMessage):
            if message_event.tool_calls:
                for tool_call in message_event.tool_calls:
                    call_id = tool_call.get("id")
                    if call_id in seen_tool_call_ids:
                        continue
                    seen_tool_call_ids.add(call_id)
                    yield {
                        "type": "tool_call",
                        "round": round_number,
                        "id": call_id,
                        "name": tool_call.get("name"),
                        "args": tool_call.get("args", {}),
                    }
                continue
            content = _clean_final_answer(str(message_event.content or ""))
            if content:
                if not final_answer_started:
                    yield {"type": "answer_start"}
                    final_answer_started = True
                yield {"type": "answer_delta", "content": content}
            continue
        if isinstance(message_event, AIMessageChunk):
            if message_event.tool_call_chunks or message_event.tool_calls:
                continue
            content = _clean_final_answer_delta(str(message_event.content or ""))
            if content:
                if not final_answer_started:
                    yield {"type": "answer_start"}
                    final_answer_started = True
                yield {"type": "answer_delta", "content": content}
            continue
        if isinstance(message_event, ToolMessage):
            yield {
                "type": "tool_result",
                "round": round_number,
                "id": message_event.tool_call_id,
                "name": message_event.name,
                "output": _decode_tool_output(message_event.content),
            }
    if final_answer_started:
        yield {"type": "answer_end"}


def _clean_final_answer(content: str) -> str:
    stripped = content.strip()
    if not stripped:
        return ""
    for marker in ("结论：", "结论:"):
        if marker in stripped and not stripped.startswith(marker):
            return stripped[stripped.index(marker) :]
    process_patterns = (
        "好的，数据齐全了",
        "数据齐全了",
        "我已经查询",
        "我现在来",
        "接下来我",
    )
    if any(pattern in stripped for pattern in process_patterns) and len(stripped) <= 40:
        return ""
    for prefix in ("好的，", "好的。", "根据检索结果，", "根据查询结果，"):
        if stripped.startswith(prefix):
            return stripped[len(prefix) :].lstrip()
    return content


def _clean_final_answer_delta(content: str) -> str:
    if content and content.isspace():
        return content
    return _clean_final_answer(content)
