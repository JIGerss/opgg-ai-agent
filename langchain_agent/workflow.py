from __future__ import annotations

import json
from typing import Any, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from langchain_agent.formatting import metadata_from_chunks, summarize_chunks
from langchain_agent.tools import tool_call_limit_scope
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
    generation_provider: str
    rag_mode: str
    llm_input: dict[str, Any] | None
    tool_calls: list[dict[str, Any]]


class LangChainLolWorkflow:
    def __init__(
        self,
        retriever: HybridRetriever,
        model: Any | None = None,
        tools: list[Any] | None = None,
        max_tool_calls_per_tool: int = 5,
    ) -> None:
        self.retriever = retriever
        self.model = model
        self.tools = tools or []
        self.max_tool_calls_per_tool = max_tool_calls_per_tool
        self.react_agent = create_agent(model, self.tools, system_prompt=_SYSTEM_PROMPT) if model is not None and self.tools else None
        self.graph = self._build_graph()

    def ask(self, question: str) -> dict[str, Any]:
        state = self.graph.invoke({"question": question})
        return _build_answer_payload(state)

    def _build_graph(self):
        graph = StateGraph(WorkflowState)
        graph.add_node("hybrid_retrieve", self._hybrid_retrieve)
        graph.add_node("generate", self._generate)
        graph.add_edge(START, "hybrid_retrieve")
        graph.add_edge("hybrid_retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    def _hybrid_retrieve(self, state: WorkflowState) -> WorkflowState:
        question = state["question"]
        chunks = self.retriever.search(question)
        metadata = metadata_from_chunks(chunks) or {}
        return {
            "context": {"chunks": chunks},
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

        llm_input = {
            "system_prompt": _SYSTEM_PROMPT,
            "question": state["question"],
            "local_data": state["context"],
            "fallback_answer": fallback_answer,
        }
        if self.react_agent is not None:
            return self._generate_with_react(state, llm_input)

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=_rag_user_message(state["question"], state["context"], fallback_answer)),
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
        with tool_call_limit_scope(self.max_tool_calls_per_tool):
            result = self.react_agent.invoke({"messages": [HumanMessage(content=_rag_user_message(state["question"], state["context"], state["fallback_answer"]))]})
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


def _rag_user_message(question: str, context: dict[str, Any], fallback_answer: str) -> str:
    return (
        f"用户问题：\n{question}\n\n"
        f"本地 RAG 检索上下文 JSON：\n{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
        f"本地兜底摘要：\n{fallback_answer}\n\n"
        "请优先基于检索片段回答；只有需要核对精确数值或补充证据时才调用可用工具。"
    )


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
    "你是一个基于本地 RAG 知识库的英雄联盟助手，默认使用中文回答。"
    "默认回答必须优先依据提供的本地检索片段，不要用结构化数据绕过 RAG。"
    "当检索片段给出 patch、source、freshness、tier、region 时，需要在答案里说明这些证据边界。"
    "只有需要核对单英雄精确统计或补充检索片段时，才主动调用可用工具。"
    "如果找不到足够证据，不要立刻放弃；可以最多重试 2 次，改写 search_lol_knowledge 的 query。"
    "重试时优先尝试中文名、英文 ID、称号、位置、装备别名，或把问题改写得更宽泛。"
    "如果最多 2 次重试后仍然没有证据，明确说明本地知识库缺少哪些信息。"
    "emerald_plus 表示翡翠及以上，global 表示全球。"
    "最终答案只包含给用户看的结论、依据和建议，不要输出工具调用过程、检索状态说明或自我确认。"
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


