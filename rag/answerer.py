from __future__ import annotations

from typing import Any

from retrieval.hybrid import HybridRetriever


class Answerer:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever

    def ask(self, question: str) -> dict[str, Any]:
        structured = self.retriever.answer_structured(question)
        if structured:
            return {
                "answer": _summarize_structured(structured),
                "data": structured,
                "patch": structured.get("patch"),
                "source": structured.get("source"),
                "freshness": structured.get("freshness"),
            }

        chunks = self.retriever.search(question)
        metadata = _metadata_from_chunks(chunks) or self.retriever.latest_metadata() or {}
        return {
            "answer": _summarize_chunks(question, chunks),
            "data": {"chunks": chunks},
            "patch": metadata.get("patch"),
            "source": metadata.get("source"),
            "freshness": metadata.get("freshness"),
        }


def _summarize_structured(data: dict[str, Any]) -> str:
    if "matchup" in data:
        rate = data["matchup"]["win_rate"]
        return f"{data['champion']} {data['role']} versus {data['opponent']} has a {rate:.1%} win rate."
    if data.get("type") == "top_champions":
        names = ", ".join(item["champion"] for item in data["champions"])
        return f"Top champions by win rate: {names}."
    stats = data.get("stats") or {}
    build_text = ""
    if data.get("builds"):
        build_text = f" Recommended build: {', '.join(data['builds'][0]['items'])}."
    return f"{data['champion']} {data['role']} has a {stats.get('win_rate', 0):.1%} win rate.{build_text}"


def _summarize_chunks(question: str, chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return f"No exact structured data was found for: {question}. Returning latest available metadata only."
    joined = " ".join(chunk["text"] for chunk in chunks[:3])
    return joined


def _metadata_from_chunks(chunks: list[dict[str, Any]]) -> dict[str, str] | None:
    if not chunks:
        return None
    return chunks[0]["metadata"]
