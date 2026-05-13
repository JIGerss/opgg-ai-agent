from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from storage.sqlite_store import SQLiteStore


class BM25Retriever:
    def __init__(self, store: SQLiteStore, k1: float = 1.5, b: float = 0.75) -> None:
        self.store = store
        self.k1 = k1
        self.b = b

    def search(self, query: str, filters: dict[str, str] | None = None, limit: int = 5, expand_terms: list[str] | None = None) -> list[dict[str, Any]]:
        query_terms = _tokenize(" ".join([query, *(expand_terms or [])]))
        if not query_terms:
            return []

        chunks = self.store.search_chunks(filters, limit=1000)
        if not chunks:
            return []

        tokenized = [_tokenize(chunk.text) for chunk in chunks]
        doc_freq = Counter(term for terms in tokenized for term in set(terms))
        avg_doc_len = sum(len(terms) for terms in tokenized) / len(tokenized)

        scored: list[tuple[float, dict[str, Any]]] = []
        for chunk, terms in zip(chunks, tokenized, strict=True):
            score = self._score(query_terms, terms, doc_freq, len(chunks), avg_doc_len)
            if score <= 0:
                continue
            payload = chunk.to_dict()
            payload["metadata"]["retrieval"] = "bm25"
            payload["metadata"]["score"] = score
            scored.append((score, payload))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [payload for _, payload in scored[:limit]]

    def _score(self, query_terms: list[str], doc_terms: list[str], doc_freq: Counter[str], doc_count: int, avg_doc_len: float) -> float:
        frequencies = Counter(doc_terms)
        score = 0.0
        doc_len = len(doc_terms)
        for term in query_terms:
            if frequencies[term] == 0:
                continue
            idf = math.log(1 + (doc_count - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            numerator = frequencies[term] * (self.k1 + 1)
            denominator = frequencies[term] + self.k1 * (1 - self.b + self.b * doc_len / avg_doc_len)
            score += idf * numerator / denominator
        return score


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9']+", text.lower())
