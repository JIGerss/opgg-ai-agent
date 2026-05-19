import httpx

from retrieval.reranker import HttpReranker


def _chunks() -> list[dict]:
    return [
        {"id": "skill", "text": "Ahri Charm ability description", "metadata": {"score": 0.03, "section": "skills"}},
        {"id": "build", "text": "Ahri should build Malignance", "metadata": {"score": 0.02, "section": "build"}},
    ]


def test_http_reranker_reorders_chunks_and_preserves_rrf_score(monkeypatch):
    requests = []

    def fake_post(url, json, timeout):
        requests.append({"url": url, "json": json, "timeout": timeout})
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.12},
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    results = HttpReranker(
        base_url="http://127.0.0.1:8001/v1/",
        model="BAAI/bge-reranker-v2-m3",
        timeout_seconds=2.5,
    ).rerank("Ahri build", _chunks(), top_n=1)

    assert [result["id"] for result in results] == ["build"]
    assert requests == [
        {
            "url": "http://127.0.0.1:8001/v1/rerank",
            "json": {
                "model": "BAAI/bge-reranker-v2-m3",
                "query": "Ahri build",
                "documents": ["Ahri Charm ability description", "Ahri should build Malignance"],
                "top_n": 1,
            },
            "timeout": 2.5,
        }
    ]
    assert results[0]["metadata"]["rrf_score"] == 0.02
    assert results[0]["metadata"]["rerank_score"] == 0.91
    assert results[0]["metadata"]["score"] == 0.91


def test_http_reranker_falls_back_to_original_order_on_http_error(monkeypatch):
    def fake_post(url, json, timeout):
        return httpx.Response(500, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)

    chunks = _chunks()
    results = HttpReranker("http://127.0.0.1:8001/v1", "reranker").rerank("Ahri build", chunks, top_n=1)

    assert results == chunks


def test_http_reranker_falls_back_to_original_order_on_malformed_response(monkeypatch):
    def fake_post(url, json, timeout):
        return httpx.Response(200, json={"data": []}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)

    chunks = _chunks()
    results = HttpReranker("http://127.0.0.1:8001/v1", "reranker").rerank("Ahri build", chunks, top_n=1)

    assert results == chunks


def test_http_reranker_is_disabled_without_base_url_or_model():
    assert not HttpReranker(base_url="", model="BAAI/bge-reranker-v2-m3").is_enabled
    assert not HttpReranker(base_url="http://127.0.0.1:8001/v1", model="").is_enabled
