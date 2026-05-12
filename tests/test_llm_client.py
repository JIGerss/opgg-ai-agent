import httpx

from rag.llm import OpenAICompatibleChatGenerator


def test_openai_compatible_generator_posts_chat_completion_payload():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Ahri mid is playable, but cite the patch and freshness."
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    generator = OpenAICompatibleChatGenerator(
        api_key="test-key",
        model="test-model",
        base_url="https://example.test/v1",
        client=client,
    )

    result = generator.generate(
        question="Ahri mid win rate?",
        context={"stats": {"win_rate": 0.518}, "patch": "14.10", "source": "opgg"},
        fallback_answer="Ahri mid has a 51.8% win rate.",
    )

    assert result == "Ahri mid is playable, but cite the patch and freshness."
    assert requests[0].url == "https://example.test/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer test-key"
    payload = __import__("json").loads(requests[0].content)
    assert payload["model"] == "test-model"
    assert payload["temperature"] == 0.2
    assert "patch/source/freshness" in payload["messages"][0]["content"]
    assert "Ahri mid win rate?" in payload["messages"][1]["content"]


def test_generator_returns_fallback_answer_when_provider_fails():
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500, text="bad gateway")))
    generator = OpenAICompatibleChatGenerator(api_key="test-key", model="test-model", client=client)

    result = generator.generate(question="Q", context={}, fallback_answer="fallback")

    assert result == "fallback"


def test_generator_accepts_full_chat_completions_endpoint_as_base_url():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    generator = OpenAICompatibleChatGenerator(
        api_key="test-key",
        model="test-model",
        base_url="https://example.test/v1/chat/completions",
        client=client,
    )

    generator.generate(question="Q", context={}, fallback_answer="fallback")

    assert requests[0].url == "https://example.test/v1/chat/completions"
