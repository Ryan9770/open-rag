"""Tests for Demo, OpenAI-compatible, and Google Gemini provider adapters."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import httpx

from app.providers import ChatMessage
from app.providers.demo import DemoLLMProvider, HashEmbeddingProvider
from app.providers.gemini import GeminiEmbeddings, GeminiLLM
from app.providers.openai_compat import OpenAICompatEmbeddings, OpenAICompatLLM


async def test_hash_embeddings_and_demo_llm():
    embedder = HashEmbeddingProvider(dim=256)
    v1, v2, v3 = await embedder.embed_texts([
        "hybrid search with sqlite fts5",
        "sqlite fts5 hybrid vector search",
        "chocolate cake baking recipe",
    ])
    assert len(v1) == 256
    assert math.isclose(sum(x * x for x in v1), 1.0, rel_tol=1e-4)
    sim_same = sum(a * b for a, b in zip(v1, v2))
    sim_diff = sum(a * b for a, b in zip(v1, v3))
    assert sim_same > sim_diff

    llm = DemoLLMProvider()
    sys_prompt = "<context>\n[1] guide.md · Intro\nOpenRAG uses SQLite FTS5.\n</context>"
    chunks = [
        tok
        async for tok in llm.stream_chat(
            [ChatMessage(role="user", content="How does OpenRAG search?")],
            system_prompt=sys_prompt,
        )
    ]
    full = "".join(chunks)
    assert "[1]" in full
    assert "guide.md" in full


async def test_openai_compat_llm_and_embeddings_with_mock_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            body = (
                'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":" world [1]"}}]}\n\n'
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
        if request.url.path.endswith("/embeddings"):
            req_json = json.loads(request.content)
            assert req_json["model"] == "text-embedding-3-small"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    llm = OpenAICompatLLM("https://api.example.com/v1", "sk-test", "gpt-4o-mini", transport=transport)
    tokens = [
        tok
        async for tok in llm.stream_chat(
            [ChatMessage(role="user", content="Hi")],
            system_prompt="Be brief.",
        )
    ]
    assert "".join(tokens) == "Hello world [1]"

    embedder = OpenAICompatEmbeddings(
        "https://api.example.com/v1", "sk-test", "text-embedding-3-small", transport=transport
    )
    vecs = await embedder.embed_texts(["first", "second"])
    assert vecs == [[1.0, 0.0], [0.0, 1.0]]


async def test_gemini_llm_and_embeddings_with_mock_sdk_client():
    recorded: dict[str, object] = {}

    async def fake_stream(**kwargs):
        recorded["chat_kwargs"] = kwargs

        async def _gen():
            yield SimpleNamespace(text="Gemini ")
            yield SimpleNamespace(text="answer [1]")

        return _gen()

    async def fake_embed(**kwargs):
        recorded["embed_kwargs"] = kwargs
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.5, 0.5]),
                SimpleNamespace(values=[0.1, 0.9]),
            ]
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=fake_stream,
                embed_content=fake_embed,
            )
        )
    )

    llm = GeminiLLM(api_key="dummy", model="gemini-3.8-flash", client=fake_client)
    out = [
        chunk
        async for chunk in llm.stream_chat(
            [ChatMessage(role="user", content="Summarize")],
            system_prompt="System rule",
        )
    ]
    assert "".join(out) == "Gemini answer [1]"
    assert recorded["chat_kwargs"]["model"] == "gemini-3.8-flash"  # type: ignore[index]

    embedder = GeminiEmbeddings(api_key="dummy", model="gemini-embedding-001", client=fake_client)
    vecs = await embedder.embed_texts(["a", "b"])
    assert vecs == [[0.5, 0.5], [0.1, 0.9]]
    assert recorded["embed_kwargs"]["model"] == "gemini-embedding-001"  # type: ignore[index]


async def test_gemini_embeddings_char_batching_and_429_retry():
    calls: list[list[str]] = []
    sleeps: list[float] = []
    attempts = 0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def fake_embed(**kwargs):
        nonlocal attempts
        batch = list(kwargs["contents"])
        calls.append(batch)
        attempts += 1
        if attempts == 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 2.5s.")
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(i + 1), 0.0]) for i, _ in enumerate(batch)]
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(embed_content=fake_embed))
    )
    embedder = GeminiEmbeddings(
        api_key="dummy",
        batch_size=10,
        max_batch_chars=10,
        max_retries=2,
        client=fake_client,
        sleep_fn=fake_sleep,
    )
    vecs = await embedder.embed_texts(["aaaaaa", "bbbbbb", "cccccc"])
    assert len(vecs) == 3
    # Splits by char limit (6 + 6 > 10) -> 3 single-item batches, batch 2 retried once
    assert calls == [["aaaaaa"], ["bbbbbb"], ["bbbbbb"], ["cccccc"]]
    assert sleeps == [3.5]


async def test_local_embeddings_e5_prefixes_and_bge_no_prefix():
    import numpy as np
    from app.providers.local import LocalEmbeddings

    recorded_inputs: list[list[str]] = []

    class StubModel:
        def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
            recorded_inputs.append(list(texts))
            return np.ones((len(texts), 4), dtype=np.float32) * 0.5

    e5 = LocalEmbeddings(model_name="intfloat/multilingual-e5-small", model=StubModel())
    p_vecs = await e5.embed_texts(["doc one", "doc two"])
    q_vec = await e5.embed_query("search term")
    assert len(p_vecs) == 2 and len(q_vec) == 4
    assert recorded_inputs[0] == ["passage: doc one", "passage: doc two"]
    assert recorded_inputs[1] == ["query: search term"]

    bge = LocalEmbeddings(model_name="BAAI/bge-m3", model=StubModel())
    await bge.embed_texts(["plain passage"])
    await bge.embed_query("plain query")
    assert recorded_inputs[2] == ["plain passage"]
    assert recorded_inputs[3] == ["plain query"]
