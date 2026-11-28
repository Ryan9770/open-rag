"""LLM and embedding provider interfaces and factory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Literal, Protocol

from app.config import Settings


@dataclass(slots=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


class LLMProvider(Protocol):
    async def stream_chat(
        self,
        messages: list[ChatMessage],
        system_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> AsyncIterator[str]:
        """Yield assistant response text chunks."""


class EmbeddingProvider(Protocol):
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return dense embedding vectors aligned with `texts`."""


def build_llm(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider."""
    from app.providers.demo import DemoLLMProvider
    from app.providers.gemini import GeminiLLM
    from app.providers.openai_compat import OpenAICompatLLM

    if settings.llm_provider == "openai":
        return OpenAICompatLLM(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_chat_model,
        )
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return GeminiLLM(
            api_key=settings.gemini_api_key,
            model=settings.gemini_chat_model,
        )
    return DemoLLMProvider()


def build_embedder(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    from app.providers.demo import HashEmbeddingProvider
    from app.providers.gemini import GeminiEmbeddings
    from app.providers.local import LocalEmbeddings
    from app.providers.openai_compat import OpenAICompatEmbeddings

    if settings.embedding_provider == "openai":
        return OpenAICompatEmbeddings(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_embed_model,
        )
    if settings.embedding_provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini")
        return GeminiEmbeddings(
            api_key=settings.gemini_api_key,
            model=settings.gemini_embed_model,
        )
    if settings.embedding_provider == "local":
        return LocalEmbeddings(
            model_name=settings.local_embed_model,
            device=settings.local_embed_device,
        )
    return HashEmbeddingProvider()


async def embed_query_text(embedder: EmbeddingProvider, query: str) -> list[float] | None:
    """Embed a single query string, using provider-specific query formatting if supported."""
    if hasattr(embedder, "embed_query"):
        return await embedder.embed_query(query)  # type: ignore[attr-defined]
    vecs = await embedder.embed_texts([query])
    return vecs[0] if vecs else None


def build_providers(settings: Settings) -> tuple[LLMProvider, EmbeddingProvider]:
    """Instantiate configured LLM and embedding providers."""
    return build_llm(settings), build_embedder(settings)
