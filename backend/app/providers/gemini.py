"""Official Google Gemini provider built on the `google-genai` SDK."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, AsyncIterator, Iterator

from app.providers import ChatMessage

logger = logging.getLogger(__name__)

_RETRY_IN_RE = re.compile(r"Please retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"'retryDelay'\s*:\s*'(\d+(?:\.\d+)?)s'", re.IGNORECASE)


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True if `exc` represents an upstream HTTP 429 / RESOURCE_EXHAUSTED quota limit."""
    if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
        return True
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _parse_retry_delay(exc: Exception, attempt: int) -> float:
    msg = str(exc)
    for pattern in (_RETRY_IN_RE, _RETRY_DELAY_RE):
        match = pattern.search(msg)
        if match:
            delay = float(match.group(1)) + 1.0
            return min(max(delay, 1.0), 65.0)
    return min(5.0 * (2**attempt), 60.0)


def _iter_char_limited_batches(
    texts: list[str],
    max_items: int,
    max_chars: int,
) -> Iterator[list[str]]:
    """Yield slices capped by both item count and total characters."""
    batch: list[str] = []
    char_total = 0
    for text in texts:
        text_len = len(text)
        if batch and (len(batch) >= max_items or char_total + text_len > max_chars):
            yield batch
            batch = []
            char_total = 0
        batch.append(text)
        char_total += text_len
    if batch:
        yield batch


class GeminiLLM:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash",
        client: Any = None,
    ) -> None:
        self.model = model
        self._types: Any = None
        if client is not None:
            self._client = client
        else:
            from google import genai
            from google.genai import types

            self._client = genai.Client(api_key=api_key)
            self._types = types

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        system_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> AsyncIterator[str]:
        if self._types is not None:
            contents: Any = [
                self._types.Content(
                    role="model" if m.role == "assistant" else "user",
                    parts=[self._types.Part.from_text(text=m.content)],
                )
                for m in messages
            ]
            config: Any = self._types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
        else:
            contents = [
                {
                    "role": "model" if m.role == "assistant" else "user",
                    "parts": [{"text": m.content}],
                }
                for m in messages
            ]
            config = {
                "system_instruction": system_prompt,
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            }

        stream = await self._client.aio.models.generate_content_stream(
            model=self.model,
            contents=contents,
            config=config,
        )
        async for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text


class GeminiEmbeddings:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        batch_size: int = 16,
        max_batch_chars: int = 12000,
        max_retries: int = 5,
        client: Any = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.max_batch_chars = max_batch_chars
        self.max_retries = max_retries
        self._sleep = sleep_fn
        if client is not None:
            self._client = client
        else:
            from google import genai

            self._client = genai.Client(api_key=api_key)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for batch in _iter_char_limited_batches(texts, self.batch_size, self.max_batch_chars):
            for attempt in range(self.max_retries + 1):
                try:
                    response = await self._client.aio.models.embed_content(
                        model=self.model,
                        contents=batch,
                    )
                    vectors.extend([list(map(float, emb.values)) for emb in response.embeddings])
                    break
                except Exception as exc:
                    if not is_rate_limit_error(exc) or attempt >= self.max_retries:
                        raise
                    delay = _parse_retry_delay(exc, attempt)
                    logger.warning(
                        "Gemini embedding rate-limited (attempt %d/%d); retrying in %.1fs",
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    await self._sleep(delay)
        return vectors
