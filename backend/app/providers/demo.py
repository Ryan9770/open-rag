"""Zero-key demo providers for local out-of-the-box usage and tests."""

from __future__ import annotations

import asyncio
import hashlib
import re
from typing import AsyncIterator

import numpy as np

from app.providers import ChatMessage

_WORD_RE = re.compile(r"[A-Za-z0-9가-힣]+")
_CONTEXT_ITEM_RE = re.compile(r"^\[(\d+)\]\s+([^\n]+)\n([\s\S]*?)(?=\n\[(\d+)\]\s+|\Z)", re.MULTILINE)


class HashEmbeddingProvider:
    """Deterministic signed feature-hashing embedder over words and character 3-grams."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = text.lower()
        features: list[str] = []
        for word in _WORD_RE.findall(lowered):
            features.append(f"w:{word}")
            if len(word) >= 3:
                for i in range(len(word) - 2):
                    features.append(f"c:{word[i : i + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            weight = 1.5 if feat.startswith("w:") else 0.7
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class DemoLLMProvider:
    """Extractive demo responder that formats retrieved excerpts with inline citations."""

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        system_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1500,
    ) -> AsyncIterator[str]:
        ctx_block = ""
        marker = "<context>"
        if marker in system_prompt:
            ctx_block = system_prompt.split(marker, 1)[1].split("</context>", 1)[0].strip()

        matches = _CONTEXT_ITEM_RE.findall(ctx_block)
        question = messages[-1].content.strip() if messages else ""

        if not matches:
            reply = (
                "No matching document chunks were found in the current workspace for your query"
                f" (`{question}`). Upload documents or switch retrieval mode (Hybrid / Keyword).\n\n"
                "_Demo mode active (`LLM_PROVIDER=demo`): configure `OPENAI_API_KEY` or `GEMINI_API_KEY` in `.env` for generative answers._"
            )
        else:
            lines = [f"Top grounded excerpts found for **{question}**:", ""]
            for num, header, body, _ in matches[:3]:
                snippet = " ".join(body.strip().split())
                if len(snippet) > 220:
                    snippet = snippet[:217].rstrip() + "..."
                lines.append(f"- **[{num}] {header.strip()}**: {snippet} [{num}]")
            lines.append("")
            lines.append(
                "_Demo mode active (`LLM_PROVIDER=demo`): showing extractive grounded summary. Set `LLM_PROVIDER=openai` or `gemini` in `.env` for full LLM synthesis._"
            )
            reply = "\n".join(lines)

        words = reply.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")
            await asyncio.sleep(0)
