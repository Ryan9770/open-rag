"""Local multilingual neural embedding provider built on `sentence-transformers`."""

from __future__ import annotations

import asyncio
import threading
from typing import Any


class LocalEmbeddings:
    """Thread-safe lazy loader for local HuggingFace sentence-transformer embeddings."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str = "auto",
        batch_size: int = 32,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = model
        self._lock = threading.Lock()

    @property
    def _needs_e5_prefix(self) -> bool:
        return "e5" in self.model_name.lower()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                target_device = self.device
                if not target_device or target_device == "auto":
                    target_device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = SentenceTransformer(self.model_name, device=target_device)
        return self._model

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        arr = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in arr]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prepared = [f"passage: {t}" for t in texts] if self._needs_e5_prefix else list(texts)
        return await asyncio.to_thread(self._encode_sync, prepared)

    async def embed_query(self, query: str) -> list[float]:
        prepared = f"query: {query}" if self._needs_e5_prefix else query
        vecs = await asyncio.to_thread(self._encode_sync, [prepared])
        return vecs[0] if vecs else []
