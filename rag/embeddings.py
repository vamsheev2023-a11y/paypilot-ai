"""Embedding provider for PayPilot AI using HuggingFace sentence-transformers."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from utils.config import load_config
from utils.logging_config import logger


class EmbeddingService:
    """Lazy-loaded sentence-transformer embedding wrapper with deterministic fallback."""

    def __init__(self, model_name: str | None = None) -> None:
        cfg = load_config()
        self.model_name = model_name or cfg.embedding_model
        self._model = None
        self._fallback_mode = False

    def _ensure_model(self) -> None:
        if self._model is not None or self._fallback_mode:
            return
        try:
            import os
            import socket

            if os.getenv("PAYPILOT_FAST_EMBEDDINGS") == "1":
                self._fallback_mode = True
                return

            with socket.create_connection(("huggingface.co", 443), timeout=1.5):
                pass

            from sentence_transformers import SentenceTransformer

            logger.info("Loading sentence-transformer model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:
            logger.warning(
                "Could not load sentence-transformer '%s' (%s). Using lightweight hash embeddings.",
                self.model_name,
                exc,
            )
            self._fallback_mode = True

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts into float vectors."""
        self._ensure_model()
        if self._model is not None:
            vectors = self._model.encode(list(texts), normalize_embeddings=True)
            return [vec.tolist() for vec in vectors]
        return [_hash_embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([query])[0]


def _hash_embed(text: str, dim: int = 384) -> list[float]:
    """Deterministic bag-of-words hash embedding fallback for offline/restricted environments."""
    import hashlib
    import math

    vec = [0.0] * dim
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@lru_cache(maxsize=2)
def get_embedding_service(model_name: str | None = None) -> EmbeddingService:
    """Return a cached EmbeddingService instance."""
    return EmbeddingService(model_name=model_name)
