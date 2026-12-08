"""Embeddings: step 2 of the pipeline (slide 6).

"The embedding model converts the text into a numerical form, specifically
into high-dimensional vectors [...] where similar meanings are represented by
vectors that are close to each other in the vector space."

The same model must embed both the corpus and the query (slide 6, point 3),
which is why a single object owns both ``embed_documents`` and ``embed_query``.
"""
from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .config import EmbeddingConfig

logger = logging.getLogger(__name__)
_TOKEN = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    """Interface every embedding backend implements (Modular RAG, slide 20)."""

    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale rows to unit length, so a dot product equals cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


@lru_cache(maxsize=2)
def _shared_transformer(model_name: str) -> Any:
    """One copy of each model per process.

    The weights are read-only and identical for every caller, but they are
    also the largest thing in memory. Building an embedder per pipeline -
    and the app builds one per architecture, and now one per visitor who
    uploads - would hold a separate copy of each.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class SentenceTransformerEmbedder:
    """Transformer embeddings - MiniLM-L6-v2 is the model named on slide 14.

    These are *context-aware* representations (slide 4): unlike Word2Vec, the
    same word gets a different vector depending on the sentence it sits in.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        self.model = _shared_transformer(config.model_name)
        self.name = f"sentence-transformers:{config.model_name}"
        # Renamed in sentence-transformers 6.x; support both.
        dimension_of = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dimension = int(dimension_of())

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=len(texts) > 256,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]


class HashingEmbedder:
    """Dependency-free fallback: the hashing trick over character n-grams.

    This is *not* context-aware and performs clearly worse than MiniLM, but it
    needs no model download, so the app still runs on a machine without
    PyTorch. The evaluation script quantifies the gap between the two.
    """

    def __init__(self, config: EmbeddingConfig, dimension: int = 512) -> None:
        self.config = config
        self.dimension = dimension
        self.name = f"hashing:{dimension}d"

    @staticmethod
    def _features(text: str) -> list[str]:
        tokens = _TOKEN.findall(text.lower())
        bigrams = [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        return tokens + bigrams

    def _encode_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0  # signed hashing limits collisions
            vector[index] += sign
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        matrix = np.vstack([self._encode_one(t) for t in texts]) if texts else np.zeros((0, self.dimension), dtype=np.float32)
        return _l2_normalize(matrix) if self.config.normalize else matrix

    def embed_query(self, text: str) -> np.ndarray:
        vector = self._encode_one(text)[None, :]
        return (_l2_normalize(vector) if self.config.normalize else vector)[0]


def build_embedder(config: EmbeddingConfig | None = None) -> Embedder:
    """Instantiate the configured backend, falling back when unavailable."""
    config = config or EmbeddingConfig()
    if config.backend in {"auto", "sentence-transformers"}:
        try:
            embedder = SentenceTransformerEmbedder(config)
            logger.info("Embedding backend: %s (%dd)", embedder.name, embedder.dimension)
            return embedder
        except Exception as exc:
            if config.backend == "sentence-transformers":
                raise
            logger.warning("sentence-transformers unavailable (%s); using hashing embedder", exc)
    embedder = HashingEmbedder(config)
    logger.info("Embedding backend: %s (%dd)", embedder.name, embedder.dimension)
    return embedder
