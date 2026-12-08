"""Vector database: steps 3, 5 and 6 of the pipeline (slides 6-11).

"The vector database is optimized for searching and retrieving vectors that
are close to each other in the vector space."

Two interchangeable backends: a transparent NumPy store (exact search, no
service to run) and Chroma, the vector database named on slide 14.
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .chunking import Chunk

logger = logging.getLogger(__name__)


@dataclass
class ScoredChunk:
    """A chunk with the score that caused it to be retrieved."""

    chunk: Chunk
    score: float
    stage: str = "dense"  # which component produced this score

    def to_dict(self) -> dict:
        return {
            "text": self.chunk.text,
            "citation": self.chunk.citation,
            "source": self.chunk.source,
            "chunk_id": self.chunk.chunk_id,
            "score": round(float(self.score), 4),
            "stage": self.stage,
        }


@runtime_checkable
class VectorStore(Protocol):
    """Interface both backends satisfy (Modular RAG, slide 20)."""

    name: str

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[ScoredChunk]: ...
    def __len__(self) -> int: ...


class NumpyVectorStore:
    """Exact nearest-neighbour search over an in-memory matrix.

    Exact rather than approximate: with a corpus of this size it is instant,
    and it removes recall loss from the index itself as a variable when we
    measure retrieval quality.
    """

    name = "numpy"

    def __init__(self) -> None:
        self.vectors: np.ndarray | None = None
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        vectors = np.asarray(vectors, dtype=np.float32)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
        self.chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[ScoredChunk]:
        if self.vectors is None or not len(self.chunks):
            return []
        # Vectors are L2-normalised, so this dot product is cosine similarity.
        scores = self.vectors @ np.asarray(query_vector, dtype=np.float32)
        top_k = min(top_k, len(scores))
        # argpartition finds the top-k without sorting the whole array.
        candidates = np.argpartition(-scores, top_k - 1)[:top_k]
        ordered = candidates[np.argsort(-scores[candidates])]
        return [ScoredChunk(self.chunks[i], float(scores[i]), "dense") for i in ordered]

    def __len__(self) -> int:
        return len(self.chunks)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors if self.vectors is not None else np.zeros((0, 0)))
        with open(directory / "chunks.pkl", "wb") as handle:
            pickle.dump(self.chunks, handle)
        (directory / "store.json").write_text(
            json.dumps({"backend": self.name, "chunks": len(self.chunks)}, indent=2), encoding="utf-8"
        )
        logger.info("Saved index (%d chunks) to %s", len(self.chunks), directory)

    @classmethod
    def load(cls, directory: Path) -> "NumpyVectorStore":
        directory = Path(directory)
        store = cls()
        vectors = np.load(directory / "vectors.npy")
        with open(directory / "chunks.pkl", "rb") as handle:
            store.chunks = pickle.load(handle)
        store.vectors = vectors if vectors.size else None
        logger.info("Loaded index (%d chunks) from %s", len(store.chunks), directory)
        return store


class ChromaVectorStore:
    """Chroma backend (slide 14), kept API-compatible with the NumPy store."""

    name = "chroma"

    def __init__(self, directory: Path, collection: str = "rag_corpus") -> None:
        import chromadb

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(directory / "chroma"))
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        ids = [str(c.chunk_id) for c in chunks]
        self.collection.add(
            ids=ids,
            embeddings=[v.tolist() for v in np.asarray(vectors, dtype=np.float32)],
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.metadata.get("page") or -1} for c in chunks],
        )
        self._chunks |= dict(zip(ids, chunks))

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[ScoredChunk]:
        result = self.collection.query(
            query_embeddings=[np.asarray(query_vector, dtype=np.float32).tolist()],
            n_results=min(top_k, max(self.collection.count(), 1)),
        )
        scored: list[ScoredChunk] = []
        for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
            chunk = self._chunks.get(chunk_id)
            if chunk is not None:
                scored.append(ScoredChunk(chunk, 1.0 - float(distance), "dense"))
        return scored

    def __len__(self) -> int:
        return self.collection.count()


def build_store(backend: str, directory: Path) -> VectorStore:
    """Factory so the backend is a one-line configuration change."""
    if backend == "chroma":
        try:
            return ChromaVectorStore(directory)
        except Exception as exc:
            logger.warning("Chroma unavailable (%s); using NumPy store", exc)
    return NumpyVectorStore()
