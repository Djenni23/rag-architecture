"""Retrieval: query embedding, search and chunk selection (slides 6-12).

Three retrievers:
  * dense  - semantic search over embeddings (the Naive RAG path, slide 14)
  * bm25   - classic lexical search, strong on exact terms and acronyms
  * hybrid - "mixed retrieval", listed as a pre-retrieval optimisation on
             slide 17, and the default here

Why hybrid: dense search finds "fast food produces fat" from the query
"is food ok?" (slide 15) but can miss a rare literal token such as "LoRA";
BM25 does the opposite. Fusing both addresses the low-precision and
low-recall failures listed on slide 16.
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Protocol, runtime_checkable

import numpy as np

from .chunking import Chunk
from .config import RetrievalConfig
from .embeddings import Embedder
from .query import available_acronyms, tokenize, treat_query
from .vectorstore import ScoredChunk, VectorStore

logger = logging.getLogger(__name__)


@runtime_checkable
class Retriever(Protocol):
    """Interface every retrieval strategy satisfies."""

    name: str

    def retrieve(self, query: str, top_k: int) -> list[ScoredChunk]: ...


class DenseRetriever:
    """Semantic search: embed the query, find the nearest vectors."""

    name = "dense"

    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int) -> list[ScoredChunk]:
        # Same embedder as the corpus, so query and chunks share a space.
        return self.store.search(self.embedder.embed_query(query), top_k=top_k)


class BM25Retriever:
    """Okapi BM25 lexical ranking, implemented directly for transparency.

    score(q, d) = sum over query terms of
        IDF(t) * (f(t,d) * (k1 + 1)) / (f(t,d) + k1 * (1 - b + b * |d|/avgdl))
    """

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        # Which acronym expansions this corpus actually uses. Computed once
        # here rather than per query, and it keeps the lexical side honest
        # when the indexed documents have nothing to do with the course.
        self.acronyms = available_acronyms(" ".join(c.text for c in chunks))
        self.doc_lengths = np.array([len(t) or 1 for t in self.doc_tokens], dtype=np.float32)
        self.avg_length = float(self.doc_lengths.mean()) if len(chunks) else 1.0
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        document_frequency = Counter()
        for tokens in self.doc_tokens:
            document_frequency.update(set(tokens))
        total = max(len(chunks), 1)
        # Smoothed IDF: rare terms weigh more than common ones.
        self.idf = {
            term: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def retrieve(self, query: str, top_k: int) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        # Query treatment (slide 12, component G): drop filler words so one
        # informative term is not outweighed by six common ones.
        for term in treat_query(query, acronyms=self.acronyms):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, frequencies in enumerate(self.term_frequencies):
                frequency = frequencies.get(term)
                if not frequency:
                    continue
                norm = 1.0 - self.b + self.b * self.doc_lengths[index] / self.avg_length
                scores[index] += idf * (frequency * (self.k1 + 1.0)) / (frequency + self.k1 * norm)
        top_k = min(top_k, len(scores))
        candidates = np.argpartition(-scores, top_k - 1)[:top_k]
        ordered = [i for i in candidates[np.argsort(-scores[candidates])] if scores[i] > 0]
        return [ScoredChunk(self.chunks[i], float(scores[i]), "bm25") for i in ordered]


class HybridRetriever:
    """Fuse dense and lexical rankings with Reciprocal Rank Fusion.

    RRF combines *ranks* rather than raw scores, so a cosine similarity and a
    BM25 score - which live on completely different scales - can be merged
    without calibrating either one:  score(d) = sum 1 / (k + rank_i(d))
    """

    name = "hybrid"

    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever, alpha: float = 0.6, rrf_k: int = 60) -> None:
        self.dense, self.bm25 = dense, bm25
        self.alpha = alpha  # weight given to the dense ranking
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int) -> list[ScoredChunk]:
        pool = max(top_k * 2, 20)
        fused: dict[int, float] = {}
        found: dict[int, Chunk] = {}
        for retriever, weight in ((self.dense, self.alpha), (self.bm25, 1.0 - self.alpha)):
            for rank, scored in enumerate(retriever.retrieve(query, pool), start=1):
                key = scored.chunk.chunk_id
                fused[key] = fused.get(key, 0.0) + weight / (self.rrf_k + rank)
                found[key] = scored.chunk
        ranked = sorted(fused.items(), key=lambda item: -item[1])[:top_k]
        return [ScoredChunk(found[key], score, "hybrid") for key, score in ranked]


def build_retriever(
    config: RetrievalConfig, store: VectorStore, embedder: Embedder, chunks: list[Chunk]
) -> Retriever:
    """Return the retriever named by the configuration."""
    dense = DenseRetriever(store, embedder)
    if config.mode == "dense":
        return dense
    bm25 = BM25Retriever(chunks)
    if config.mode == "bm25":
        return bm25
    if config.mode == "hybrid":
        return HybridRetriever(dense, bm25, alpha=config.hybrid_alpha)
    raise ValueError(f"Unknown retrieval mode: {config.mode!r}")
