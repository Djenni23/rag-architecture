"""Re-ranking: the post-retrieval stage of Advanced RAG (slides 17-19).

Slide 17: "Common Approach is Re-Ranking: relocation of relevant context,
recalculating the semantic similarity between query and relevant chunks."

Slide 19: "We want to limit the number of records / chunks we want to give to
the LLM. We need a reranker to get the most relevant item to the top. The
ranker is not compressing into vectors. Theoretically, it loses less
information."

That last line is the whole point. A bi-encoder compresses the query and the
chunk into one vector each *independently*, then compares them - information
is lost before the comparison happens. A cross-encoder reads the query and
the chunk *together* and scores the pair directly, so nothing is compressed
away. It is far too slow to run over a whole corpus, so the pipeline is:
retrieve many candidates cheaply, then re-rank the shortlist accurately.
"""
from __future__ import annotations

import logging
from collections import Counter
from functools import lru_cache
from typing import Any, Protocol, runtime_checkable

from .config import RerankConfig
from .query import tokenize, treat_query
from .vectorstore import ScoredChunk

logger = logging.getLogger(__name__)


@runtime_checkable
class Reranker(Protocol):
    """Interface every re-ranking strategy satisfies."""

    name: str

    def rerank(
        self, query: str, candidates: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]: ...


@lru_cache(maxsize=2)
def _shared_cross_encoder(model_name: str) -> Any:
    """One copy per process; see the note in embeddings.py."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


class CrossEncoderReranker:
    """Transformer cross-encoder: reads (query, chunk) pairs jointly."""

    name = "cross-encoder"

    def __init__(self, config: RerankConfig) -> None:
        self.model = _shared_cross_encoder(config.model_name)
        self.model_name = config.model_name

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.text) for c in candidates])
        reranked = [
            ScoredChunk(candidate.chunk, float(score), "cross-encoder")
            for candidate, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda s: -s.score)
        return reranked[:top_k]


class LexicalOverlapReranker:
    """Dependency-free fallback reranker.

    Scores a pair on evidence a bi-encoder's single vector tends to blur:
    how many distinct query terms actually occur in the chunk, whether they
    appear as a contiguous phrase, and a penalty for padding. Weaker than a
    cross-encoder, but it keeps Advanced RAG runnable with no model download.
    """

    name = "lexical"

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        query_terms = [t for t in treat_query(query) if len(t) > 2]
        if not query_terms or not candidates:
            return candidates[:top_k]
        unique_terms = set(query_terms)
        reranked: list[ScoredChunk] = []
        for candidate in candidates:
            tokens = tokenize(candidate.chunk.text)
            counts = Counter(tokens)
            covered = sum(1 for term in unique_terms if counts[term])
            coverage = covered / len(unique_terms)  # recall of query terms
            density = sum(counts[t] for t in unique_terms) / max(len(tokens), 1)
            phrase = 0.0
            if len(query_terms) > 1:
                joined = " ".join(tokens)
                bigrams = [f"{a} {b}" for a, b in zip(query_terms, query_terms[1:])]
                phrase = sum(1 for bigram in bigrams if bigram in joined) / len(bigrams)
            # Coverage dominates; the retriever's own score breaks near-ties.
            score = 0.6 * coverage + 0.2 * phrase + 0.1 * min(density * 10, 1.0) + 0.1 * candidate.score
            reranked.append(ScoredChunk(candidate.chunk, float(score), "lexical-rerank"))
        reranked.sort(key=lambda s: -s.score)
        return reranked[:top_k]


class NoOpReranker:
    """Used by Naive RAG: keep the retriever's order untouched."""

    name = "none"

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        return candidates[:top_k]


def build_reranker(config: RerankConfig) -> Reranker:
    """Instantiate the configured reranker, degrading gracefully."""
    if not config.enabled:
        return NoOpReranker()
    if config.backend in {"auto", "cross-encoder"}:
        try:
            reranker = CrossEncoderReranker(config)
            logger.info("Reranker: %s", reranker.model_name)
            return reranker
        except Exception as exc:
            if config.backend == "cross-encoder":
                raise
            logger.warning("Cross-encoder unavailable (%s); using lexical reranker", exc)
    return LexicalOverlapReranker()
