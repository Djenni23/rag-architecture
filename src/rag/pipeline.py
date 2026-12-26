"""Pipeline orchestration: the three RAG architectures of slide 13.

    Naive RAG     -> dense retrieval, no re-ranking                (slides 14-15)
    Advanced RAG  -> hybrid retrieval + re-ranking                 (slides 16-19)
    Modular RAG   -> every component swappable at construction     (slide 20)

All three are the *same* class with a different configuration. That is
precisely the property slide 20 describes: "addition of modules, replacement
of modules, reconfiguration of modules".
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .chunking import Chunk, chunk_corpus
from .config import RAGConfig
from .embeddings import Embedder, build_embedder
from .generator import ExtractiveGenerator, Generator, build_generator, tidy
from .loaders import LoadFailure, load_corpus
from .reranker import Reranker, build_reranker
from .retriever import Retriever, build_retriever
from .vectorstore import NumpyVectorStore, ScoredChunk, VectorStore, build_store

logger = logging.getLogger(__name__)


@dataclass
class RAGAnswer:
    """The answer plus the full trace of how it was produced."""

    query: str
    answer: str
    sources: list[ScoredChunk]
    candidates: list[ScoredChunk] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    components: dict[str, str] = field(default_factory=dict)
    # False when the pipeline declined to answer. The passages are still
    # attached: they are what it looked at, not what it is claiming.
    grounded: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "timings_ms": {k: round(v * 1000, 1) for k, v in self.timings.items()},
            "components": self.components,
            "grounded": self.grounded,
        }


class RAGPipeline:
    """A configurable RAG system."""

    def __init__(self, config: RAGConfig | None = None, label: str = "modular") -> None:
        self.config = config or RAGConfig()
        self.label = label
        self.chunks: list[Chunk] = []
        # Documents found but not readable, for the UI to report.
        self.load_failures: list[LoadFailure] = []
        # Populated by index() or load_index(); None until then.
        self.store: VectorStore | None = None
        self.embedder: Embedder | None = None
        self.retriever: Retriever | None = None
        self.reranker: Reranker | None = None
        self.generator: Generator | None = None
        self._indexed = False

    # ---------------------------------------------------------------- indexing
    def index(
        self,
        corpus_dir: Path | None = None,
        persist: bool = True,
        exclude_collections: Iterable[str] = (),
        extra_dirs: Iterable[Path] = (),
    ) -> "RAGPipeline":
        """Run steps 1-3: load, chunk, embed and store the corpus.

        ``exclude_collections`` skips top-level folders of the corpus; the
        evaluation passes ``("custom",)`` to stay reproducible.

        ``extra_dirs`` are indexed alongside it. The app gives each visitor
        of a shared deployment their own, so that one person's upload is
        part of their index and of nobody else's.
        """
        corpus_dir = Path(corpus_dir or self.config.corpus_dir)
        started = time.perf_counter()

        self.load_failures = []
        documents = load_corpus(
            corpus_dir, failures=self.load_failures,
            exclude_collections=exclude_collections,
        )
        for extra in extra_dirs:
            extra = Path(extra)
            if extra.exists():
                documents.extend(load_corpus(extra, failures=self.load_failures))
        if not documents:
            raise RuntimeError(
                f"No readable documents found in {corpus_dir}. "
                "Drop PDF/TXT/MD/DOCX/PPTX files there and re-run."
            )
        self.chunks = chunk_corpus(documents, self.config.chunking)
        if not self.chunks:
            raise RuntimeError("Documents loaded but produced no chunks; check chunking settings.")

        self.embedder = build_embedder(self.config.embedding)
        vectors = self.embedder.embed_documents([c.text for c in self.chunks])

        self.store = build_store(self.config.retrieval.store, self.config.index_dir)
        self.store.add(self.chunks, vectors)

        self._build_components()
        self._indexed = True
        elapsed = time.perf_counter() - started
        logger.info(
            "Indexed %d documents -> %d chunks in %.1fs (%s)",
            len(documents), len(self.chunks), elapsed, self.embedder.name,
        )
        if persist and isinstance(self.store, NumpyVectorStore):
            self.store.save(self.config.index_dir)
        return self

    def load_index(self) -> "RAGPipeline":
        """Reuse a saved index instead of re-embedding the corpus."""
        self.store = NumpyVectorStore.load(self.config.index_dir)
        self.chunks = self.store.chunks
        self.embedder = build_embedder(self.config.embedding)
        self._build_components()
        self._indexed = True
        return self

    def clone_with(self, config: RAGConfig, label: str) -> "RAGPipeline":
        """Reuse this index with a different retrieval / generation setup.

        Embedding a corpus is the expensive step, and it does not depend on
        the retrieval strategy. The evaluation script compares four
        configurations over one fixed index, so it embeds once and clones.
        Only valid while chunking and embedding are identical, which is
        enforced here rather than trusted.
        """
        self._require_index()
        if config.chunking != self.config.chunking:
            raise ValueError("clone_with requires identical chunking configuration")
        if config.embedding != self.config.embedding:
            raise ValueError("clone_with requires identical embedding configuration")
        clone = RAGPipeline(config, label=label)
        clone.chunks = self.chunks
        clone.load_failures = self.load_failures
        clone.store = self.store
        clone.embedder = self.embedder
        clone._build_components()
        clone._indexed = True
        return clone

    def _build_components(self) -> None:
        if self.store is None or self.embedder is None:
            raise RuntimeError("Index the corpus before building the components.")
        self.retriever = build_retriever(self.config.retrieval, self.store, self.embedder, self.chunks)
        self.reranker = build_reranker(self.config.rerank)
        self.generator = build_generator(self.config.generation)

    # ----------------------------------------------------------------- querying
    def retrieve(self, query: str) -> tuple[list[ScoredChunk], list[ScoredChunk], dict[str, float]]:
        """Retrieval only - used by the evaluation script (slide 51)."""
        retriever, reranker = self._require_index()
        retrieval_config = self.config.retrieval
        # Over-fetch, then let the reranker pick the final top_k (slide 19).
        fetch_k = retrieval_config.candidate_k if self.config.rerank.enabled else retrieval_config.top_k

        started = time.perf_counter()
        candidates = retriever.retrieve(query, fetch_k)
        retrieval_time = time.perf_counter() - started

        started = time.perf_counter()
        sources = reranker.rerank(query, candidates, retrieval_config.top_k)
        rerank_time = time.perf_counter() - started

        return sources, candidates, {"retrieval": retrieval_time, "rerank": rerank_time}

    def answer(self, query: str) -> RAGAnswer:
        """Full pipeline: retrieve, re-rank, generate."""
        if not query.strip():
            raise ValueError("Query must not be empty")
        sources, candidates, timings = self.retrieve(query)

        if not sources:
            return RAGAnswer(
                query=query,
                answer="No relevant passage was retrieved for this question.",
                sources=[], candidates=candidates, timings=timings,
                components=self.describe(),
            )

        if not self.grounded(sources):
            return RAGAnswer(
                query=query,
                answer=(
                    "Nothing in the indexed documents answers this question. "
                    "The closest passages are below, but the re-ranker scored "
                    "them as unrelated to what was asked, so quoting them as "
                    "an answer would be inventing one."
                ),
                sources=sources, candidates=candidates, timings=timings,
                components=self.describe(), grounded=False,
            )

        started = time.perf_counter()
        try:
            assert self.generator is not None  # guaranteed by _require_index above
            text = self.generator.generate(query, sources)
        except Exception as exc:
            # Fall back to the extractive backend rather than printing the
            # best passage raw. A passage is whatever the document happens
            # to contain - in a revision guide, the question itself, its
            # number and the question after it - and showing it under a
            # failure message reads as the system answering a question with
            # that question. The extractive backend quotes the same corpus
            # but selects sentences that answer, and declines when none do.
            logger.error("Generation failed (%s); falling back to extraction", exc)
            text = ExtractiveGenerator(self.config.generation).generate(query, sources)
            text = f"[generation unavailable: {exc}]\n\n{text}"
        timings["generation"] = time.perf_counter() - started

        # One place, after every backend and after the fallback: what a
        # model writes has to be rewritten the same way whoever generated it.
        text = tidy(text, len(sources))

        return RAGAnswer(
            query=query, answer=text, sources=sources, candidates=candidates,
            timings=timings, components=self.describe(),
        )

    def grounded(self, sources: list[ScoredChunk]) -> bool:
        """Whether the retrieved passages are worth answering from.

        Only the cross-encoder can be asked this. It is trained on pairs
        labelled relevant or not, and its output is a logit about exactly
        that, so a threshold on it means something. A cosine similarity or
        a BM25 score has no such zero: the top result of any query scores
        well simply by being the top result, which is why a system without
        this stage will always produce an answer, however unrelated.

        So the floor applies where there is a calibrated scale, and the
        other configurations answer as before. That gap is a property of
        the architectures, not an oversight.
        """
        if not sources:
            return False
        top = sources[0]
        if top.stage != "cross-encoder":
            return True
        return top.score >= self.config.rerank.min_score

    # ------------------------------------------------------------------ helpers
    def describe(self) -> dict[str, str]:
        """Which module is active in each slot - the Modular RAG view."""
        return {
            "architecture": self.label,
            "chunking": f"{self.config.chunking.strategy} ({self.config.chunking.chunk_size} chars, {self.config.chunking.chunk_overlap} overlap)",
            "embedding": getattr(self.embedder, "name", "n/a"),
            "vector_store": getattr(self.store, "name", "n/a"),
            "retriever": getattr(self.retriever, "name", "n/a"),
            "reranker": getattr(self.reranker, "name", "n/a"),
            "generator": getattr(self.generator, "name", "n/a"),
            "chunks_indexed": str(len(self.chunks)),
        }

    def _require_index(self) -> tuple[Retriever, Reranker]:
        """Assert the pipeline is usable and hand back the narrowed components."""
        if not self._indexed or self.retriever is None or self.reranker is None:
            raise RuntimeError("Pipeline is not indexed yet; call index() or load_index() first.")
        return self.retriever, self.reranker


def build_naive_pipeline(corpus_dir: Path | None = None) -> RAGPipeline:
    """Naive RAG (slides 14-15): the baseline we measure against."""
    return RAGPipeline(RAGConfig.naive(), label="naive").index(corpus_dir)


def build_advanced_pipeline(corpus_dir: Path | None = None) -> RAGPipeline:
    """Advanced RAG (slides 16-19): hybrid retrieval plus re-ranking."""
    return RAGPipeline(RAGConfig.advanced(), label="advanced").index(corpus_dir)
