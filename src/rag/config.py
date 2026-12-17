"""Central configuration for the RAG system.

Every knob of the pipeline lives here, so a module can be swapped without
touching the rest of the code (see "Modular RAG", course slide 20).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"


@dataclass
class ChunkingConfig:
    """Step 1 of the retrieval pipeline (slides 6-11)."""

    strategy: str = "recursive"  # recursive | sentence | fixed
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120  # characters kept between neighbours
    min_chunk_size: int = 80  # drop fragments smaller than this


@dataclass
class EmbeddingConfig:
    """Step 2: text -> high-dimensional vectors."""

    # MiniLM-L6-v2 is the embedding model named on slide 14.
    model_name: str = os.getenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    # Overridable so tests and CI can skip the model download.
    backend: str = os.getenv("RAG_EMBEDDING_BACKEND", "auto")  # auto | sentence-transformers | hashing
    batch_size: int = 32
    normalize: bool = True


@dataclass
class RetrievalConfig:
    """Steps 4-6: query embedding, vector search, chunk selection."""

    mode: str = "hybrid"  # dense | bm25 | hybrid  ("mixed retrieval", slide 17)
    top_k: int = 5  # chunks handed to the LLM
    candidate_k: int = 20  # chunks fetched before re-ranking
    hybrid_alpha: float = 0.6  # weight of dense vs lexical score
    store: str = "numpy"  # numpy | chroma  (Chroma is named on slide 14)


@dataclass
class RerankConfig:
    """Post-retrieval re-ranking (slides 17-19)."""

    enabled: bool = True
    backend: str = "auto"  # auto | cross-encoder | lexical
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Below this score the pipeline refuses to answer. The cross-encoder is
    # trained on relevant/irrelevant pairs and its output is a logit about
    # that question, so the number means something; see pipeline.grounded.
    #
    # Measured, not guessed: over the 25 evaluation questions the lowest
    # top score is -7.86, and questions with nothing to do with the corpus
    # land near -11.1. -9.5 sits in that gap. It is the widest margin
    # available and it is not a clean separation - see the README on what
    # this does not catch.
    min_score: float = -9.5


@dataclass
class GenerationConfig:
    """Text generation stage (slide 5)."""

    backend: str = "auto"  # auto | ollama | openai | extractive
    model_name: str = os.getenv("RAG_LLM_MODEL", "llama3.2")
    openai_model: str = os.getenv("RAG_OPENAI_MODEL", "gpt-4o-mini")
    # Any OpenAI-compatible endpoint, not OpenAI's alone: Groq, OpenRouter
    # and Together all speak the same /chat/completions dialect, and some of
    # them have a free tier, which is the difference between this project
    # having a generative backend on a hosted deployment and not having one.
    # Empty means OpenAI itself.
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    temperature: float = 0.1  # low: we want grounded answers, not creativity
    max_tokens: int = 600


@dataclass
class RAGConfig:
    """Full system configuration."""

    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    corpus_dir: Path = RAW_DIR
    index_dir: Path = INDEX_DIR

    @classmethod
    def naive(cls) -> "RAGConfig":
        """Naive RAG (slides 14-15): dense search only, no re-ranking."""
        cfg = cls()
        cfg.retrieval.mode = "dense"
        cfg.rerank.enabled = False
        return cfg

    @classmethod
    def advanced(cls) -> "RAGConfig":
        """Advanced RAG (slides 16-19): hybrid retrieval + re-ranking."""
        cfg = cls()
        cfg.retrieval.mode = "hybrid"
        cfg.rerank.enabled = True
        return cfg
