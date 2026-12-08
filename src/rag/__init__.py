"""A modular Retrieval-Augmented Generation system.

Implements the three architectures described in the course deck
"Masterclass - Retrieval-augmented generation": Naive, Advanced and Modular
RAG, with retrieval evaluation metrics.
"""
from .config import RAGConfig
from .pipeline import RAGAnswer, RAGPipeline, build_advanced_pipeline, build_naive_pipeline

__version__ = "1.0.0"
__all__ = [
    "RAGConfig", "RAGPipeline", "RAGAnswer",
    "build_naive_pipeline", "build_advanced_pipeline",
]
