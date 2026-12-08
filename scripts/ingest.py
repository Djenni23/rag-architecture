"""Build and persist the vector index (steps 1-3 of slide 6).

Run:  python scripts/ingest.py
      python scripts/ingest.py --corpus data/raw/course --chunk-size 600
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import RAGConfig  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Index the corpus for RAG.")
    parser.add_argument("--corpus", type=Path, default=None, help="corpus directory")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--strategy", choices=["recursive", "sentence", "fixed"], default=None)
    parser.add_argument("--embedding", choices=["auto", "sentence-transformers", "hashing"], default="auto")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    config = RAGConfig.advanced()
    config.embedding.backend = args.embedding
    if args.chunk_size:
        config.chunking.chunk_size = args.chunk_size
    if args.overlap is not None:
        config.chunking.chunk_overlap = args.overlap
    if args.strategy:
        config.chunking.strategy = args.strategy

    pipeline = RAGPipeline(config, label="advanced").index(args.corpus, persist=True)
    print("\nIndex built:")
    for key, value in pipeline.describe().items():
        print(f"  {key:<16} {value}")
    print(f"\nSaved to {config.index_dir}")


if __name__ == "__main__":
    main()
