"""Command-line question answering.

Run:  python scripts/ask.py "What is a reranker?"
      python scripts/ask.py "What is LoRA?" --architecture naive --json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import RAGConfig  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the RAG system a question.")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--architecture", choices=["naive", "advanced"], default="advanced")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--reuse-index", action="store_true", help="load the saved index instead of re-indexing")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    config = (RAGConfig.naive if args.architecture == "naive" else RAGConfig.advanced)()
    config.retrieval.top_k = args.top_k
    pipeline = RAGPipeline(config, label=args.architecture)
    pipeline.load_index() if args.reuse_index else pipeline.index(persist=False)

    answer = pipeline.answer(" ".join(args.question))
    if args.as_json:
        print(json.dumps(answer.to_dict(), indent=2, ensure_ascii=False))
        return

    print(f"\nQ: {answer.query}\n")
    print(answer.answer)
    print("\nSources:")
    for rank, scored in enumerate(answer.sources, start=1):
        print(f"  [{rank}] {scored.chunk.citation}  (score {scored.score:.3f}, {scored.stage})")
    print("\nTimings:", {k: f"{v * 1000:.0f}ms" for k, v in answer.timings.items()})


if __name__ == "__main__":
    main()
