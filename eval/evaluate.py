"""Retrieval evaluation - the metrics listed on course slide 51.

    Recall@k  "the percentage of correct documents returned by the retriever
              in response to a query"
    MRR       "to measure the order in which the documents are returned"
    mAP       "same as MRR, but this one cares if incorrect documents appear"
    Accuracy  "if I know X query must result into Y document, let's ensure
              the retrieval correctly returns it" (unit testing)

Run:  python eval/evaluate.py
      python eval/evaluate.py --top-k 3 --configs naive,advanced
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import RAGConfig  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.vectorstore import ScoredChunk  # noqa: E402

logger = logging.getLogger("evaluate")


# --------------------------------------------------------------------- metrics
def recall_at_k(retrieved_pages: list[int], relevant_pages: set[int], k: int) -> float:
    """Share of the relevant pages that appear in the top k.

    Note on slide decks: a question answered by one slide cannot have its
    recall raised by retrieving more copies of it, so recall is capped by how
    many distinct relevant pages exist.
    """
    if not relevant_pages:
        return 0.0
    hits = relevant_pages & set(retrieved_pages[:k])
    return len(hits) / min(len(relevant_pages), k) if k < len(relevant_pages) else len(hits) / len(relevant_pages)


def reciprocal_rank(retrieved_pages: list[int], relevant_pages: set[int]) -> float:
    """1 / rank of the first relevant result; 0 if none was retrieved."""
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            return 1.0 / rank
    return 0.0


def average_precision(retrieved_pages: list[int], relevant_pages: set[int]) -> float:
    """Mean of the precisions measured at each relevant hit.

    Unlike MRR this keeps falling when irrelevant results sit near the top,
    which is the distinction slide 51 draws between the two.
    """
    if not relevant_pages:
        return 0.0
    hits = 0
    precision_sum = 0.0
    seen: set[int] = set()
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages and page not in seen:
            seen.add(page)
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant_pages), len(retrieved_pages) or 1)


def hit_at_k(retrieved_pages: list[int], relevant_pages: set[int], k: int) -> float:
    """Accuracy / unit-testing metric: did any correct page come back at all?"""
    return 1.0 if relevant_pages & set(retrieved_pages[:k]) else 0.0


# ------------------------------------------------------------------ evaluation
@dataclass
class QuestionResult:
    id: str
    question: str
    topic: str
    relevant_pages: list[int]
    retrieved_pages: list[int]
    recall: float
    reciprocal_rank: float
    average_precision: float
    hit: float
    latency_ms: float


@dataclass
class ConfigResult:
    config: str
    components: dict[str, str]
    top_k: int
    questions: int
    recall_at_k: float
    mrr: float
    map: float
    accuracy: float
    mean_latency_ms: float
    per_question: list[QuestionResult]

    def summary_row(self) -> str:
        return (
            f"| {self.config} | {self.recall_at_k:.3f} | {self.mrr:.3f} | "
            f"{self.map:.3f} | {self.accuracy:.3f} | {self.mean_latency_ms:.0f} |"
        )


def pages_of(sources: list[ScoredChunk]) -> list[int]:
    """Pages of the retrieved chunks, in rank order, duplicates removed."""
    pages: list[int] = []
    for scored in sources:
        page = scored.chunk.metadata.get("page")
        if page is not None and page not in pages:
            pages.append(int(page))
    return pages


def evaluate_pipeline(pipeline: RAGPipeline, questions: list[dict], top_k: int, name: str) -> ConfigResult:
    results: list[QuestionResult] = []
    for item in questions:
        relevant = set(item["relevant_pages"])
        started = time.perf_counter()
        sources, _candidates, _timings = pipeline.retrieve(item["question"])
        latency = (time.perf_counter() - started) * 1000
        retrieved = pages_of(sources)
        results.append(
            QuestionResult(
                id=item["id"],
                question=item["question"],
                topic=item.get("topic", ""),
                relevant_pages=sorted(relevant),
                retrieved_pages=retrieved,
                recall=recall_at_k(retrieved, relevant, top_k),
                reciprocal_rank=reciprocal_rank(retrieved, relevant),
                average_precision=average_precision(retrieved, relevant),
                hit=hit_at_k(retrieved, relevant, top_k),
                latency_ms=latency,
            )
        )

    count = max(len(results), 1)
    return ConfigResult(
        config=name,
        components=pipeline.describe(),
        top_k=top_k,
        questions=len(results),
        recall_at_k=sum(r.recall for r in results) / count,
        mrr=sum(r.reciprocal_rank for r in results) / count,
        map=sum(r.average_precision for r in results) / count,
        accuracy=sum(r.hit for r in results) / count,
        mean_latency_ms=sum(r.latency_ms for r in results) / count,
        per_question=results,
    )


def make_config(name: str, top_k: int) -> RAGConfig:
    """Build one of the named architectures from the course deck."""
    builders = {
        "naive": RAGConfig.naive,        # dense only, no reranking (slides 14-15)
        "advanced": RAGConfig.advanced,  # hybrid + reranking (slides 16-19)
    }
    if name == "bm25-only":
        config = RAGConfig()
        config.retrieval.mode = "bm25"
        config.rerank.enabled = False
    elif name == "hybrid-no-rerank":
        config = RAGConfig()
        config.retrieval.mode = "hybrid"
        config.rerank.enabled = False
    elif name in builders:
        config = builders[name]()
    else:
        raise SystemExit(f"Unknown configuration: {name!r}")
    config.retrieval.top_k = top_k
    config.generation.backend = "extractive"  # generation is not under test here
    return config


def write_report(results: list[ConfigResult], output_dir: Path, top_k: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
    )

    lines = [
        "# Retrieval evaluation",
        "",
        f"Metrics from course slide 51, measured at top-k = {top_k} over "
        f"{results[0].questions} gold questions, on the committed corpus "
        f"only (the slide deck and the six papers; documents uploaded into "
        f"`data/raw/custom/` are excluded so the run is reproducible).",
        "",
        "| configuration | Recall@k | MRR | mAP | Accuracy | latency (ms) |",
        "|---|---|---|---|---|---|",
        *[r.summary_row() for r in results],
        "",
        "## Active components per configuration",
        "",
    ]
    for result in results:
        lines.append(f"**{result.config}**")
        lines.extend(f"- {key}: `{value}`" for key, value in result.components.items())
        lines.append("")

    baseline = results[0]
    hardest = sorted(baseline.per_question, key=lambda q: (q.hit, q.reciprocal_rank))[:5]
    lines += [
        f"## Hardest questions for `{baseline.config}`",
        "",
        "| id | question | expected | retrieved | RR |",
        "|---|---|---|---|---|",
        *[
            f"| {q.id} | {q.question} | {q.relevant_pages} | {q.retrieved_pages} | {q.reciprocal_rank:.2f} |"
            for q in hardest
        ],
        "",
    ]
    report = output_dir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality (course slide 51).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--configs", default="naive,bm25-only,hybrid-no-rerank,advanced",
        help="comma-separated: naive, bm25-only, hybrid-no-rerank, advanced",
    )
    parser.add_argument("--questions", type=Path, default=Path(__file__).parent / "questions.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    gold = json.loads(args.questions.read_text(encoding="utf-8"))
    questions = gold["questions"]
    print(f"Evaluating {len(questions)} questions at top-k={args.top_k}\n")

    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    results: list[ConfigResult] = []
    base: RAGPipeline | None = None

    for name in names:
        config = make_config(name, args.top_k)
        if base is None:
            # The gold questions are about the committed corpus, so the
            # user's own uploads are left out: the numbers in the report must
            # be reproducible from a fresh clone.
            base = RAGPipeline(config, label=name).index(
                persist=False, exclude_collections=("custom",)
            )
            pipeline = base
        else:
            # Same chunks and embeddings for every configuration: only the
            # retrieval strategy is under test, so embed the corpus once.
            pipeline = base.clone_with(config, name)
        result = evaluate_pipeline(pipeline, questions, args.top_k, name)
        results.append(result)
        print(
            f"{name:>18}  Recall@{args.top_k}={result.recall_at_k:.3f}  "
            f"MRR={result.mrr:.3f}  mAP={result.map:.3f}  "
            f"Acc={result.accuracy:.3f}  {result.mean_latency_ms:.0f}ms"
        )

    report = write_report(results, args.output, args.top_k)
    print(f"\nReport written to {report}")


if __name__ == "__main__":
    main()
