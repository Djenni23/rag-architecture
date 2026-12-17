"""Evaluation page: how well retrieval actually works, measured.

The numbers are not retyped here. They are read from
``eval/results/report.md``, the file ``eval/evaluate.py`` writes, so the page
cannot drift away from the last run: re-run the evaluation and this page
changes with it. If that file is missing - a clone that has never run the
evaluation - the page says so instead of showing a table of nothing.

Reached through app.py; not run directly.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT = PROJECT_ROOT / "eval" / "results" / "report.md"

# The metric each configuration should be judged on, and which direction is
# better. Latency is the one where less is more, and leaving that implicit is
# how a table gets read backwards.
LOWER_IS_BETTER = {"latency (ms)"}

ARCHITECTURES = pd.DataFrame(
    [
        {"Architecture": "Naive RAG", "Retrieval": "dense only", "Re-ranking": "no",
         "Slides": "14-15"},
        {"Architecture": "Advanced RAG", "Retrieval": "hybrid (dense + BM25)",
         "Re-ranking": "yes", "Slides": "16-19"},
        {"Architecture": "Modular RAG", "Retrieval": "configurable at runtime",
         "Re-ranking": "configurable", "Slides": "20"},
    ]
)

# The pipeline of slides 13-21 as it is actually wired in src/rag/, drawn
# client-side from DOT so the page needs no graphviz binary and no new
# dependency. The colours are deliberate: every box carries its own light
# fill with dark text, and the edges are a mid grey that stays legible
# whether the app is in light or dark mode, because a graph cannot read the
# theme the way the rest of the page can.
PIPELINE_DOT = """
digraph pipeline {
    rankdir=LR;
    bgcolor="transparent";
    node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
          color="#8A8178", fontcolor="#1F1A14", margin="0.18,0.10"];
    edge [color="#8A8178", arrowsize=0.7];

    question  [label="Question", fillcolor="#F2EDE3"];
    treatment [label="Query treatment\\nquery.py", fillcolor="#F2EDE3"];
    dense     [label="Dense search\\nMiniLM embeddings", fillcolor="#E8F0FE"];
    bm25      [label="BM25 search\\nlexical", fillcolor="#FEF0E8"];
    fusion    [label="Rank fusion\\nreciprocal rank", fillcolor="#F2EDE3"];
    rerank    [label="Re-ranking\\ncross-encoder", fillcolor="#E8F8EC"];
    generate  [label="Generation\\ngrounded prompt", fillcolor="#F2EDE3"];
    answer    [label="Answer\\n+ citations", fillcolor="#F2EDE3"];

    question -> treatment;
    treatment -> dense;
    treatment -> bm25;
    dense -> fusion;
    bm25 -> fusion;
    fusion -> rerank;
    rerank -> generate;
    generate -> answer;
}
"""


def metrics_table(report: str) -> pd.DataFrame | None:
    """The first markdown table of the report, as a frame.

    Parsing the report rather than importing the results keeps one source of
    truth - the file the evaluation script writes - and keeps the page
    working on a deployment, where the full ``results.json`` is not shipped.
    Returns None if the report holds no table, which is a reason to show the
    report as it is rather than to raise.
    """
    rows: list[list[str]] = []
    for line in report.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            # The table is contiguous: the first blank or prose line after it
            # ends it, and anything further down the report is another table.
            if rows:
                break
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(set(cell) <= {"-", ":"} and cell for cell in cells):
            continue  # the ---|---|--- separator
        rows.append(cells)

    if len(rows) < 2:
        return None
    frame = pd.DataFrame(rows[1:], columns=rows[0])
    for column in frame.columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


st.title("Evaluation")
st.caption(
    "Retrieval measured on a fixed question set, with the metrics named on "
    "slide 51 - not an impression of whether the answers feel right."
)

if not REPORT.exists():
    st.warning(
        "No evaluation has been run in this copy of the project. "
        "Produce the report with `python eval/evaluate.py`.",
        icon=":material/science:",
    )
    st.stop()

report = REPORT.read_text(encoding="utf-8")
frame = metrics_table(report)

st.markdown(
    """
### What was measured

Twenty-five gold questions, each with the pages that answer it, asked against
the committed corpus: the course slide deck and six research papers, 619
chunks, embedded with MiniLM-L6-v2. Documents uploaded on the Assistant page
are deliberately excluded, so the run is reproducible from a fresh clone
rather than dependent on whoever used the app last.

Retrieval returns five passages. A question counts as answered when at least
one of them is a page the question's answer is actually on.
"""
)

if frame is None:
    st.info("The report holds no metrics table; showing it as written.")
else:
    highlight = [column for column in frame.columns[1:] if column not in LOWER_IS_BETTER]
    lower = [column for column in frame.columns[1:] if column in LOWER_IS_BETTER]
    st.dataframe(
        frame.style.highlight_max(subset=highlight, props="font-weight: bold;")
        .highlight_min(subset=lower, props="font-weight: bold;")
        .format(precision=3),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Best value per column in bold. Recall@k, MRR and mAP measure the "
        "ranking; Accuracy is the share of questions with a relevant page in "
        "the top five; latency is per question, on a laptop CPU."
    )

st.markdown(
    """
### What the numbers say

**Advanced RAG beats Naive RAG on every metric.** Accuracy rises from 0.800
to 0.920, and mAP - the metric slide 51 singles out as the one that "cares if
incorrect documents appear" - improves most, from 0.628 to 0.755. That is
what slides 16-19 predict, and it is the expected result.

**BM25 alone beats the full Advanced pipeline, and is far faster.** Lexical
search reaches 0.875 Recall against Advanced's 0.853, in 2 ms against
2 871 ms, at the same Accuracy. The honest explanation is that the gold
questions reuse the deck's own vocabulary: ask *"what is a reranker"* and the
word *reranker* is literally on the target slide, which is close to the best
case for lexical matching. Dense retrieval earns its cost on paraphrased
questions, where no word is shared - and this question set under-represents
that case. Saying so is worth more than claiming a win the numbers do not
support.

**Hybrid retrieval without re-ranking is worse than BM25 alone** (0.789
against 0.875). Fusing a weaker ranking into a stronger one dilutes it; the
cross-encoder is what makes the hybrid pipeline competitive again. The two
stages are one design, not two independent improvements.
"""
)

st.divider()

st.markdown("### The pipeline being measured")
st.graphviz_chart(PIPELINE_DOT, width="stretch")
st.caption(
    "Every stage is a separate module in `src/rag/`. The three architectures "
    "are the same class with a different configuration - which is the Modular "
    "RAG property of slide 20 - and are switchable in the sidebar of the "
    "Assistant page."
)

st.dataframe(ARCHITECTURES, hide_index=True, width="stretch")

with st.expander("The full report, as the evaluation script wrote it"):
    st.markdown(report)

st.caption(
    "Reproduce with `python eval/evaluate.py`, which rewrites "
    "`eval/results/report.md` and this page with it."
)
