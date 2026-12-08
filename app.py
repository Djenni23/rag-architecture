"""Streamlit demo for the modular RAG system.

The sidebar exposes every module of the pipeline, so the three architectures
of slide 13 can be switched at runtime and compared side by side. The answer
pane shows the retrieved passages, their scores, and what the reranker
changed - the point slides 17-19 make about re-ranking.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag.config import RAGConfig  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

st.set_page_config(page_title="Course Revision Assistant (RAG)", layout="wide")

ARCHITECTURES = {
    "Naive RAG (slides 14-15)": "naive",
    "Advanced RAG (slides 16-19)": "advanced",
    "Modular RAG - custom (slide 20)": "modular",
}

# A mix of questions answered by the slides and questions that need the
# papers, to show the corpus is doing real work.
EXAMPLE_QUESTIONS = [
    "What is a reranker and why is it needed?",
    "Which metrics are used to evaluate retrieval?",
    "What are the problems with Naive RAG?",
    "What is LoRA low-rank adaptation?",
    "What are the advantages and disadvantages of RAG compared to finetuning?",
    "How is the rank r of a LoRA adapter chosen?",
    "How does a bi-encoder differ from a cross-encoder?",
    "What is multi-head attention?",
]


@st.cache_resource(show_spinner=False)
def load_pipeline(
    architecture: str, retrieval_mode: str, rerank: bool, top_k: int, candidate_k: int,
    chunk_size: int, overlap: int, strategy: str, generation: str, embedding: str,
) -> RAGPipeline:
    """Build and index a pipeline. Cached per unique configuration."""
    config = {"naive": RAGConfig.naive, "advanced": RAGConfig.advanced}.get(architecture, RAGConfig)()
    config.retrieval.mode = retrieval_mode
    config.retrieval.top_k = top_k
    config.retrieval.candidate_k = candidate_k
    config.rerank.enabled = rerank
    config.chunking.chunk_size = chunk_size
    config.chunking.chunk_overlap = overlap
    config.chunking.strategy = strategy
    config.generation.backend = generation
    config.embedding.backend = embedding
    return RAGPipeline(config, label=architecture).index(persist=False)


def sidebar() -> dict:
    st.sidebar.title("Pipeline modules")
    st.sidebar.caption("Every module is swappable - the Modular RAG property of slide 20.")

    label = st.sidebar.selectbox("Architecture", list(ARCHITECTURES), index=1)
    architecture = ARCHITECTURES[label]
    preset = architecture in {"naive", "advanced"}

    st.sidebar.subheader("Retrieval")
    if preset:
        retrieval_mode = "dense" if architecture == "naive" else "hybrid"
        rerank = architecture == "advanced"
        st.sidebar.info(f"Preset: `{retrieval_mode}` retrieval, re-ranking **{'on' if rerank else 'off'}**")
    else:
        retrieval_mode = st.sidebar.radio("Search", ["hybrid", "dense", "bm25"], horizontal=True)
        rerank = st.sidebar.toggle("Re-ranking (slides 17-19)", value=True)

    top_k = st.sidebar.slider("Passages given to the LLM (top-k)", 1, 10, 5)
    candidate_k = st.sidebar.slider("Candidates fetched before re-ranking", top_k, 50, max(20, top_k))

    st.sidebar.subheader("Chunking")
    strategy = st.sidebar.selectbox("Strategy", ["recursive", "sentence", "fixed"])
    chunk_size = st.sidebar.slider("Chunk size (characters)", 200, 2000, 800, step=100)
    overlap = st.sidebar.slider("Overlap (characters)", 0, 400, 120, step=20)

    st.sidebar.subheader("Models")
    # RAG_EMBEDDING_BACKEND lets tests and CI pick the cheap backend without
    # editing the app; the dropdown would otherwise always override it.
    options = ["auto", "sentence-transformers", "hashing"]
    preferred = os.getenv("RAG_EMBEDDING_BACKEND", "auto")
    embedding = st.sidebar.selectbox(
        "Embeddings", options,
        index=options.index(preferred) if preferred in options else 0,
        help="auto = MiniLM-L6-v2 (slide 14) if installed, else the hashing fallback",
    )
    generation = st.sidebar.selectbox(
        "Generation", ["auto", "ollama", "openai", "extractive"],
        help="auto picks the first backend available: Ollama, then OpenAI, then extractive",
    )
    return {
        "architecture": architecture, "retrieval_mode": retrieval_mode, "rerank": rerank,
        "top_k": top_k, "candidate_k": candidate_k, "chunk_size": chunk_size,
        "overlap": overlap, "strategy": strategy, "generation": generation,
        "embedding": embedding,
    }


COLLECTION_LABELS = {
    "course": "Course slides",
    "public": "Research papers",
    "custom": "Your documents",
}


def render_corpus(pipeline: RAGPipeline) -> None:
    """Show what is actually indexed, grouped by corpus folder."""
    from collections import Counter

    per_collection: Counter[str] = Counter()
    per_file: Counter[str] = Counter()
    for chunk in pipeline.chunks:
        per_collection[chunk.metadata.get("collection", "root")] += 1
        per_file[chunk.metadata.get("filename", chunk.source)] += 1

    summary = " - ".join(
        f"**{COLLECTION_LABELS.get(name, name)}**: {count} chunks"
        for name, count in sorted(per_collection.items())
    )
    st.markdown(f"Indexed corpus - {summary}")
    with st.expander(f"{len(per_file)} documents indexed"):
        for filename, count in per_file.most_common():
            st.write(f"- `{filename}` ({count} chunks)")


def render_sources(answer) -> None:
    st.subheader(f"Retrieved passages ({len(answer.sources)})")
    for rank, scored in enumerate(answer.sources, start=1):
        pages = scored.chunk.metadata.get("duplicate_pages")
        also = f" (also on p.{', p.'.join(map(str, pages))})" if pages else ""
        with st.expander(f"[{rank}] {scored.chunk.citation}{also} - score {scored.score:.3f} ({scored.stage})"):
            st.text(scored.chunk.text)


def render_rerank_effect(answer) -> None:
    """Show what re-ranking moved - the claim made on slides 17-19."""
    if not answer.candidates or answer.sources and answer.sources[0].stage in {"dense", "bm25", "hybrid"}:
        st.caption("Re-ranking is disabled in this configuration (Naive RAG behaviour).")
        return
    before = [c.chunk.citation for c in answer.candidates[: len(answer.sources)]]
    after = [s.chunk.citation for s in answer.sources]
    promoted = [c for c in after if c not in before]
    left, right = st.columns(2)
    left.markdown("**Before re-ranking** (retriever order)")
    left.write("\n".join(f"{i}. {c}" for i, c in enumerate(before, 1)) or "-")
    right.markdown("**After re-ranking** (cross-encoder / lexical)")
    right.write("\n".join(f"{i}. {c}" for i, c in enumerate(after, 1)) or "-")
    if promoted:
        st.success(f"Re-ranking promoted into the top-{len(after)}: {', '.join(promoted)}")
    else:
        st.info("Re-ranking kept the same passages, only reordered them.")


def main() -> None:
    st.title("Course Revision Assistant")
    st.caption(
        "Ask questions about the Advanced AI course material and get answers "
        "grounded in the documents, with a citation for every passage used. "
        "Implements the Naive, Advanced and Modular RAG architectures from the "
        "course deck *Masterclass: Retrieval-augmented generation*."
    )

    settings = sidebar()
    try:
        with st.spinner("Indexing the corpus (chunking, embedding, storing)..."):
            pipeline = load_pipeline(**settings)
    except Exception as exc:
        st.error(f"Could not build the pipeline: {exc}")
        st.info(
            "Drop PDF, TXT, MD, DOCX or PPTX files into `data/raw/custom/` and reload. "
            "To fetch the public papers: `python scripts/download_corpus.py`"
        )
        return

    components = pipeline.describe()
    render_corpus(pipeline)
    columns = st.columns(4)
    columns[0].metric("Chunks indexed", components["chunks_indexed"])
    columns[1].metric("Retriever", components["retriever"])
    columns[2].metric("Reranker", components["reranker"])
    columns[3].metric("Generator", components["generator"])
    with st.expander("Active modules"):
        st.json(components)

    st.divider()
    chosen = st.selectbox("Example questions", ["-"] + EXAMPLE_QUESTIONS)
    query = st.text_input(
        "Your question", value="" if chosen == "-" else chosen,
        placeholder="Ask anything about the indexed documents...",
    )

    if not st.button("Ask", type="primary") or not query.strip():
        return

    with st.spinner("Retrieving and generating..."):
        answer = pipeline.answer(query)

    st.subheader("Answer")
    st.markdown(answer.answer)
    if pipeline.generator.name == "extractive":
        st.caption(
            "No LLM backend found, so this answer is extractive: sentences copied "
            "from the sources. Start Ollama or set OPENAI_API_KEY for generated prose."
        )

    timings = " | ".join(f"{k}: {v * 1000:.0f} ms" for k, v in answer.timings.items())
    st.caption(f"Timings - {timings}")

    st.divider()
    render_rerank_effect(answer)
    st.divider()
    render_sources(answer)


if __name__ == "__main__":
    main()
