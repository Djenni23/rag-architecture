"""The assistant itself: ask a question, get an answer built from the corpus.

The sidebar exposes every module of the pipeline, so the three architectures
of slide 13 can be switched at runtime and compared. Each answer carries the
passages it was built from, their scores, and what re-ranking changed - the
point slides 17-19 make.

One of the four pages listed in shell.py; not run directly.
"""
from __future__ import annotations

import os
import sys
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Both entries, and neither is the host's job. Streamlit puts the folder of
# the script it launched on sys.path when run from a terminal; Streamlit
# Community Cloud does not, and the deployed app died importing deployment
# from a root that was never there.
for _path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from rag import corpus  # noqa: E402
from rag.config import RAGConfig  # noqa: E402
from rag.loaders import SUPPORTED_SUFFIXES  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.topics import suggest_topics  # noqa: E402

from deployment import PUBLIC_DEMO  # noqa: E402

CUSTOM_DIR = PROJECT_ROOT / "data" / "raw" / "custom"
# A visitor of the shared deployment may hold this many documents at once.
# Each one costs an index entry and the memory to embed it, on a container
# that is also serving everyone else.
PUBLIC_UPLOAD_LIMIT = 5
CORPUS_DIR = PROJECT_ROOT / "data" / "raw"
UPLOAD_TYPES = sorted(suffix.lstrip(".") for suffix in SUPPORTED_SUFFIXES)

ARCHITECTURES = {
    "Advanced RAG (slides 16-19)": "advanced",
    "Naive RAG (slides 14-15)": "naive",
    "Modular RAG - custom (slide 20)": "modular",
}

COLLECTION_LABELS = {
    "course": "Slide deck",
    "public": "Research papers",
    "custom": "Your documents",
}


# max_entries bounds the cache: each distinct configuration holds a full set
# of embeddings in memory, and every corpus change creates a new entry.
@st.cache_resource(show_spinner=False, max_entries=3)
def uploads_dir() -> Path:
    """Where this visitor's documents are kept.

    On a laptop, data/raw/custom/, which persists between runs and is the
    point. On a shared deployment one container serves everybody, so each
    visitor gets a folder of their own under the system temporary
    directory: an upload belongs to its session's index and to no other,
    nobody else can list or delete it, and nothing outlives the container.
    """
    if not PUBLIC_DEMO:
        return CUSTOM_DIR
    token = st.session_state.setdefault("visitor", uuid.uuid4().hex)
    # The custom/ level is what makes load_corpus label these documents as
    # the user's own, the same as locally.
    path = Path(tempfile.gettempdir()) / "ask-your-documents" / token / "custom"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_pipeline(
    architecture: str, retrieval_mode: str, rerank: bool, top_k: int, candidate_k: int,
    chunk_size: int, overlap: int, strategy: str, generation: str, embedding: str,
    corpus: str, exclude: str, extra: str,
) -> RAGPipeline:
    """Build and index a pipeline. Cached per configuration and corpus state.

    ``corpus`` is the corpus fingerprint. It is not read inside the function:
    it is here so that changing the documents produces a different cache key.
    ``exclude`` is a comma-separated list of corpus folders to leave out - a
    string rather than a tuple because cache keys have to be hashable and
    stable. ``extra`` is this visitor's own folder, indexed alongside the
    corpus; being part of the key is what keeps one visitor's index from
    being served to another.
    """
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
    return RAGPipeline(config, label=architecture).index(
        persist=False,
        exclude_collections=tuple(name for name in exclude.split(",") if name),
        extra_dirs=tuple(Path(p) for p in extra.split("|") if p),
    )


def documents_panel() -> str:
    """Documents, and what is allowed to answer.

    First in the sidebar because this is the part the user operates. It
    returns the corpus folders to exclude from indexing.
    """
    st.sidebar.header("Documents", icon=":material/folder_open:")

    target = uploads_dir()

    # The drop zone is a tall block. Behind a popover it costs one line
    # until it is actually needed.
    with st.sidebar.popover("Add documents", icon=":material/upload:", width="stretch"):
        uploads = st.file_uploader(
            "Add documents",
            type=UPLOAD_TYPES,
            accept_multiple_files=True,
            label_visibility="collapsed",
            help=(
                "Any subject: PDF, TXT, MD, DOCX or PPTX. The text is read "
                "in full, split into passages and indexed, so it can be "
                "questioned straight away. In English, though - the "
                "embedding and re-ranking models are English-only, so a "
                "document in another language is indexed but retrieved "
                "poorly. A scanned PDF with no text layer cannot be read."
                + (
                    " On this shared demo your documents belong to your "
                    "browser session: no other visitor can see or remove "
                    "them, and they are discarded when the app restarts."
                    if PUBLIC_DEMO else ""
                )
            ),
            key="uploader",
        )
    if uploads:
        added: list[str] = []
        held = len(corpus.list_documents(target))
        for upload in uploads:
            if PUBLIC_DEMO and held >= PUBLIC_UPLOAD_LIMIT:
                st.sidebar.warning(
                    f"{PUBLIC_UPLOAD_LIMIT} documents at a time on the shared "
                    "demo. Remove one, or run the app yourself for no limit."
                )
                break
            destination, written = corpus.save_upload(
                upload.name, upload.getvalue(), target
            )
            if destination is None:
                st.sidebar.warning(f"Skipped {upload.name}: unsupported or unsafe name.")
            elif written:
                added.append(destination.name)
                held += 1
        if added:
            st.sidebar.success(f"Added {', '.join(added)}. Re-indexing...")

    documents = corpus.list_documents(target)
    if not documents:
        # No explanatory paragraph here. The sidebar is a set of controls,
        # and an empty one explains itself; what a visitor needs to know
        # about a shared deployment is on the uploader's tooltip and the
        # Privacy page, not in standing text above the thing they came to
        # use.
        return ""

    for path in documents:
        # Name on the left, remove on the right. Columns rather than a
        # horizontal container: a container told not to wrap scrolls once a
        # filename is long, whereas wrap=False on the caption truncates it
        # with an ellipsis and shows the whole name on hover.
        name, remove = st.sidebar.columns([0.8, 0.2], vertical_alignment="center")
        name.caption(
            path.name,
            wrap=False,
            help=f"{path.name} · {path.stat().st_size / 1024:.0f} KB",
        )
        with remove.popover("", icon=":material/close:", type="tertiary",
                            help=f"Remove {path.name}"):
            st.write(f"Remove **{path.name}** from the corpus?")
            st.caption(
                "This deletes it from this session."
                if PUBLIC_DEMO else
                "This deletes the copy stored in data/raw/custom/."
            )
            if st.button("Delete", key=f"delete_{path.name}", type="primary"):
                if corpus.delete_document(path, target):
                    st.rerun()
                else:
                    st.error(f"Could not delete {path.name}.")

    # Offered only once there are documents of the user's own: on a fresh
    # clone the shipped corpus is all there is, and a control whose only
    # effect would be to empty the index is a trap.
    choice = st.sidebar.segmented_control(
        "Answer from",
        ["My documents", "Everything"],
        default="My documents",
        required=True,
        help=(
            "The shipped slide deck and research papers are useful for a demo "
            "and noise when you are working on your own material. Excluded "
            "documents are never indexed, so nothing in them can reach an "
            "answer."
        ),
    )
    return "course,public" if choice == "My documents" else ""


def sidebar() -> dict[str, Any]:
    """Pipeline controls. Changing any of them re-indexes the corpus.

    Every module is swappable - the Modular RAG property of slide 20 - but a
    wall of sliders is a poor first impression, so only the architecture is
    on screen and the modules sit behind collapsed sections.
    """
    st.sidebar.header("Pipeline", icon=":material/account_tree:")
    label = st.sidebar.selectbox("Architecture", list(ARCHITECTURES))
    architecture = ARCHITECTURES[label]
    preset = architecture in {"naive", "advanced"}

    with st.sidebar.expander("Retrieval", icon=":material/search:"):
        if preset:
            retrieval_mode = "dense" if architecture == "naive" else "hybrid"
            rerank = architecture == "advanced"
            st.caption(
                f"This preset fixes retrieval to `{retrieval_mode}` and "
                f"re-ranking **{'on' if rerank else 'off'}**. "
                "Pick *Modular* to change them."
            )
        else:
            retrieval_mode = st.segmented_control(
                "Search", ["hybrid", "dense", "bm25"], default="hybrid", required=True
            )
            rerank = st.toggle("Re-ranking (slides 17-19)", value=True)
        top_k = st.slider("Passages used to answer", 1, 10, 5)
        candidate_k = st.slider("Candidates before re-ranking", top_k, 50, max(20, top_k))

    # Chunking and the models were two sections. They are one, because from
    # the user's side they are the same decision: both rebuild the index, and
    # how long that takes is the thing worth knowing *before* touching either
    # - which is why the warning now sits above the controls that cause it
    # rather than under the last of them.
    with st.sidebar.expander("Indexing and models", icon=":material/content_cut:"):
        st.caption(
            "Changing anything here rebuilds the index, which takes a couple "
            "of minutes the first time for each combination."
        )
        strategy = st.selectbox("Chunking strategy", ["recursive", "sentence", "fixed"])
        chunk_size = st.slider("Chunk size (characters)", 200, 2000, 800, step=100)
        overlap = st.slider("Overlap (characters)", 0, 400, 120, step=20)
        st.divider()
        options = ["auto", "sentence-transformers", "hashing"]
        preferred = os.getenv("RAG_EMBEDDING_BACKEND", "auto")
        embedding = st.selectbox(
            "Embeddings", options,
            index=options.index(preferred) if preferred in options else 0,
            help="auto = MiniLM-L6-v2 (slide 14) if installed, else the hashing fallback",
        )
        generation = st.selectbox(
            "Generation", ["auto", "ollama", "openai", "extractive"],
            help="auto picks the first backend available: Ollama, then OpenAI, then extractive",
        )

    st.sidebar.caption("Every module is swappable - the Modular RAG property of slide 20.")
    return {
        "architecture": architecture, "retrieval_mode": retrieval_mode, "rerank": rerank,
        "top_k": top_k, "candidate_k": candidate_k, "chunk_size": chunk_size,
        "overlap": overlap, "strategy": strategy, "generation": generation,
        "embedding": embedding,
    }


def unreadable_documents(pipeline: RAGPipeline) -> None:
    """Name the files that were found but could not be read.

    Silence here is the worst outcome: the document sits in the sidebar, the
    user assumes their question is being answered from it, and it was never
    in the index at all.

    Read defensively: ``st.cache_resource`` hands back the pipeline object
    built on the first run, and editing this file does not rebuild it. A
    pipeline cached before this attribute existed would otherwise crash the
    page on every rerun until the server is restarted.
    """
    failures = getattr(pipeline, "load_failures", [])
    if not failures:
        return
    with st.container(border=True):
        st.warning(
            f"{len(failures)} document(s) could not be read, so "
            "nothing in them can be used in an answer:",
            icon=":material/report:",
        )
        for failure in failures:
            st.markdown(f"**{failure.filename}** - {failure.reason}")
            if failure.hint:
                st.caption(failure.hint)


def corpus_summary(pipeline: RAGPipeline) -> None:
    """What is actually indexed, grouped by corpus folder."""
    per_collection: Counter[str] = Counter()
    per_file: Counter[str] = Counter()
    for chunk in pipeline.chunks:
        per_collection[chunk.metadata.get("collection", "root")] += 1
        per_file[chunk.metadata.get("filename", chunk.source)] += 1

    components = pipeline.describe()
    summary = " · ".join(
        f"{COLLECTION_LABELS.get(name, name)}: {count}"
        for name, count in sorted(per_collection.items())
    )
    with st.expander(
        f"{count_of(len(per_file), 'document')}, "
        f"{count_of(components['chunks_indexed'], 'chunk')} "
        f"· retriever: {components['retriever']} · reranker: {components['reranker']}"
    ):
        st.markdown(f"**Chunks per collection** — {summary}")
        for filename, count in per_file.most_common():
            st.write(f"- `{filename}` ({count_of(count, 'chunk')})")
        st.markdown("**Active modules**")
        st.json(components)


def count_of(number: int, noun: str) -> str:
    """"1 document", not "1 documents"."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


_MARKDOWN_SPECIALS = str.maketrans({char: "\\" + char for char in r"\`*_{}[]()#+-.!|<>~"})


def as_quotation(text: str) -> str:
    """A retrieved passage, ready for ``st.markdown`` as a block quotation.

    The passage is somebody's document, not markup. A stray ``#`` at the
    start of a line in a slide deck must read as a hash and not quietly
    become a heading, and a word wrapped in asterisks must keep its
    asterisks, so every special character is escaped before anything else
    happens. A blank line ends a quotation in markdown, so the blank lines
    inside the passage are kept as quoted empty lines instead: the whole
    passage stays in one block, which is what makes it read as a quotation
    of the source rather than as the assistant's own words.
    """
    escaped = text.strip().translate(_MARKDOWN_SPECIALS)
    return "\n".join(
        f"> {line.strip()}" if line.strip() else ">"
        for line in escaped.splitlines()
    )


def render_reply(message: dict[str, Any]) -> None:
    """Draw one assistant reply from stored data, history included."""
    # A refusal is not an answer and must not be dressed as one: it is the
    # one reply whose passages are shown as what was looked at rather than
    # as what is being claimed.
    declined = message.get("grounded") is False
    if declined:
        st.warning(message["content"], icon=":material/search_off:")
    else:
        st.markdown(message["content"])
    if message.get("note"):
        st.caption(message["note"])

    sources = message.get("sources", [])
    if not sources:
        return

    if message.get("promoted") is not None:
        with st.expander("What re-ranking changed"):
            left, right = st.columns(2)
            left.markdown("**Before** (retriever order)")
            left.write("\n".join(f"{i}. {c}" for i, c in enumerate(message["before"], 1)) or "-")
            right.markdown("**After** (reranker order)")
            right.write("\n".join(f"{i}. {c}" for i, c in enumerate(message["after"], 1)) or "-")
            if message["promoted"]:
                st.success(f"Promoted into the top {len(message['after'])}: {', '.join(message['promoted'])}")
            else:
                st.info("Same passages, reordered only.")

    label = "Closest passages" if declined else "Sources"
    with st.expander(f"{label} ({len(sources)})"):
        for rank, source in enumerate(sources, start=1):
            # One bordered card per passage, so where one source ends and the
            # next begins is visible without counting. The passage itself was
            # st.text(): faithful, and a wall of grey monospace that nobody
            # reads, which defeats the point of quoting the evidence at all.
            with st.container(border=True):
                st.markdown(f"**{rank}. {source['citation']}**")
                st.markdown(as_quotation(source["text"]))
                # The score is a raw retriever output: a fused rank for hybrid
                # search, an unbounded cross-encoder logit after re-ranking.
                # It can be compared with the other passages of this reply and
                # means nothing on its own, so it is not dressed up as a
                # percentage or a bar - that would be inventing a scale the
                # number does not have. It keeps its place for the reader
                # checking the pipeline, in a caption under the passage
                # instead of in the heading, where it used to be the first
                # thing read and the least useful.
                st.caption(f"{source['stage']} · score {source['score']:.3f}")

    if timings := message.get("timings"):
        st.caption(" · ".join(f"{name}: {ms:.0f} ms" for name, ms in timings.items()))


def build_message(pipeline: RAGPipeline, question: str) -> dict[str, Any]:
    """Run the pipeline and store everything needed to redraw the reply."""
    answer = pipeline.answer(question)
    sources = [
        {
            "citation": scored.chunk.citation,
            "text": scored.chunk.text,
            "score": float(scored.score),
            "stage": scored.stage,
        }
        for scored in answer.sources
    ]

    message: dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": answer.answer,
        "sources": sources,
        # Read defensively, like load_failures above and for the same
        # reason: st.cache_resource hands back the pipeline object built on
        # the first run, and a deployment that pulls new pages without
        # restarting the process keeps answering through the old classes.
        # A reply from one of those has no such field, and an AttributeError
        # here takes down the whole page.
        "grounded": getattr(answer, "grounded", True),
        "timings": {name: value * 1000 for name, value in answer.timings.items()},
    }

    if pipeline.config.rerank.enabled and answer.candidates:
        before = [c.chunk.citation for c in answer.candidates[: len(answer.sources)]]
        after = [s["citation"] for s in sources]
        message |= {"before": before, "after": after,
                    "promoted": [c for c in after if c not in before]}

    if pipeline.describe()["generator"] == "extractive":
        message["note"] = (
            "No LLM backend found, so this answer is extractive: sentences copied from "
            "the sources. Start Ollama or set OPENAI_API_KEY for generated prose."
        )
    return message


def suggested_questions(pipeline: RAGPipeline) -> dict[str, str]:
    """Starter questions built from the indexed documents, not hard-coded.

    Whatever is in the corpus decides what is offered, so they still make
    sense after the user replaces every document with their own.
    """
    return {
        topic: f"What do the documents say about {topic}?"
        for topic in suggest_topics(pipeline.chunks)
    }


st.title("Ask your documents")
st.caption(
    "Upload documents on any subject and ask questions about them. Every "
    "answer is built only from the passages retrieved from your files, and "
    "each one is quoted with the document and page it came from, so nothing "
    "has to be taken on trust. Retrieval runs through the Naive, Advanced "
    "and Modular RAG architectures, switchable in the sidebar."
)

# Rendered first so it sits at the top of the sidebar: which documents
# may answer matters more than how the pipeline is wired.
settings = {"exclude": documents_panel()}
# This visitor's own folder, indexed alongside the corpus. Part of the cache
# key through both entries: the path separates one visitor from another, the
# fingerprint catches a document they just added or removed.
_own = uploads_dir()
settings["extra"] = str(_own) if PUBLIC_DEMO else ""
settings |= sidebar()
settings["corpus"] = corpus.fingerprint(CORPUS_DIR) + (
    corpus.fingerprint(_own) if PUBLIC_DEMO else ""
)

# Rendered before the slow indexing below, so the input is on screen
# immediately instead of appearing only once the corpus is ready.
prompt = st.chat_input(
    placeholder="Ask a question about your documents...",
    submit_mode="disable",
    key="question",
)

messages: list[dict[str, Any]] = st.session_state.setdefault("messages", [])

# What the first visitor is actually waiting for. The spinner below says the
# corpus is being indexed, which is true and tells them nothing about how long
# to wait: on a cold container the embedding and re-ranking models are being
# downloaded first, and a minute of silence looks like a broken page.
#
# Shown in a placeholder rather than behind a condition, and emptied as soon
# as the pipeline is ready: it is on screen for exactly as long as the wait
# it explains. A warm cache returns immediately and the note barely appears,
# which is the honest behaviour - there is nothing to warn about then.
loading_note = st.empty()
loading_note.info(
    "**First load takes about a minute.** The embedding and re-ranking models "
    "are downloaded, then the documents are chunked and indexed. Both are "
    "cached afterwards, so questions are answered in seconds.",
    icon=":material/hourglass_top:",
)

try:
    with st.spinner("Indexing the corpus (chunking, embedding, storing)..."):
        pipeline = load_pipeline(**settings)
except Exception as exc:
    # The wait is over either way, and leaving the note above an error message
    # would read as if the load were still running.
    loading_note.empty()
    st.error(f"Could not build the pipeline: {exc}")
    if settings["exclude"]:
        st.info(
            "**Answer from** is set to *My documents only*, and none of "
            "your documents could be read - a scanned PDF counts as "
            "unreadable. Add a readable one, or switch back to "
            "*Everything indexed*."
        )
    else:
        st.info(
            "Drop PDF, TXT, MD, DOCX or PPTX files into `data/raw/custom/` and reload. "
            "To fetch the public papers: `python scripts/download_corpus.py`"
        )
    # st.stop() rather than return: a page module is a script, not a function.
    st.stop()

loading_note.empty()

unreadable_documents(pipeline)
corpus_summary(pipeline)

# Only when there is something to clear, and above the conversation rather
# than below it: the button belongs where the thread starts, and a page whose
# last element moves as the thread grows is harder to use.
if messages:
    _, clear = st.columns([0.65, 0.35], vertical_alignment="center")
    if clear.button(
        "Clear conversation",
        icon=":material/delete_sweep:",
        width="stretch",
        help="Removes the questions and answers on screen. The documents and "
        "the index are untouched.",
    ):
        # clear(), not a reassignment: this name is an alias of the list held
        # in session state, and rebinding it would leave the stored thread in
        # place. The rerun redraws the page without it.
        messages.clear()
        st.rerun()

for message in messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_reply(message)

if not messages and (suggestions := suggested_questions(pipeline)):
    offered = st.empty()
    with offered.container():
        st.caption("Topics found in the indexed documents:")
        with st.container(horizontal=True):
            for topic, question in suggestions.items():
                if st.button(topic, key=f"suggest_{topic}", icon=":material/search:"):
                    prompt = question
    if prompt:
        offered.empty()

if not prompt:
    st.stop()

messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
with st.chat_message("user"):
    st.markdown(prompt)

with st.chat_message("assistant"):
    with st.spinner("Retrieving and generating..."):
        reply = build_message(pipeline, prompt)
    render_reply(reply)
messages.append(reply)
