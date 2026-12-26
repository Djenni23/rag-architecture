"""Unit tests for the RAG components.

Runs with pytest, or directly:  python tests/test_rag.py
The heavy models are never loaded here: the hashing embedder and the lexical
reranker keep the suite fast and offline.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

import numpy as np  # noqa: E402

from rag import corpus  # noqa: E402
from rag.chunking import Chunk, chunk_corpus, chunk_document  # noqa: E402
from rag.config import ChunkingConfig, EmbeddingConfig, RAGConfig  # noqa: E402
from rag.embeddings import HashingEmbedder  # noqa: E402
from rag.loaders import Document  # noqa: E402
from rag.query import available_acronyms, treat_query  # noqa: E402
from rag.retriever import BM25Retriever  # noqa: E402
from rag.topics import phrases, suggest_topics  # noqa: E402
from rag.vectorstore import NumpyVectorStore, ScoredChunk  # noqa: E402

import evaluate as ev  # noqa: E402


# ------------------------------------------------------------------- chunking
def test_chunking_respects_size_and_keeps_pages():
    document = Document(
        text="[page 1]\n" + "Alpha sentence about retrieval. " * 40 + "\n\n[page 2]\nBeta chunk on reranking.",
        source="course/deck.pdf",
        metadata={"filename": "deck.pdf"},
    )
    config = ChunkingConfig(chunk_size=300, chunk_overlap=50, min_chunk_size=20)
    chunks = chunk_document(document, config)

    assert chunks, "chunking produced nothing"
    assert all(len(c.text) <= config.chunk_size + config.chunk_overlap for c in chunks)
    pages = {c.metadata["page"] for c in chunks}
    assert pages == {1, 2}, f"expected pages 1 and 2, got {pages}"
    # A chunk must never straddle a page boundary, or citations would lie.
    assert all("Beta" not in c.text or c.metadata["page"] == 2 for c in chunks)


def test_deduplication_drops_repeated_slides():
    repeated = "Identical slide content about the reranker component."
    documents = [
        Document(text=f"[page {page}]\n{repeated}", source="d.pdf", metadata={"filename": "d.pdf"})
        for page in (1, 2, 3)
    ]
    config = ChunkingConfig(min_chunk_size=10)
    assert len(chunk_corpus(documents, config, deduplicate=True)) == 1
    assert len(chunk_corpus(documents, config, deduplicate=False)) == 3


def test_chunk_ids_are_unique_after_deduplication():
    documents = [
        Document(text=f"[page 1]\nUnique content number {i} about embeddings and vectors.",
                 source=f"doc{i}.pdf", metadata={"filename": f"doc{i}.pdf"})
        for i in range(5)
    ]
    chunks = chunk_corpus(documents, ChunkingConfig(min_chunk_size=10))
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)) == 5


# ----------------------------------------------------------------- embeddings
def test_hashing_embedder_is_normalised_and_deterministic():
    embedder = HashingEmbedder(EmbeddingConfig())
    vectors = embedder.embed_documents(["first text about RAG", "second text about LoRA"])
    assert vectors.shape == (2, embedder.dimension)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert np.allclose(embedder.embed_query("stable"), embedder.embed_query("stable"))


def test_similar_text_scores_higher_than_unrelated():
    embedder = HashingEmbedder(EmbeddingConfig())
    query = embedder.embed_query("reranker puts the most relevant item on top")
    related, unrelated = embedder.embed_documents(
        ["the reranker moves the most relevant item to the top",
         "low rank adaptation freezes the original weights"]
    )
    assert float(related @ query) > float(unrelated @ query)


# ---------------------------------------------------------------- vector store
def test_vector_store_returns_results_in_score_order():
    store = NumpyVectorStore()
    chunks = [Chunk(text=f"chunk {i}", source="s", chunk_id=i) for i in range(4)]
    vectors = np.eye(4, dtype=np.float32)
    store.add(chunks, vectors)

    results = store.search(np.array([0, 0, 1, 0], dtype=np.float32), top_k=3)
    assert len(store) == 4
    assert results[0].chunk.chunk_id == 2
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_vector_store_roundtrip(tmp_path_factory=None):
    import tempfile

    store = NumpyVectorStore()
    store.add([Chunk(text="persisted", source="s", chunk_id=0)], np.ones((1, 3), dtype=np.float32))
    with tempfile.TemporaryDirectory() as directory:
        store.save(Path(directory))
        reloaded = NumpyVectorStore.load(Path(directory))
    assert len(reloaded) == 1 and reloaded.chunks[0].text == "persisted"


# -------------------------------------------------------------------- queries
def test_query_treatment_removes_fillers_and_expands_acronyms():
    treated = treat_query("What is a reranker and why is it needed?")
    assert "reranker" in treated
    assert not {"what", "is", "a", "why", "it", "needed"} & set(treated)
    assert "retrieval" in treat_query("What does RAG mean?")  # acronym expanded
    assert treat_query("what is it")  # all-stopword query still searches


def test_bm25_ranks_the_chunk_containing_the_term_first():
    chunks = [
        Chunk(text="We need a reranker to get the most relevant item to the top.", source="s", chunk_id=0),
        Chunk(text="Labelling requires time and money, so planning is needed.", source="s", chunk_id=1),
        Chunk(text="Low rank adaptation uses two smaller matrices B and A.", source="s", chunk_id=2),
    ]
    results = BM25Retriever(chunks).retrieve("What is a reranker and why is it needed?", top_k=3)
    assert results and results[0].chunk.chunk_id == 0


def test_acronyms_expand_only_when_the_corpus_defines_them():
    """The corpus is whatever the user uploads, so expansion is conditional.

    "map" means mean average precision in a retrieval deck and nothing of the
    kind in a geography handout. The expansion must be present as a phrase:
    a document that happens to contain "mean" and "average" separately has
    not defined the acronym.
    """
    retrieval_corpus = "Mean average precision summarises the ranking quality."
    assert "map" in available_acronyms(retrieval_corpus)

    other_corpus = "The mean of the sample is its average value."
    assert available_acronyms(other_corpus) == {}
    assert treat_query("What is a map?", acronyms=available_acronyms(other_corpus)) == ["map"]


def test_bm25_does_not_inject_an_expansion_the_corpus_never_uses():
    """Regression guard for the generality fix.

    With unconditional expansion, "map" added three search terms that all
    landed in the second chunk, which outranked the chunk the question was
    actually about.
    """
    chunks = [
        Chunk(text="The map shows the river basin and its tributaries.", source="s", chunk_id=0),
        Chunk(text="The mean of the sample is the average of its values, to high precision.", source="s", chunk_id=1),
    ]
    retriever = BM25Retriever(chunks)
    assert retriever.acronyms == {}
    results = retriever.retrieve("What is shown on the map?", top_k=2)
    assert results and results[0].chunk.chunk_id == 0


# ----------------------------------------------------------- document loading
def test_unreadable_documents_are_reported_not_silently_skipped():
    """A file that cannot be parsed must be named, not dropped in silence.

    The user's Word document was being ignored because the parser was not
    installed, while the sidebar still listed the file as part of the corpus.
    """
    import tempfile

    from rag.loaders import load_corpus

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "good.md").write_text("Tensile strength of mild steel.", encoding="utf-8")
        (root / "empty.md").write_text(" " * 5, encoding="utf-8")
        (root / "broken.docx").write_bytes(b"this is not a docx package")

        failures: list = []
        documents = load_corpus(root, failures=failures)

        assert [d.metadata["filename"] for d in documents] == ["good.md"]
        assert {f.filename for f in failures} == {"empty.md", "broken.docx"}
        assert all(f.reason for f in failures), "every failure needs a reason to show"


def test_excluded_collections_are_not_loaded():
    """The scope control and the evaluation both depend on this."""
    import tempfile

    from rag.loaders import load_corpus

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "custom").mkdir()
        (root / "course").mkdir()
        (root / "custom" / "mine.md").write_text("My own notes.", encoding="utf-8")
        (root / "course" / "deck.md").write_text("The slide deck.", encoding="utf-8")

        everything = load_corpus(root)
        assert len(everything) == 2

        mine = load_corpus(root, exclude_collections=("course", "public"))
        assert [d.metadata["filename"] for d in mine] == ["mine.md"]


def test_one_visitors_documents_do_not_reach_anothers_index():
    """The shared deployment lets anyone upload, which only works if the
    uploads stay apart.

    One container serves every visitor. Each session is given a folder of
    its own and indexed with it; what must never happen is a document
    written by one session turning up in another's answers - where its
    owner could not even see it to delete it.
    """
    import tempfile

    from rag.config import RAGConfig
    from rag.pipeline import RAGPipeline

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shared = root / "corpus" / "course"
        shared.mkdir(parents=True)
        (shared / "deck.md").write_text(
            "Retrieval augmented generation. " * 60, encoding="utf-8"
        )

        rooms = {}
        for who, secret in (("alice", "Alice keeps her passport number here. "),
                            ("bob", "Bob wrote about his landlord. ")):
            room = root / who / "custom"
            room.mkdir(parents=True)
            (room / f"{who}.md").write_text(secret * 60, encoding="utf-8")
            rooms[who] = room

        config = RAGConfig.naive()
        config.embedding.backend = "hashing"
        indexed = RAGPipeline(config, label="naive").index(
            root / "corpus", persist=False, extra_dirs=(rooms["alice"],)
        )

        names = {c.metadata.get("filename") for c in indexed.chunks}
        assert "alice.md" in names, "the visitor's own document was not indexed"
        assert "bob.md" not in names, "another visitor's document leaked in"

        text = " ".join(c.text for c in indexed.chunks)
        assert "landlord" not in text


def test_the_pipeline_declines_when_the_cross_encoder_says_nothing_matches():
    """An answer stitched from unrelated passages is worse than a refusal.

    The threshold applies only where the score means something. A
    cross-encoder is trained on relevant/irrelevant pairs; a cosine
    similarity has no zero, and its best match is just its best match.
    """
    from rag.chunking import Chunk
    from rag.config import RAGConfig
    from rag.pipeline import RAGPipeline
    from rag.vectorstore import ScoredChunk

    config = RAGConfig.advanced()
    config.rerank.min_score = -9.5
    pipeline = RAGPipeline(config, label="advanced")

    def scored(value: float, stage: str) -> list[ScoredChunk]:
        chunk = Chunk(chunk_id="c1", text="Anything at all.", source="x.md", metadata={})
        return [ScoredChunk(chunk, value, stage)]

    assert pipeline.grounded(scored(-7.9, "cross-encoder")), "refused a real answer"
    assert not pipeline.grounded(scored(-11.1, "cross-encoder")), "answered nonsense"
    assert not pipeline.grounded([]), "answered with no passages at all"
    # No calibrated scale: naive RAG answers, and the README says why.
    assert pipeline.grounded(scored(-11.1, "dense"))


def test_the_extractive_answer_skips_questions_found_in_the_source():
    """A revision guide writes the question out above its answer.

    Scored on shared words alone, that heading is a perfect match for the
    user's wording and beats the sentence below it that answers.
    """
    from rag.chunking import Chunk
    from rag.config import GenerationConfig
    from rag.generator import ExtractiveGenerator
    from rag.vectorstore import ScoredChunk

    text = (
        "Question 6 What are the main stages of mathematical modeling? "
        "The main stages of mathematical modeling are to define the problem, "
        "identify the variables, and revise the model if needed."
    )
    chunk = ScoredChunk(Chunk(chunk_id="c1", text=text, source="g.md", metadata={}), 1.0)
    answer = ExtractiveGenerator(GenerationConfig()).generate(
        "What are the main stages of mathematical modeling?", [chunk]
    )
    assert "The main stages" in answer, "the answer itself was dropped"
    assert "?" not in answer, f"a question was quoted as an answer: {answer}"


def _extractive(text: str, *, passages: int = 1) -> tuple[object, object]:
    """An extractive generator and one passage of ``text``, repeated if asked."""
    from rag.chunking import Chunk
    from rag.config import GenerationConfig
    from rag.generator import ExtractiveGenerator
    from rag.vectorstore import ScoredChunk

    chunks = [
        ScoredChunk(Chunk(chunk_id=f"c{i}", text=text, source="guide.docx", metadata={}), 1.0)
        for i in range(passages)
    ]
    return ExtractiveGenerator(GenerationConfig()), chunks


def test_an_exam_instruction_is_not_quoted_as_the_answer_to_it():
    """Exam papers phrase the question as an order, with a full stop.

    "Q1. Define software metrics." ends in a period, not a question mark,
    so punctuation alone cannot tell it from the sentence that answers -
    and being the asker's wording verbatim, it scores higher.
    """
    generator, chunks = _extractive(
        "Q1. Define software metrics and explain the main stages of measurement. "
        "A software metric is a quantitative measure of the degree to which a "
        "system possesses some property."
    )
    answer = generator.generate("What are software metrics?", chunks)
    assert "A software metric is a quantitative measure" in answer, "the answer was dropped"
    assert "Define software metrics" not in answer, f"the exam instruction was quoted: {answer}"


def test_a_question_written_as_a_heading_is_not_glued_to_its_answer():
    """A heading carries no full stop; its line break is its punctuation.

    Without treating that line end as a sentence boundary, the question and
    the answer below it are one sentence, and quoting the answer means
    quoting the question with it.
    """
    generator, chunks = _extractive(
        "Question 6: Explain the main stages of mathematical modeling\n"
        "The main stages are to define the problem, identify the variables, "
        "and revise the model if needed."
    )
    answer = generator.generate("What are the main stages of mathematical modeling?", chunks)
    assert "The main stages are to define the problem" in answer, "the answer was dropped"
    assert "Question 6" not in answer, f"the question heading was quoted: {answer}"


def test_a_question_paper_with_no_answers_is_declined_not_quoted():
    """A multiple-choice paper contains questions and options, no answers.

    Every line of it matches the asker's wording, so quoting the best match
    asserts something the document never says. Declining is the only honest
    reply, and it is the same refusal the LLM prompt asks for.
    """
    generator, chunks = _extractive(
        "Software Metrics - Questions 1-49\n"
        "Q1. Which of the following best represents a direct measurement?\n"
        "A) Number of defects found\n"
        "B) Productivity (LOC per effort)\n"
        "Q2. In GQM, the main purpose of questions is to:\n"
        "A) Define metrics\n"
        "B) Break goals into measurable parts\n"
    )
    answer = generator.generate("What is a software metric?", chunks)
    assert answer == (
        "The provided documents do not contain enough information to answer this question."
    ), f"a question paper was quoted as if it answered: {answer}"


def test_a_sentence_found_in_two_passages_is_quoted_once_with_both_citations():
    """Neighbouring chunks overlap by design, so a sentence arrives twice.

    Printed twice it reads as two documents agreeing, which is a claim the
    corpus does not make.
    """
    generator, chunks = _extractive(
        "Research findings may not apply to other populations because every "
        "study has limitations.",
        passages=2,
    )
    answer = generator.generate("Why do research findings not generalize?", chunks)
    assert answer.count("may not apply to other populations") == 1, f"quoted twice: {answer}"
    assert "[1][2]" in answer, f"both passages should be cited: {answer}"


def test_a_line_break_inside_a_sentence_is_not_a_sentence_boundary():
    """A PDF wraps lines mid-sentence; the course deck is a PDF.

    Treating every line end as a boundary would quote fragments, so only a
    blank line or a question heading ends a sentence.
    """
    generator, chunks = _extractive(
        "To speed up the process of querying information out of very \n"
        "specific documents such as maintenance PDFs, papers and slides."
    )
    answer = generator.generate("How does RAG speed up querying specific documents?", chunks)
    assert "out of very specific documents" in answer, f"the sentence was cut: {answer}"


# -------------------------------------------------------------- topic mining
def test_phrases_do_not_bridge_dropped_words():
    assert "rank fusion" in phrases(["reciprocal", "rank", "fusion"])
    # "of" is a stop word: the two words around it were never adjacent.
    assert "rank fusion" not in phrases(["rank", "of", "fusion"])


def test_topics_describe_each_document_and_prefer_the_users_own():
    def chunk(text, name, collection, chunk_id):
        return Chunk(text=text, source=name, chunk_id=chunk_id,
                     metadata={"filename": name, "collection": collection})

    chunks = [
        chunk("The laplace transform converts a differential equation. "
              "A laplace transform table is given in the appendix.",
              "maths.pdf", "custom", 0),
        chunk("Reciprocal rank fusion merges two rankings. "
              "Reciprocal rank fusion needs no score calibration.",
              "deck.pdf", "course", 1),
    ]
    topics = suggest_topics(chunks, limit=4)
    assert "laplace transform" in topics
    assert "rank fusion" in topics
    # The user's own upload is served first, whatever the file names are.
    assert topics[0] == "laplace transform"


def test_topics_on_an_empty_index_are_empty():
    assert suggest_topics([]) == []


# ------------------------------------------------------- corpus file handling
def test_upload_cannot_escape_the_corpus_folder():
    import tempfile

    hostile_names = ["../../escaped.pdf", r"..\..\escaped.pdf", "/etc/passwd.pdf"]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        target = root / "custom"
        target.mkdir()
        for index, hostile in enumerate(hostile_names):
            # Distinct payloads, so an identical-content skip cannot hide a write.
            destination, _written = corpus.save_upload(hostile, f"%PDF-{index}".encode(), target)
            assert destination is not None, f"{hostile!r} should be kept as a bare name"
            assert destination.parent == target.resolve(), f"{hostile!r} escaped to {destination}"

        assert not (root / "escaped.pdf").exists(), "a file was written outside the corpus folder"
        assert sorted(path.name for path in target.glob("*")) == ["escaped.pdf", "passwd.pdf"]


def test_upload_rejects_unsupported_and_empty_names():
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)
        for bad in ("payload.exe", "script.py", "", "..", "."):
            destination, written = corpus.save_upload(bad, b"x", target)
            assert destination is None and not written, f"{bad!r} should be rejected"


def test_identical_upload_is_not_rewritten():
    """A rerun must not touch the file, or the fingerprint would keep changing."""
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory)
        first, written_first = corpus.save_upload("notes.md", b"content", target)
        second, written_second = corpus.save_upload("notes.md", b"content", target)
        assert written_first and not written_second
        assert first == second


def test_fingerprint_tracks_additions_and_removals():
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        empty = corpus.fingerprint(root)

        (root / "a.md").write_text("first document", encoding="utf-8")
        with_one = corpus.fingerprint(root)
        assert with_one != empty, "adding a document must change the cache key"
        assert corpus.fingerprint(root) == with_one, "fingerprint must be stable"

        (root / "b.md").write_text("second document", encoding="utf-8")
        with_two = corpus.fingerprint(root)
        assert with_two not in {empty, with_one}

        (root / "b.md").unlink()
        assert corpus.fingerprint(root) == with_one, "removal must restore the key"

        # An unsupported file is not part of the corpus and must not count.
        (root / "ignored.exe").write_bytes(b"binary")
        assert corpus.fingerprint(root) == with_one


def test_folder_readme_is_not_treated_as_a_user_document():
    """The folder's own README documents the corpus; it is not part of it.

    The loader already skips it, so listing it would offer a delete button
    for a file that never reaches the index - and it was deleted that way.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        readme = root / "README.md"
        readme.write_text("How to use this folder", encoding="utf-8")
        before = corpus.fingerprint(root)

        assert corpus.list_documents(root) == [], "the folder README was listed"
        assert not corpus.is_supported("README.md")
        assert corpus.safe_destination("README.md", root) is None, "README is not uploadable"
        assert not corpus.delete_document(readme, root), "the folder README must not be deletable"
        assert readme.exists()

        (root / "notes.md").write_text("real document", encoding="utf-8")
        assert [p.name for p in corpus.list_documents(root)] == ["notes.md"]
        assert corpus.fingerprint(root) != before, "a real document must change the key"


def test_delete_refuses_paths_outside_the_user_folder():
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        allowed = root / "custom"
        allowed.mkdir()
        protected = root / "course.pdf"
        protected.write_bytes(b"%PDF")
        mine = allowed / "mine.pdf"
        mine.write_bytes(b"%PDF")

        assert not corpus.delete_document(protected, allowed)
        assert protected.exists(), "a file outside the user folder must survive"
        assert corpus.delete_document(mine, allowed)
        assert not mine.exists()
        assert not corpus.delete_document(mine, allowed), "deleting twice is not an error"


def test_list_documents_only_returns_supported_files():
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "slides.pdf").write_bytes(b"%PDF")
        (root / "notes.md").write_text("x", encoding="utf-8")
        (root / "binary.exe").write_bytes(b"x")
        assert [p.name for p in corpus.list_documents(root)] == ["notes.md", "slides.pdf"]
        assert corpus.list_documents(root / "missing") == []


# -------------------------------------------------------------------- metrics
def test_metrics_on_known_rankings():
    relevant = {17, 18, 19}
    perfect = [17, 18, 19, 40, 41]
    assert ev.recall_at_k(perfect, relevant, 5) == 1.0
    assert ev.reciprocal_rank(perfect, relevant) == 1.0
    assert ev.average_precision(perfect, relevant) == 1.0
    assert ev.hit_at_k(perfect, relevant, 5) == 1.0

    # First relevant result in position 3 -> RR = 1/3.
    delayed = [1, 2, 18, 3, 4]
    assert abs(ev.reciprocal_rank(delayed, relevant) - 1 / 3) < 1e-9
    assert ev.hit_at_k(delayed, relevant, 2) == 0.0
    assert ev.hit_at_k(delayed, relevant, 3) == 1.0

    missed = [1, 2, 3]
    assert ev.recall_at_k(missed, relevant, 3) == 0.0
    assert ev.reciprocal_rank(missed, relevant) == 0.0
    assert ev.average_precision(missed, relevant) == 0.0


def test_map_penalises_irrelevant_results_above_relevant_ones():
    relevant = {5, 6}
    clean = ev.average_precision([5, 6, 99], relevant)
    noisy = ev.average_precision([99, 5, 6], relevant)
    assert clean > noisy, "mAP must punish irrelevant results ranked first (slide 51)"


def test_pages_of_deduplicates_and_preserves_rank_order():
    chunks = [
        ScoredChunk(Chunk(text="a", source="s", chunk_id=0, metadata={"page": 19}), 0.9),
        ScoredChunk(Chunk(text="b", source="s", chunk_id=1, metadata={"page": 19}), 0.8),
        ScoredChunk(Chunk(text="c", source="s", chunk_id=2, metadata={"page": 17}), 0.7),
    ]
    assert ev.pages_of(chunks) == [19, 17]


# ------------------------------------------------------------------- end-to-end
def test_full_pipeline_on_the_course_corpus():
    from rag.pipeline import RAGPipeline

    config = RAGConfig.advanced()
    config.embedding.backend = "hashing"
    config.rerank.backend = "lexical"
    config.generation.backend = "extractive"

    pipeline = RAGPipeline(config, label="test").index(persist=False)
    assert len(pipeline.chunks) > 10

    answer = pipeline.answer("Which metrics are used to evaluate retrieval?")
    assert answer.sources and answer.answer
    assert 51 in [s.chunk.metadata.get("page") for s in answer.sources]
    assert set(answer.timings) >= {"retrieval", "rerank", "generation"}


def test_a_failed_generator_falls_back_to_extraction_not_to_a_raw_passage():
    """When the LLM call fails, what replaces it must still be an answer.

    Printing the best passage raw shows whatever the document happens to
    hold at that point - in a revision guide, the question itself and the
    number of the next one - so a failure read as the system repeating the
    question back. The extractive backend quotes the same corpus but picks
    sentences that answer, and declines when none do.
    """
    from rag.pipeline import RAGPipeline

    config = RAGConfig.advanced()
    config.embedding.backend = "hashing"
    config.rerank.backend = "lexical"
    config.generation.backend = "extractive"

    pipeline = RAGPipeline(config, label="test").index(persist=False)

    class Broken:
        name, model_name = "broken", "broken"

        def available(self) -> bool:
            return True

        def generate(self, query, chunks):
            raise RuntimeError("OpenAI API error 403")

    pipeline.generator = Broken()
    answer = pipeline.answer("Which metrics are used to evaluate retrieval?")

    assert "generation unavailable" in answer.answer, "the failure should still be stated"
    assert "Most relevant passage" not in answer.answer, "a raw passage was printed"
    assert "in their own words" in answer.answer or "do not contain enough" in answer.answer, (
        f"the fallback was not the extractive backend: {answer.answer[:200]}"
    )


def test_a_models_own_citation_markers_become_the_applications():
    """gpt-oss cites the way a hosted file-search tool taught it.

    It answers with 【2†L1-L9】 however plainly the prompt asks for [2], and
    the reply then carries two citation systems at once - one of which the
    page renders as itself, in a demo, next to the Sources list it fails to
    match. A marker naming a passage that was never sent is dropped rather
    than renumbered: pointing at nothing is worse than not pointing.
    """
    from rag.generator import tidy

    tidied = tidy("Quantities characterize a problem \u30102\u2020L1-L9\u3011 \u30103\u2020L1-L8\u3011 .", passages=5)
    assert tidied == "Quantities characterize a problem [2] [3].", tidied
    assert tidy("Stated plainly \u301099\u2020L1-L4\u3011 .", passages=5) == "Stated plainly.", "a marker for a passage that does not exist was kept"
    assert tidy("Already right [1] and [2][3].", passages=5) == "Already right [1] and [2][3]."


def test_mathematics_survives_the_trip_to_the_page():
    """A formula in an answer was being shown as its own source code.

    Models delimit mathematics with \\( \\) and \\[ \\], and markdown reads a
    backslash before a bracket as an escape and removes it, so a correct
    answer about sample covariance reached the screen as
    "[ s_{xy}= \\frac{...}{n-1} ]". Streamlit renders LaTeX between dollar
    signs.
    """
    from rag.generator import tidy

    answer = tidy(r"Computed with \[ s_{xy}= \frac{a}{n-1} \] where \(x_i\) is an observation.", passages=3)

    assert "$$" in answer and "s_{xy}" in answer, f"the displayed formula was not converted: {answer}"
    assert "$x_i$" in answer, f"the inline formula was not converted: {answer}"
    assert "\\[" not in answer and "\\(" not in answer, "a raw LaTeX delimiter survived"


def test_naive_and_advanced_differ_in_components():
    naive, advanced = RAGConfig.naive(), RAGConfig.advanced()
    assert (naive.retrieval.mode, naive.rerank.enabled) == ("dense", False)
    assert (advanced.retrieval.mode, advanced.rerank.enabled) == ("hybrid", True)


if __name__ == "__main__":
    failures = 0
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    for name, test in tests:
        try:
            test()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}: {exc}")
        except Exception as exc:
            failures += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
