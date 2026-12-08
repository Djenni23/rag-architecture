# RAG Architecture - Course Revision Assistant

A Retrieval-Augmented Generation system built for the **Advanced AI** course,
implementing the three architectures described in the course deck
*Masterclass: Retrieval-augmented generation*: **Naive RAG**, **Advanced RAG**
and **Modular RAG**, with quantitative retrieval evaluation.

Ask questions about the course slides and the research papers behind them, and
get an answer grounded in the documents, with a citation for every passage used.

```
Question  ->  [query treatment]  ->  [dense + BM25 retrieval]  ->  [re-ranking]  ->  [LLM]  ->  Answer + citations
```

---

## Why this exists

A language model does not know your documents. Asked about the course deck, it
produces the most probable-sounding text, which is not the same as the truth -
the hallucination problem stated on slide 22 of the deck. RAG fixes this by
retrieving the relevant passages first and asking the model to answer *only*
from them. Open-book instead of from memory.

---

## Quickstart

```bash
# 1. Install
pip install -r requirements.txt

# 2. Fetch the public papers (the course PDF is already in the repo)
python scripts/download_corpus.py

# 3. Run the app
streamlit run app.py
```

No API key is required. Embeddings run locally; if no LLM backend is found the
system answers extractively from the retrieved passages. See
[Generation backends](#generation-backends) to enable generated prose.

Other entry points:

```bash
python scripts/ingest.py                       # build and save the vector index
python scripts/ask.py "What is a reranker?"    # command line
python eval/evaluate.py                        # retrieval metrics (slide 51)
python tests/test_rag.py                       # unit tests (fast, offline)
RAG_EMBEDDING_BACKEND=hashing python tests/test_app_smoke.py   # renders the app headlessly
```

Both files also run under `pytest`. The unit tests cover chunking, page-aligned
citations, de-duplication, embedding normalisation, BM25 ranking, query
treatment and each evaluation metric against hand-checked rankings. The smoke
test executes the Streamlit script through `AppTest`, because a server that
starts is not proof that the page renders.

---

## The corpus

| Folder | Contents |
|---|---|
| `data/raw/course/` | The course deck (committed) |
| `data/raw/public/` | 6 papers behind the deck, fetched by `scripts/download_corpus.py` (not committed) |
| `data/raw/custom/` | Your own documents |

Add your own documents from the **Your documents** panel in the app's sidebar,
or by copying files into `data/raw/custom/` and re-running the ingest step.
Supported: PDF, TXT, MD, DOCX, PPTX. The same panel removes a document again.

Two details make this work rather than appear to work:

- The pipeline cache is keyed on a **fingerprint of the corpus** (every file's
  path, size and modification time), not on the sidebar settings alone.
  Without that, a document added through the UI would be silently ignored
  until some other setting changed.
- Uploads are written using the **base name only**, and the resolved path is
  checked to be inside `data/raw/custom/`. A file named `../../config.toml`
  would otherwise overwrite a project file. Deletion is restricted to that
  same folder, so the course deck and the downloaded papers cannot be removed
  through the UI. Both rules are covered by tests.

The public papers are the primary sources the slides summarise - including the
survey that defines the Naive / Advanced / Modular taxonomy of slides 13-21 -
so the assistant can answer beyond the bullet points.

---

## How the pipeline maps to the course

Every stage below is a separate, replaceable module. The slide references point
at the part of the deck each one implements.

| Stage | Slides | Module | What it does |
|---|---|---|---|
| Parsing | 6, 15 | `loaders.py` | PDF, TXT, MD, DOCX, PPTX -> text, page by page |
| Chunking | 6 | `chunking.py` | Splits text; three strategies; de-duplicates repeated slides |
| Embedding | 6, 14 | `embeddings.py` | **MiniLM-L6-v2**, the model named on slide 14 |
| Indexing | 6, 14 | `vectorstore.py` | NumPy exact search, or **Chroma** |
| Query treatment | 12 (G) | `query.py` | Strips filler words, expands acronyms |
| Search | 9-11 | `retriever.py` | Dense, BM25, or hybrid via reciprocal rank fusion |
| Re-ranking | 17-19 | `reranker.py` | Cross-encoder promotes the best candidates |
| Generation | 5, 22 | `generator.py` | Ollama / OpenAI / extractive, with a grounded prompt |
| Orchestration | 13-21 | `pipeline.py` | Assembles the three architectures |
| Evaluation | 51 | `eval/evaluate.py` | Recall@k, MRR, mAP, Accuracy |

### The three architectures

```mermaid
flowchart LR
    Q[Question] --> QT[Query treatment]
    QT --> D[Dense search<br/>MiniLM embeddings]
    QT --> B[BM25 search<br/>lexical]
    D --> F[Rank fusion]
    B --> F
    F --> R[Re-ranking<br/>cross-encoder]
    R --> G[LLM<br/>grounded prompt]
    G --> A[Answer + citations]

    style D fill:#e8f0fe
    style B fill:#fef0e8
    style R fill:#e8f8ec
```

| | Retrieval | Re-ranking | Slides |
|---|---|---|---|
| **Naive RAG** | dense only | no | 14-15 |
| **Advanced RAG** | hybrid (dense + BM25) | yes | 16-19 |
| **Modular RAG** | configurable at runtime | configurable | 20 |

All three are the *same* class with a different configuration - which is
exactly the property slide 20 describes: addition, replacement and
reconfiguration of modules. Switch between them in the app's sidebar.

---

## Design decisions

**Why re-ranking matters.** Slide 19 makes a subtle point: *"The ranker is not
compressing into vectors. Theoretically, it loses less information."* A
bi-encoder embeds the query and the passage into one vector each
*independently*, then compares them - information is discarded before the
comparison happens. A cross-encoder reads the pair *together*, so nothing is
compressed away. It is far too slow to run over a whole corpus, hence the
two-stage design: retrieve ~20 candidates cheaply, then re-rank them
accurately and keep the best 5.

**Why hybrid retrieval.** Dense search matches meaning: the query *"is food
ok?"* finds *"fast food produces fat"* with no shared words (slide 15). But it
can miss a rare literal token such as "LoRA". BM25 does the opposite. Fusing
both addresses the low-precision and low-recall failures listed on slide 16.
The two scores live on incompatible scales, so they are merged by *reciprocal
rank fusion* - combining ranks, not scores, which needs no calibration.

**Why query treatment was necessary.** Asked *"What is a reranker and why is it
needed?"*, BM25 initially ranked slide 22 (*"Why do we need custom LLMs?"*)
above slides 18-19 - the only slides containing the word "reranker". The
question's filler words outweighed its one informative term. Removing them
fixed the ranking. This is component **G, Query Treatment** on slide 12.

**Why de-duplication.** Slide decks are built incrementally, so consecutive
slides repeat almost verbatim (pages 6-11 and 33-41 of the deck). Indexing all
of them produces the *"Redundancy and Repetition"* failure listed on slide 16:
the top-k fills with copies of one passage, and the model sees less distinct
evidence. Exact duplicates are dropped at index time, and the pages they
appeared on are kept for citations.

**Why chunking happens page by page.** A chunk that straddles two pages cannot
be cited honestly. Splitting on page boundaries first means "p.19" in an
answer really means page 19.

**Why every component has a fallback.** `sentence-transformers` pulls in
PyTorch, which is a large install. If it is missing, the system degrades to a
hashing embedder and a lexical reranker instead of crashing, so the app runs on
any machine. The evaluation script measures what that fallback costs.

---

## Evaluation

The deck devotes eight slides to evaluation (45-52), so the system is measured,
not just demonstrated. Slide 51 names four retrieval metrics, and all four are
implemented in `eval/evaluate.py`:

| Metric | Slide 51's definition |
|---|---|
| **Recall@k** | "the percentage of correct documents returned by the retriever" |
| **MRR** | "to measure the order in which the documents are returned" |
| **mAP** | "same as MRR, but this one cares if incorrect documents appear" |
| **Accuracy** | "if I know X query must result into Y document, let's ensure the retrieval correctly returns it" |

The gold set (`eval/questions.json`) holds 25 questions with the slides that
actually answer them, written by reading the deck rather than by running the
system, so it does not reward the retriever's own biases.

```bash
python eval/evaluate.py                                  # all four configurations
python eval/evaluate.py --top-k 3 --configs naive,advanced
```

Results are written to `eval/results/report.md` and `eval/results/results.json`.

### Results

25 questions, top-k = 5, over 621 chunks from the course deck and six papers,
embedded with MiniLM-L6-v2. Reproduce with `python eval/evaluate.py`.

| configuration | retrieval | re-rank | Recall@5 | MRR | mAP | Accuracy | latency |
|---|---|---|---|---|---|---|---|
| **naive** | dense | no | 0.741 | 0.681 | 0.628 | 0.800 | 28 ms |
| bm25-only | lexical | no | 0.848 | 0.768 | 0.746 | 0.880 | **3 ms** |
| hybrid-no-rerank | dense + BM25 | no | 0.789 | 0.740 | 0.707 | 0.840 | 21 ms |
| **advanced** | dense + BM25 | yes | **0.853** | **0.793** | **0.755** | **0.920** | 3 053 ms |

**Advanced RAG beats Naive RAG on every metric.** Accuracy rises from 0.800 to
0.920, and mAP - the metric slide 51 singles out as the one that "cares if
incorrect documents appear" - improves most, from 0.628 to 0.755. That is the
expected result, and it is what slides 16-19 predict.

Three findings that were *not* expected, and that matter more than the headline:

**1. BM25 alone nearly matches the full Advanced pipeline, 1 000x faster.**
Lexical search reaches Recall 0.848 against Advanced's 0.853, in 3 ms against
3 053 ms. The honest explanation is that the gold questions reuse the deck's
own vocabulary - ask "what is a reranker" and the word "reranker" is literally
on the target slide. Lexical matching is close to optimal under those
conditions. Dense retrieval earns its cost on paraphrased questions, where no
word is shared; the gold set under-represents that case, and saying so is more
useful than claiming a win the numbers do not support.

**2. Hybrid retrieval without re-ranking is *worse* than BM25 alone**
(0.789 vs 0.848). Fusing a weaker dense ranking into a strong lexical one
dilutes it. Re-ranking is what makes fusion pay off: it recovers the loss and
goes past it (0.853). So the two Advanced RAG components are not independent
improvements that stack - the reranker is what rescues the fusion. Measuring
them separately is the only way to see this.

**3. Naive RAG fails by retrieving the table of contents.** The questions it
misses completely - problems with Naive RAG (p.16), vector databases (p.14),
hallucination (p.22) - all return pages 1, 2 and 4 instead. Page 2 is the
deck's *Index* slide: it names every topic in the course, so its embedding sits
close to every possible question while answering none of them. A single vector
cannot represent a list of unrelated topics. BM25 is immune, because an index
slide contains each term only once, and the cross-encoder rejects these pages
on sight.

**What this means for the architecture.** The cross-encoder's ~3 s per query
on CPU buys +1.5 points of Recall over BM25 alone - a poor trade for an
interactive app. A defensible production configuration would run BM25 and dense
search, re-rank only when the top scores are close, and keep the cross-encoder
off the hot path. The system supports exactly this: the sidebar switches
re-ranking off, and `--configs` measures the consequence.

---

## Generation backends

Retrieval is always local and free. Generation picks the first available
backend:

| Backend | Setup | Notes |
|---|---|---|
| **Ollama** | `ollama pull llama3.2` then `ollama serve` | Local, free, offline |
| **OpenAI** | `OPENAI_API_KEY=sk-...` in `.env` | Better prose, paid |
| **Extractive** | nothing | Default fallback: copies the most relevant sentences. Cannot rephrase, but never hallucinates |

The prompt in `generator.py` instructs the model to answer only from the
retrieved passages, cite them by number, and say so explicitly when they do not
contain the answer - the direct countermeasure to slide 22's hallucination
problem.

---

## Project structure

```
advanced-ai-hw/
├── app.py                  Streamlit interface
├── requirements.txt
├── src/rag/
│   ├── config.py           all settings; naive() and advanced() presets
│   ├── corpus.py           add/remove user documents, corpus fingerprint
│   ├── loaders.py          document parsing
│   ├── chunking.py         chunking strategies + de-duplication
│   ├── embeddings.py       MiniLM-L6-v2 + hashing fallback
│   ├── vectorstore.py      NumPy / Chroma backends
│   ├── query.py            query treatment (slide 12)
│   ├── retriever.py        dense / BM25 / hybrid
│   ├── reranker.py         cross-encoder / lexical
│   ├── generator.py        Ollama / OpenAI / extractive
│   └── pipeline.py         orchestration of the three architectures
├── eval/
│   ├── questions.json      25-question gold set
│   └── evaluate.py         Recall@k, MRR, mAP, Accuracy
├── scripts/
│   ├── download_corpus.py  fetch the public papers
│   ├── ingest.py           build the index
│   └── ask.py              command-line querying
├── tests/test_rag.py       unit tests
└── data/raw/               course / public / custom corpora
```

---

## Limitations

- **English only.** MiniLM-L6-v2 and the ms-marco cross-encoder are both
  trained on English. A document in another language is indexed without any
  error and then retrieved badly: dense search barely works, and the stop-word
  list in `query.py` is English. Only BM25 still functions, because it matches
  literal tokens. Swapping in `paraphrase-multilingual-MiniLM-L12-v2` and
  `mmarco-mMiniLMv2-L12` would fix it - one line each in `config.py`, which is
  the point of keeping the modules separate - at the cost of a larger download
  and slightly weaker English results.
- **Scanned PDFs are skipped.** A PDF with no text layer needs OCR, which is
  not implemented; the loader warns and moves on.
- **Exact nearest-neighbour search.** Fine for thousands of chunks, not for
  millions. An approximate index (HNSW, FAISS) would be needed at that scale -
  the Chroma backend is a step in that direction.
- **Generation quality depends on the backend.** The extractive fallback cannot
  summarise or merge passages, which is half of what slide 5 describes.
- **The gold set is small.** 25 questions over one deck and six papers measures
  retrieval meaningfully but is not a benchmark; slide 46's advice on labelling
  in phases applies.
- **No active learning loop.** Slide 14's naive diagram includes a human
  feedback / RL component that is out of scope here.
