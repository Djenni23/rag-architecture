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
python tests/test_rag.py                       # unit tests
```

---

## The corpus

| Folder | Contents |
|---|---|
| `data/raw/course/` | The course deck (committed) |
| `data/raw/public/` | 6 papers behind the deck, fetched by `scripts/download_corpus.py` (not committed) |
| `data/raw/custom/` | Drop your own PDF / TXT / MD / DOCX / PPTX here |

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

<!-- RESULTS -->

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
