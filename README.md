# RAG Architecture - Ask Your Documents

**Try it: [ask-your-documents.streamlit.app](https://ask-your-documents.streamlit.app)**
- the deployed copy. Add your own documents or question the course deck it
ships with; uploads there are private to your session and discarded when
the server restarts. It sleeps after a few quiet days, so the first visit
may take a minute to wake it. A seven-slide overview of the project is in
[`presentation.pptx`](presentation.pptx).

A Retrieval-Augmented Generation system built for the **Advanced AI** course,
implementing the three architectures described in the course deck
*Masterclass: Retrieval-augmented generation*: **Naive RAG**, **Advanced RAG**
and **Modular RAG**, with quantitative retrieval evaluation.

Drop in documents on **any subject** - PDF, Word, PowerPoint, Markdown or
plain text - and ask questions about them. The answer is built only from the
passages retrieved from those files, and every passage is quoted with the
document and page it came from. Nothing about the pipeline is specific to one
corpus: the repository ships the course deck and six research papers so there
is something to try it on, and both can be removed.

```
Question  ->  [query treatment]  ->  [dense + BM25 retrieval]  ->  [re-ranking]  ->  [LLM]  ->  Answer + citations
```

---

## Why this exists

A language model does not know your documents. Asked about one, it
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
streamlit run app.py --server.address=localhost
```

`--server.address=localhost` keeps the app off the local network. It is not
in `config.toml` on purpose: a hosted instance has to bind every interface
to be reachable at all.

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
| `data/raw/custom/` | Your own documents (not committed) |

Add your own documents from the **Your documents** panel in the app's sidebar,
or by copying files into `data/raw/custom/` and re-running the ingest step.
Supported: PDF, TXT, MD, DOCX, PPTX. The same panel removes a document again.

Once you have documents of your own, an **Answer from** control appears at
the top of the sidebar: *My documents only* or *Everything indexed*. It is not
a display filter - the excluded folders are never loaded, never chunked and
never embedded, so there is no path by which a passage from them could reach
an answer. The two scopes are cached separately, so switching back is instant
the second time.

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

The evaluation deliberately **excludes** `data/raw/custom/`: the gold
questions are about the committed corpus, so a number in the report must not
depend on which documents happen to be uploaded on the machine that ran it.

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

**Why acronym expansion is conditional on the corpus.** Query treatment also
expands acronyms, because a lexical index cannot match `mAP` against *mean
average precision*. Done unconditionally, that generality breaks: in a maths
document "map" means a map, and expanding it injected three unrelated search
terms, which pulled up a passage about means and averages instead of the one
the question was about. An expansion is now accepted only if the indexed
corpus actually contains the expanded phrase, checked once per index. The test
is literal - a plural or a hyphen variant counts as absent - which errs toward
not expanding, and the evaluation shows that is the right direction to err in.

**Why unreadable documents are reported in the UI.** A file that cannot be
parsed must not fail silently. A Word document sat in the sidebar, listed as
part of the corpus, while the parser for `.docx` was not installed - the file
had never been indexed, and the only trace was a log line. Every parse failure
is now surfaced in the app with the file name, the reason and what to do about
it (install a package, or OCR a scanned PDF). Word tables are read as well as
paragraphs, since an exam paper or a datasheet keeps much of its content there.

**Why the starter chips are mined from the index.** The suggestion chips used
to be fixed questions about the slide deck, which is wrong for an app whose
corpus is whatever the user uploads. They are now derived from the index: the
bigrams that are frequent in one document and rare in the others - tf-idf with
the document as the unit - one topic per document in turn, the user's own
uploads first.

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

25 questions, top-k = 5, over 619 chunks from the course deck and six papers,
embedded with MiniLM-L6-v2, with `data/raw/custom/` excluded so the run is
reproducible from a fresh clone. Reproduce with `python eval/evaluate.py`.

| configuration | retrieval | re-rank | Recall@5 | MRR | mAP | Accuracy | latency |
|---|---|---|---|---|---|---|---|
| **naive** | dense | no | 0.741 | 0.681 | 0.628 | 0.800 | 22 ms |
| bm25-only | lexical | no | **0.875** | **0.808** | **0.773** | **0.920** | **2 ms** |
| hybrid-no-rerank | dense + BM25 | no | 0.789 | 0.760 | 0.718 | 0.840 | 23 ms |
| **advanced** | dense + BM25 | yes | 0.853 | 0.793 | 0.755 | **0.920** | 2 871 ms |

**Advanced RAG beats Naive RAG on every metric.** Accuracy rises from 0.800 to
0.920, and mAP - the metric slide 51 singles out as the one that "cares if
incorrect documents appear" - improves most, from 0.628 to 0.755. That is the
expected result, and it is what slides 16-19 predict.

Three findings that were *not* expected, and that matter more than the headline:

**1. BM25 alone *beats* the full Advanced pipeline, and is 1 400x faster.**
Lexical search reaches Recall 0.875 against Advanced's 0.853, in 2 ms against
2 871 ms, with the same Accuracy of 0.920. The honest explanation is that the
gold questions reuse the deck's own vocabulary - ask "what is a reranker" and
the word "reranker" is literally on the target slide. Lexical matching is close
to optimal under those conditions. Dense retrieval earns its cost on
paraphrased questions, where no word is shared; the gold set under-represents
that case, and saying so is more useful than claiming a win the numbers do not
support.

Part of that BM25 score was won by *removing* a feature. Making acronym
expansion conditional on the corpus (see Design decisions) moved BM25 from
0.848 to 0.875 Recall and from 0.880 to 0.920 Accuracy - one gold question out
of 25, *"How is GPT trained?"*. The expansion test is deliberately literal:
the deck writes "Generative Pretrained Transformer**s**" and the table has the
singular, so the phrase counts as absent and "GPT" is no longer expanded. The
accident is informative. Expanding that acronym was *harmful*: it added three
common words to a query whose answer slides say "GPT" literally, and they
pulled unrelated passages up with them. A conservative test that declines to
expand is the right failure direction. The dense and Advanced rows did not
move, since the change only touches the lexical side - which is also why
measuring each configuration separately is worth the runtime.

**2. Hybrid retrieval without re-ranking is *worse* than BM25 alone**
(0.789 vs 0.875). Fusing a weaker dense ranking into a strong lexical one
dilutes it. Re-ranking then recovers most of what fusion lost (0.789 -> 0.853)
without reaching the lexical baseline. So the two Advanced RAG components are
not independent improvements that stack: the reranker is repairing damage the
fusion caused, which is a different claim from the one slides 16-19 suggest,
and only measuring them separately shows it.

**3. Naive RAG fails by retrieving the table of contents.** The questions it
misses completely - problems with Naive RAG (p.16), vector databases (p.14),
hallucination (p.22) - all return pages 1, 2 and 4 instead. Page 2 is the
deck's *Index* slide: it names every topic in the course, so its embedding sits
close to every possible question while answering none of them. A single vector
cannot represent a list of unrelated topics. BM25 is immune, because an index
slide contains each term only once, and the cross-encoder rejects these pages
on sight.

**What this means for the architecture.** On this corpus and this gold set the
cross-encoder's ~2.9 s per query on CPU lands 2 points of Recall *below* free
lexical search. That is not an argument against Advanced RAG - it is an
argument against adopting it without measuring. A defensible production
configuration here would serve BM25 first, add dense retrieval for paraphrased
questions, and re-rank only when the top candidates score close together,
keeping the cross-encoder off the hot path. The system supports exactly this:
the sidebar switches re-ranking off, and `--configs` measures the consequence.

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
├── app.py                  entry point: hands over to shell.py
├── shell.py                page config and navigation, shared by both entry points
├── app_pages/
│   ├── assistant.py        the entry point the deployed app is started from
│   ├── chat.py             the chat interface
│   ├── evaluation.py       the measured results, read from eval/results/
│   ├── privacy.py          what leaves the machine, and what does not
│   └── terms.py            what the project is and does not promise
├── requirements.txt
├── src/rag/
│   ├── config.py           all settings; naive() and advanced() presets
│   ├── corpus.py           add/remove user documents, corpus fingerprint
│   ├── loaders.py          document parsing
│   ├── chunking.py         chunking strategies + de-duplication
│   ├── embeddings.py       MiniLM-L6-v2 + hashing fallback
│   ├── vectorstore.py      NumPy / Chroma backends
│   ├── query.py            query treatment (slide 12)
│   ├── topics.py           starter chips mined from the index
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
├── tests/
│   ├── test_rag.py         unit tests
│   └── test_app_smoke.py   renders the app and asks a question
└── data/raw/               course / public / custom corpora
```

---

## Refusing to answer

A retrieval system always has a best passage, including for a question its
documents cannot answer. Quoting that passage is how a grounded system
starts inventing: nothing in the answer is made up, and the answer is still
wrong.

So the pipeline declines when the cross-encoder scores its best passage
below `rerank.min_score`. Only the cross-encoder can be asked this. It is
trained on pairs labelled relevant or not and its output is a logit about
exactly that, whereas a cosine similarity or a BM25 score has no zero - the
top result of any query scores well by being the top result. Naive RAG
therefore has no floor, which is a property of the architecture rather than
an omission.

The threshold was measured, not chosen. Top score of the best passage,
advanced pipeline, 619 chunks:

| Questions | Best-passage score |
|---|---|
| The 25 evaluation questions, all answerable | -7.86 to +8.27 |
| Questions unrelated to the corpus (cooking, geography, a lease) | -11.23 to -10.97 |

`-9.5` sits in that gap. No gold question is refused and every unrelated
question is.

**What it does not catch**, and this matters more than what it does: a
question *about the right subject* that the documents happen not to answer.
Asked for the stages of mathematical modeling, this corpus scores -5.28 -
above the floor, and in the same range as a real question the deck answers
badly. The two populations overlap, so no threshold separates them. Telling
those apart needs a reader that can say "this passage is on topic but does
not answer the question", which is a language model's job and not a
re-ranker's.

---

## Running it publicly

Live at **[ask-your-documents.streamlit.app](https://ask-your-documents.streamlit.app)**,
on Streamlit Community Cloud: dependencies in `requirements.txt`, deployed
from this repository with no build step.

**Two files can start the application, and both have to.** The deployment
was created pointing at `app_pages/assistant.py`, and Community Cloud has no
setting that changes a deployed app's main file - only deleting the app and
deploying it again, which means handing out the URL a second time.
`st.navigation` and `st.set_page_config` take effect only in the script the
host launched, so while that main file drew the chat and nothing else, the
Evaluation, Privacy and Terms pages were reachable on a laptop and nowhere
else, and the deployed tab carried neither the name nor the favicon. The
navigation therefore lives in `shell.py`, which `app.py` and
`app_pages/assistant.py` both call, and the chat moved into `chat.py` as one
page among four - an entry script runs on every rerun, so anything it draws
itself would sit underneath the other three pages as well.
`test_the_hosted_entry_point_shows_the_whole_app` renders the app from the
hosted entry point and walks the pages, so this cannot quietly come back.

Streamlit needs a process that stays up - the session lives in the
server's memory and talks to the browser over an open connection - so
platforms built around request-and-die functions cannot host it, whatever
their size limits. Hugging Face Spaces could, until its free tier dropped
compute in favour of static pages.

**A hosted instance keeps visitors apart.** One container serves everyone
and they share its filesystem, so uploading into the shared corpus would
publish each document to whoever opened the page next, and let them delete
it. Instead every session gets a folder of its own under the system
temporary directory, passed to `index(extra_dirs=...)` and included in the
cache key: a visitor's documents are in their index and in nobody else's,
and nothing outlives the container. Five documents of 20 MB per session,
because one machine is embedding all of them.

`deployment.py` works out that it is hosted from the environment rather
than from a setting someone has to remember: Hugging Face names the Space
it serves, and Streamlit Community Cloud checks the repository out under
`/mount/src`. Neither is a contract, so the switch remains:

```toml
# Advanced settings -> Secrets
RAG_PUBLIC_DEMO = "1"
```

The Privacy page branches on the same signal and describes the hosted case
rather than the local one.

**Generated answers on a hosted instance.** A host cannot reach Ollama, so
without a remote endpoint the app falls back to the extractive baseline:
sentences copied from the retrieved passages, never composed into an answer.
Any OpenAI-compatible endpoint fixes that, OpenAI's own or another provider's,
set in the same Secrets box:

```toml
OPENAI_API_KEY = "..."                               # required
OPENAI_BASE_URL = "https://api.groq.com/openai/v1"   # omit for OpenAI itself
RAG_OPENAI_MODEL = "openai/gpt-oss-120b"             # omit for gpt-4o-mini
```

Model names expire: Groq retired `llama-3.3-70b-versatile` in August 2026,
and a retired name answers with HTTP 404 rather than with anything that says
so. Its deprecation page lists the current replacements.

`deployment.py` copies these into the environment before any page builds a
pipeline, so `src/rag/` stays a library that never imports Streamlit. It is
done there rather than in an entry point because this app has two of them,
and the host launches the one that is not `app.py`: a key read only by
`app.py` would be silently absent on the deployed app, which would answer
extractively and look merely dull rather than misconfigured. With no key the app keeps working on the
extractive backend, which is why the key is optional and the fallback is not
an error path.

**Say who is calling.** Groq sits behind Cloudflare, which refuses urllib's
default `Python-urllib/3.x` signature with HTTP 403 and its own error code
1010 - a reply that names neither the key nor the model, so a correctly
configured deployment looks like a credentials problem. Every request
therefore carries a `User-Agent`.

**Memory is the constraint.** Community Cloud guarantees about 690 MB per
app and allows up to 2.7 GB. PyTorch and the two models fit, but not with
room to spare, which is why `requirements.txt` asks for CPU-only wheels
through an extra index: the default Linux wheel bundles CUDA and runs to
several gigabytes, and nothing here needs a GPU.

If an instance runs out of memory anyway, dropping `sentence-transformers`
is a working fallback rather than a failure. The app degrades to the
hashing embedder and the lexical reranker, which is exactly what the
evaluation measures the cost of.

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
  not implemented. The file is named in the app as unreadable rather than
  passed over in silence, so it is clear that no answer can come from it.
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
