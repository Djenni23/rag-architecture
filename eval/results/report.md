# Retrieval evaluation

Metrics from course slide 51, measured at top-k = 5 over 25 gold questions.

| configuration | Recall@k | MRR | mAP | Accuracy | latency (ms) |
|---|---|---|---|---|---|
| naive | 0.741 | 0.681 | 0.628 | 0.800 | 28 |
| bm25-only | 0.848 | 0.768 | 0.746 | 0.880 | 3 |
| hybrid-no-rerank | 0.789 | 0.740 | 0.707 | 0.840 | 32 |
| advanced | 0.853 | 0.793 | 0.755 | 0.920 | 3779 |

## Active components per configuration

**naive**
- architecture: `naive`
- chunking: `recursive (800 chars, 120 overlap)`
- embedding: `sentence-transformers:sentence-transformers/all-MiniLM-L6-v2`
- vector_store: `numpy`
- retriever: `dense`
- reranker: `none`
- generator: `extractive`
- chunks_indexed: `619`

**bm25-only**
- architecture: `bm25-only`
- chunking: `recursive (800 chars, 120 overlap)`
- embedding: `sentence-transformers:sentence-transformers/all-MiniLM-L6-v2`
- vector_store: `numpy`
- retriever: `bm25`
- reranker: `none`
- generator: `extractive`
- chunks_indexed: `619`

**hybrid-no-rerank**
- architecture: `hybrid-no-rerank`
- chunking: `recursive (800 chars, 120 overlap)`
- embedding: `sentence-transformers:sentence-transformers/all-MiniLM-L6-v2`
- vector_store: `numpy`
- retriever: `hybrid`
- reranker: `none`
- generator: `extractive`
- chunks_indexed: `619`

**advanced**
- architecture: `advanced`
- chunking: `recursive (800 chars, 120 overlap)`
- embedding: `sentence-transformers:sentence-transformers/all-MiniLM-L6-v2`
- vector_store: `numpy`
- retriever: `hybrid`
- reranker: `cross-encoder`
- generator: `extractive`
- chunks_indexed: `619`

## Hardest questions for `naive`

| id | question | expected | retrieved | RR |
|---|---|---|---|---|
| q03 | What are the problems with Naive RAG? | [16] | [2, 4, 1, 10] | 0.00 |
| q06 | Which vector databases are mentioned? | [14] | [9, 11, 4, 3, 1] | 0.00 |
| q08 | Why do large language models hallucinate? | [22] | [19, 1, 14, 11] | 0.00 |
| q14 | What are the advantages and disadvantages of RAG compared to finetuning? | [53] | [1, 2, 14, 4] | 0.00 |
| q23 | Why is human checking of the context time consuming? | [47] | [14, 1, 20, 8, 10] | 0.00 |
