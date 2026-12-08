"""Starter prompts mined from whatever is actually indexed.

The app used to show a fixed list of questions about the slide deck. That is
wrong for a tool whose corpus is whatever the user uploads: drop a maths exam
in and the chips still offered to explain re-rankers.

So the chips are derived from the index instead. For every document, the
phrases that are frequent in *that* document and rare in the others are the
ones that describe it - tf-idf, applied with the document rather than the
chunk as the unit. One topic is taken per document in turn, so a 300-chunk
PDF cannot fill every slot, and the user's own uploads are served first.

Bigrams, not single words: "laplace transform" and "rank fusion" read as
topics, while "laplace" and "fusion" read as noise.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .chunking import Chunk
from .query import STOPWORDS, tokenize

# Three letters is enough to keep "map" or "rag" and drop the "a"/"of" that
# survive tokenisation, plus the stray "p" of a "[page 4]" marker.
MIN_TOKEN_LENGTH = 3

# A phrase seen once is usually an accident of one sentence. Relaxed
# automatically below when a document is too small for anything to repeat.
MIN_OCCURRENCES = 2


def phrases(tokens: list[str]) -> list[str]:
    """Adjacent pairs of content words.

    Stop words and short tokens break the stream rather than being skipped
    over: in "rank of fusion" the words are not adjacent, and gluing them
    into "rank fusion" would invent a phrase the document never used.
    """
    found: list[str] = []
    run: list[str] = []
    for token in tokens:
        if len(token) >= MIN_TOKEN_LENGTH and token.isalpha() and token not in STOPWORDS:
            run.append(token)
            continue
        found.extend(f"{a} {b}" for a, b in zip(run, run[1:]))
        run = []
    found.extend(f"{a} {b}" for a, b in zip(run, run[1:]))
    return found


def _document_key(chunk: Chunk) -> tuple[int, str]:
    """Sort key putting the user's own documents before the shipped corpus."""
    collection = str(chunk.metadata.get("collection", ""))
    name = str(chunk.metadata.get("filename", chunk.source))
    return (0 if collection == "custom" else 1, name)


def suggest_topics(chunks: list[Chunk], limit: int = 5) -> list[str]:
    """Return up to ``limit`` topic phrases, one per document in turn."""
    per_document: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
    for chunk in chunks:
        per_document[_document_key(chunk)].update(phrases(tokenize(chunk.text)))
    if not per_document:
        return []

    document_frequency: Counter[str] = Counter()
    for counts in per_document.values():
        document_frequency.update(counts.keys())
    total = len(per_document)

    ranked: list[list[str]] = []
    for _, counts in sorted(per_document.items()):
        items = [item for item in counts.items() if item[1] >= MIN_OCCURRENCES] or list(counts.items())
        scored = sorted(
            (
                (-count * math.log(1.0 + total / document_frequency[phrase]), phrase)
                for phrase, count in items
            )
        )
        ranked.append([phrase for _, phrase in scored])

    chosen: list[str] = []
    for position in range(max((len(column) for column in ranked), default=0)):
        for column in ranked:
            if len(chosen) >= limit:
                return chosen
            if position < len(column) and column[position] not in chosen:
                chosen.append(column[position])
    return chosen
