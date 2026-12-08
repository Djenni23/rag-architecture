"""Query treatment: component G of the RAG diagram on slide 12.

Why this module exists, concretely. Asked "What is a reranker and why is it
needed?", BM25 ranked slide 22 ("Why do we need custom LLMs?") above slides
18-19, which are the only slides that contain the word "reranker": the
question's filler words carried more total weight than its one informative
term. Stripping them restores the right ranking.

Dense retrieval does not need this - a transformer handles function words
from context (slide 4) - so the treatment is applied to the lexical side
only, and the user's original wording always reaches the LLM untouched.
"""
from __future__ import annotations

import re
from collections.abc import Mapping

_TOKEN = re.compile(r"[a-zA-Z0-9]+")

# Function words and question scaffolding. Deliberately short: removing a
# word that carries meaning in a technical corpus is worse than keeping a
# harmless one.
STOPWORDS = frozenset(
    """
    a an the this that these those there here
    is are was were be been being am
    do does did doing done
    have has had having
    can could will would shall should may might must
    i you he she it we they me him her us them my your its our their
    and or but if then else so than as because while
    of in on at to for from by with without about into over under between
    what which who whom whose when where why how
    not no nor only own same too very
    s t just also any each few more most other some such
    need needs needed want wants wanted use used using
    explain describe tell give show list mean means
    """.split()
)

# Acronyms are single tokens, so a lexical index cannot match them against
# their expansion, and technical writing uses both forms interchangeably.
# Expansion is conditional on the corpus (see available_acronyms): the app
# indexes whatever the user uploads, and "map" means "mean average precision"
# in a retrieval deck and nothing of the kind in a geography handout.
ACRONYMS = {
    "rag": "retrieval augmented generation",
    "llm": "large language model",
    "llms": "large language models",
    "lora": "low rank adaptation",
    "mrr": "mean reciprocal rank",
    "map": "mean average precision",
    "ir": "information retrieval",
    "rl": "reinforcement learning",
    "hf": "human feedback",
    "bert": "bidirectional encoder representation transformers",
    "gpt": "generative pretrained transformer",
}


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def available_acronyms(text: str) -> dict[str, str]:
    """Keep only the acronyms whose expansion really occurs in ``text``.

    Called once per index with the whole corpus. An expansion is accepted
    only as a phrase, not as scattered words: a maths document contains
    "mean" and "average" without ever meaning mean average precision, so
    expanding "map" there would inject three unrelated search terms.

    The phrase test is literal, so a plural or hyphenated variant counts as
    absent and the acronym is left alone. That is the safe direction: the
    evaluation gained a question when "GPT" stopped being expanded into three
    common words, on a corpus that spells the phrase out in the plural.
    """
    haystack = " " + " ".join(tokenize(text)) + " "
    return {
        acronym: expansion
        for acronym, expansion in ACRONYMS.items()
        if f" {expansion} " in haystack
    }


def treat_query(
    query: str,
    remove_stopwords: bool = True,
    expand_acronyms: bool = True,
    acronyms: Mapping[str, str] | None = None,
) -> list[str]:
    """Turn a natural-language question into lexical search terms.

    ``acronyms`` defaults to the full table; pass the output of
    available_acronyms to expand only what the indexed corpus supports.

    Falls back to the untreated tokens if the treatment removes everything,
    so a question made entirely of common words still searches for something.
    """
    table = ACRONYMS if acronyms is None else acronyms
    tokens = tokenize(query)
    treated: list[str] = []
    for token in tokens:
        if remove_stopwords and token in STOPWORDS:
            continue
        treated.append(token)
        if expand_acronyms and token in table:
            treated.extend(table[token].split())
    return treated or tokens
