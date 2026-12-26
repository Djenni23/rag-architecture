"""Text generation: the second half of RAG (slide 5).

"These models excel at merging matching data chunks with a given query,
resulting in unique responses."

Three interchangeable backends (Ollama, OpenAI, extractive). The prompt is
the real defence against hallucination (slide 22): the model is told to
answer *only* from the retrieved context and to say so when the context does
not contain the answer.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import Protocol, runtime_checkable

from .config import GenerationConfig
from .vectorstore import ScoredChunk

logger = logging.getLogger(__name__)

# Sent on every outbound call. Without one, urllib announces itself as
# "Python-urllib/3.x", and Groq sits behind Cloudflare, which refuses that
# signature with HTTP 403 and its own error code 1010 - a reply that names
# neither the key nor the model and so reads as a credentials problem. Any
# honest identifier is enough; this one names the project and nobody.
USER_AGENT = "ask-your-documents/1.0"

SYSTEM_PROMPT = """You are a retrieval-augmented assistant.
Answer the user's question using ONLY the numbered context passages provided.

Rules:
1. Ground every claim in the passages. Do not add outside knowledge.
2. Cite the passages you used with their numbers, like [1] or [2][3].
3. If the passages do not contain the answer, say exactly: "The provided
   documents do not contain enough information to answer this question."
   Do not guess.
4. Be concise and factual.
5. Cite with square brackets and nothing else: [1], or [2][3]. Never use
   any other citation marker.
6. Write mathematics as LaTeX between dollar signs: $s_{xy}$ within a
   sentence, and $$ ... $$ on a line of its own for a displayed formula."""


# A model trained against a hosted file-search tool cites the way that tool
# taught it - 【2†L1-L9】: the passage number, a dagger, and the lines it
# read - and gpt-oss-120b keeps the habit through a prompt that asks for
# [2]. The application's own citations are [n], and that bracket renders as
# itself, so an answer carrying both looks like two systems arguing. Rewrite
# what names a passage we actually sent; drop what does not, because a
# marker pointing nowhere is worse than no marker.
_FILE_SEARCH_CITATION = re.compile(r"【\s*(\d+)[^】]*】")

# Models write displayed mathematics as \[ ... \] and inline mathematics as
# \( ... \). Markdown treats a backslash before a bracket as an escape and
# eats it, so the page showed "[ s_{xy}= \frac{...}{n-1} ]" as plain text,
# which is how a correct answer comes to look broken. Streamlit renders
# LaTeX between dollar signs, which is what these become.
_DISPLAYED_MATHS = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE_MATHS = re.compile(r"\\\((.+?)\\\)", re.DOTALL)


def tidy(text: str, passages: int) -> str:
    """Make a model's answer render the way the application cites and writes.

    Applied to every backend's output, in one place, because this is about
    what a language model emits rather than about which endpoint served it.
    """
    def numbered(match: "re.Match[str]") -> str:
        number = int(match.group(1))
        return f"[{number}]" if 1 <= number <= passages else ""

    text, rewritten = _FILE_SEARCH_CITATION.subn(numbered, text)
    text = _DISPLAYED_MATHS.sub(lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text)
    text = _INLINE_MATHS.sub(lambda m: f"${m.group(1).strip()}$", text)
    if rewritten:
        # A marker sat between a word and its full stop, and dropping or
        # shortening it leaves the spaces behind. Only answers that carried
        # one are touched: a passage quoted by the extractive backend is
        # reproduced as the document wrote it.
        text = re.sub(r" +([.,;:])", r"\1", text)
    return text


def format_context(chunks: list[ScoredChunk]) -> str:
    """Number the passages so the model can cite them."""
    return "\n\n".join(
        f"[{i}] (source: {scored.chunk.citation})\n{scored.chunk.text}"
        for i, scored in enumerate(chunks, start=1)
    )


def build_prompt(query: str, chunks: list[ScoredChunk]) -> str:
    return f"Context passages:\n\n{format_context(chunks)}\n\nQuestion: {query}\n\nAnswer:"


@runtime_checkable
class Generator(Protocol):
    """Interface every generation backend satisfies."""

    name: str
    model_name: str

    def available(self) -> bool: ...
    def generate(self, query: str, chunks: list[ScoredChunk]) -> str: ...


class OllamaGenerator:
    """Local LLM through Ollama - free, offline, no API key."""

    name = "ollama"

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        self.model_name = config.model_name

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.config.ollama_url}/api/tags", timeout=2) as response:
                models = json.loads(response.read()).get("models", [])
            names = [m.get("name", "") for m in models]
            if not any(n.split(":")[0] == self.model_name.split(":")[0] for n in names):
                logger.warning("Ollama is running but %r is not pulled (have: %s)", self.model_name, names)
                return False
            return True
        except Exception:
            return False

    def generate(self, query: str, chunks: list[ScoredChunk]) -> str:
        payload = json.dumps(
            {
                "model": self.model_name,
                "prompt": build_prompt(query, chunks),
                "system": SYSTEM_PROMPT,
                "stream": False,
                "options": {"temperature": self.config.temperature, "num_predict": self.config.max_tokens},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.config.ollama_url}/api/generate", data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read()).get("response", "").strip()


class OpenAIGenerator:
    """Any OpenAI-compatible chat endpoint, used when OPENAI_API_KEY is set.

    The dialect is not OpenAI's property: Groq, OpenRouter and Together
    serve the same ``/chat/completions`` contract, and pointing
    ``OPENAI_BASE_URL`` at one of them is the whole difference. It matters
    here because a hosted deployment cannot reach Ollama, so without a
    remote endpoint this project has no generative backend at all - and
    some of those providers are free, where OpenAI is not.

    Everything is read at construction rather than at import: on Streamlit
    Community Cloud the secrets reach the process after this module is
    imported, and a value captured in a dataclass default would be the one
    from before they arrived.
    """

    name = "openai"

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        base = config.openai_base_url or os.getenv("OPENAI_BASE_URL", "") or "https://api.openai.com/v1"
        self.base_url = base.rstrip("/")
        self.model_name = os.getenv("RAG_OPENAI_MODEL", "") or config.openai_model

    def available(self) -> bool:
        return bool(self.api_key)

    def generate(self, query: str, chunks: list[ScoredChunk]) -> str:
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_prompt(query, chunks)},
                ],
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read())
            return body["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"OpenAI API error {exc.code}: {exc.read().decode(errors='replace')[:200]}") from exc


class ExtractiveGenerator:
    """No-LLM fallback: selects the sentences that best match the query.

    Not generative - it cannot merge or rephrase - but it is always
    available, never hallucinates (every word comes from the sources), and it
    keeps the retrieval half of the system demonstrable on its own.
    """

    name = "extractive"
    _SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

    # Exam papers and revision guides label their questions, and a label
    # opens a new question wherever it appears - which makes it a sentence
    # boundary as surely as a full stop, and marks what follows it as a
    # question rather than an answer. The number or letter is required, or
    # every sentence opening with the word "part" would match.
    _QUESTION_LABEL = re.compile(
        r"(?:^|(?<=\s))(?:Q|Questions?|Exercises?|Problems?|Parts?)\s*[.:)\-]?\s*(?:\d+|[IVX]+|[A-D])\b"
    )
    # A slide is written in bullets and almost never punctuated, so without
    # treating a bullet as the start of a new statement a whole slide is one
    # "sentence" - and quoting it means quoting the slide title and every
    # other bullet along with the one that answers.
    _BULLET = re.compile(r"(?:^|(?<=\s))[\u25aa\u2022\u2023\u25e6\u25cf\u25cb\u00b7]")
    _LEADING_BULLET = re.compile(r"^[\u25aa\u2022\u2023\u25e6\u25cf\u25cb\u00b7\s]+")
    # "A) Lines of code", "B. Productivity": a multiple-choice option is an
    # answer the paper offers for the reader to judge, not a statement the
    # document makes, so quoting one asserts something the source does not.
    _OPTION = re.compile(r"^\(?[A-Da-d][).]\s")
    # Phrasings that only *suggest* a question. Weaker evidence than the
    # patterns above, because an answer written as steps can legitimately
    # open with "Define the problem" - so these demote, they do not drop.
    _INTERROGATIVE = frozenset("what why how when where which who whom whose".split())
    _INSTRUCTION = frozenset(
        """define explain describe discuss state list name outline compare contrast
        distinguish differentiate identify illustrate justify evaluate analyse analyze
        summarise summarize derive prove show calculate compute determine mention
        enumerate provide give suggest comment draw sketch briefly""".split()
    )

    @classmethod
    def _reads_as_a_question(cls, text: str) -> bool:
        """Is it phrased as a question or an instruction, on its first word alone?"""
        first = re.match(r"[A-Za-z]+", text)
        return bool(first) and first.group(0).lower() in (cls._INTERROGATIVE | cls._INSTRUCTION)

    @classmethod
    def _is_a_heading(cls, text: str) -> bool:
        """Is it a title, which names a topic without saying anything about it?

        Title Case is the signal and the missing full stop confirms it: a
        deck's slide titles and a paper's section names are capitalised
        word by word and end with no punctuation. They match a question's
        wording as well as any sentence does, and answer none of it. A
        bullet, which is just as short and just as unpunctuated, reads as
        ordinary prose and is kept - the case is what tells them apart.
        """
        if text[-1:] in ".!?":
            return False
        words = [word for word in re.findall(r"[A-Za-z][\w'-]*", text) if len(word) > 2]
        if len(words) < 2:
            return True
        return sum(1 for word in words if word[0].isupper()) / len(words) >= 0.6

    @classmethod
    def _states_nothing(cls, text: str) -> bool:
        """Phrased as a question or set out as a title: either way it answers nothing.

        Weak evidence, both of them, so this demotes rather than drops.
        """
        return cls._reads_as_a_question(text) or cls._is_a_heading(text)

    @classmethod
    def _is_a_question(cls, text: str) -> bool:
        """Is it part of a question rather than part of an answer?

        Each of these says so on its own: a question mark; a colon, which
        announces what follows and states nothing itself; a question label;
        a multiple-choice option.
        """
        return (
            text.endswith("?")
            or text.endswith(":")
            or bool(cls._QUESTION_LABEL.match(text))
            or bool(cls._OPTION.match(text))
        )

    @classmethod
    def _cut_before(cls, sentence: str, pattern: re.Pattern[str]) -> list[str]:
        """Cut wherever a new item starts inside one "sentence".

        Layout, not punctuation, separates these: a PDF puts a paper's
        title and its first label on one line ("Software Metrics -
        Questions 1-49 Q1."), and a slide puts its title and every bullet
        on one shape. Both arrive glued together, and both then match the
        asker's words better than the sentence that answers.
        """
        cuts = [match.start() for match in pattern.finditer(sentence) if match.start() > 0]
        if not cuts:
            return [sentence]
        pieces, previous = [], 0
        for cut in cuts:
            pieces.append(sentence[previous:cut])
            previous = cut
        pieces.append(sentence[previous:])
        return pieces

    @classmethod
    def _sentences(cls, text: str) -> list[str]:
        """Split a passage into the sentences that may be quoted.

        Punctuation alone is not enough, in both directions. A blank line
        ends a sentence without a full stop, and so does a line that asks
        rather than answers: a slide, a revision guide and a question paper
        all put the question on its own line and the answer on the next,
        with nothing but the line break between them, and without that
        boundary the question and its answer are one "sentence" that can
        never be told apart. An ordinary line end, by contrast, is *not* a
        boundary - a PDF wraps lines mid-sentence, and splitting there
        would quote fragments.
        """
        blocks: list[str] = []
        current: list[str] = []

        def close() -> None:
            if current:
                blocks.append(" ".join(current))
                current.clear()

        for line in text.split("\n"):
            line = line.strip()
            if not line:  # a blank line closes the block
                close()
                continue
            current.append(line)
            # A question written as a heading ends where its line ends. The
            # capital is required for the weaker test: a PDF wrapping
            # "...we define the problem" onto a new line must not be taken
            # for an instruction.
            if cls._is_a_question(line) or (
                line[-1] not in ".!?" and line[0].isupper() and cls._reads_as_a_question(line)
            ):
                close()
        close()

        sentences: list[str] = []
        for block in blocks:
            for part in cls._SENTENCE_END.split(block):
                for piece in cls._cut_before(part, cls._QUESTION_LABEL):
                    sentences.extend(cls._cut_before(piece, cls._BULLET))
        cleaned = (" ".join(cls._LEADING_BULLET.sub("", sentence).split()) for sentence in sentences)
        return [sentence for sentence in cleaned if sentence]

    def __init__(self, config: GenerationConfig, max_sentences: int = 4) -> None:
        self.config = config
        self.max_sentences = max_sentences
        self.model_name = "extractive-baseline"

    def available(self) -> bool:
        return True

    def generate(self, query: str, chunks: list[ScoredChunk]) -> str:
        from .query import tokenize, treat_query

        query_terms = {t for t in treat_query(query) if len(t) > 2}
        if not query_terms:
            return "Please ask a more specific question."
        # Two buckets, because the evidence differs in strength. What is
        # plainly part of a question - a question mark, a colon, a label, a
        # multiple-choice option - is dropped outright. What merely reads
        # like one, or like a title, is held back and quoted only if
        # nothing else matched, so no real answer is lost to a heuristic.
        preferred: list[tuple[float, str, str]] = []
        demoted: list[tuple[float, str, str]] = []
        for index, candidate in enumerate(chunks, start=1):
            for sentence in self._sentences(candidate.chunk.text):
                if len(sentence) < 30:
                    continue
                # A question in the source is never the answer to one, and
                # it scores highest of all: study notes, FAQs and exam
                # papers write the question out, so the document's own
                # wording matches the asker's word for word and outranks
                # the sentence underneath it that actually answers.
                if self._is_a_question(sentence):
                    continue
                tokens = set(tokenize(sentence))
                overlap = len(query_terms & tokens) / len(query_terms)
                if overlap > 0:
                    bucket = demoted if self._states_nothing(sentence) else preferred
                    bucket.append((overlap, sentence, f"[{index}]"))
        scored = preferred or demoted
        if not scored:
            return "The provided documents do not contain enough information to answer this question."
        # The same sentence arrives from several passages, because
        # neighbouring chunks overlap by design and a slide deck repeats
        # itself. Quote it once and cite every passage it came from, rather
        # than printing it twice as if two documents agreed.
        merged: dict[str, tuple[float, str, list[str]]] = {}
        for overlap, sentence, marker in scored:
            key = " ".join(re.findall(r"[a-z0-9]+", sentence.lower()))
            seen = merged.get(key)
            if seen is None:
                merged[key] = (overlap, sentence, [marker])
                continue
            markers = seen[2]
            if marker not in markers:
                markers.append(marker)
            merged[key] = (max(overlap, seen[0]), seen[1], markers)
        # Ties are broken in favour of the longer sentence. Overlap only
        # asks whether the question's words appear, so a bare title can tie
        # with the sentence that answers - and of two sentences carrying the
        # same words, the one that says more is the one worth quoting.
        chosen = sorted(merged.values(), key=lambda item: (-item[0], -len(item[1])))[: self.max_sentences]
        quoted = " ".join(f"{sentence} {''.join(markers)}" for _, sentence, markers in chosen)
        # An opening line, because without one the reply begins in the middle
        # of somebody's paragraph and reads as a paste rather than as an
        # answer. It says what the sentences are - quotations, not prose
        # written for the question - which is the one thing a reader has to
        # know to judge what follows. It claims nothing about the content,
        # and carries no question mark: a question quoted as an answer is
        # exactly the failure the sentence filter above exists to prevent.
        return f"Here is what your documents say, in their own words:\n\n{quoted}"


def build_generator(config: GenerationConfig | None = None) -> Generator:
    """Pick the first backend that is actually usable on this machine."""
    config = config or GenerationConfig()
    explicit = {"ollama": OllamaGenerator, "openai": OpenAIGenerator, "extractive": ExtractiveGenerator}
    if config.backend in explicit:
        generator = explicit[config.backend](config)
        if not generator.available():
            raise RuntimeError(f"Generation backend {config.backend!r} is not available")
        logger.info("Generation backend: %s (%s)", generator.name, generator.model_name)
        return generator

    for candidate in (OllamaGenerator(config), OpenAIGenerator(config), ExtractiveGenerator(config)):
        if candidate.available():
            logger.info("Generation backend: %s (%s)", candidate.name, candidate.model_name)
            return candidate
    return ExtractiveGenerator(config)
