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

SYSTEM_PROMPT = """You are a retrieval-augmented assistant.
Answer the user's question using ONLY the numbered context passages provided.

Rules:
1. Ground every claim in the passages. Do not add outside knowledge.
2. Cite the passages you used with their numbers, like [1] or [2][3].
3. If the passages do not contain the answer, say exactly: "The provided
   documents do not contain enough information to answer this question."
   Do not guess.
4. Be concise and factual."""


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
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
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
    _SENTENCE = re.compile(r"(?<=[.!?])\s+")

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
        scored: list[tuple[float, str, str]] = []
        for index, candidate in enumerate(chunks, start=1):
            for sentence in self._SENTENCE.split(candidate.chunk.text):
                sentence = sentence.strip()
                if len(sentence) < 30:
                    continue
                # A question in the source is never the answer to one, and
                # it scores highest of all: study notes, FAQs and exam
                # guides write the question out, so the document's own
                # heading matches the user's wording word for word and
                # outranks the sentence underneath that actually answers.
                if sentence.endswith("?"):
                    continue
                tokens = set(tokenize(sentence))
                overlap = len(query_terms & tokens) / len(query_terms)
                if overlap > 0:
                    scored.append((overlap, sentence, f"[{index}]"))
        if not scored:
            return "The provided documents do not contain enough information to answer this question."
        scored.sort(key=lambda item: -item[0])
        chosen = scored[: self.max_sentences]
        quoted = " ".join(f"{sentence} {marker}" for _, sentence, marker in chosen)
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
