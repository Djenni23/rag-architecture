"""Chunking: step 1 of the retrieval pipeline (slide 6).

"The data is broken down into manageable pieces or chunks."

Three strategies are provided because chunk size is the single most
influential design choice in a RAG system: chunks that are too large dilute
the embedding (low precision, slide 16), chunks that are too small lose the
context the LLM needs to answer.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .config import ChunkingConfig
from .loaders import Document

logger = logging.getLogger(__name__)

# Split points, from the strongest semantic boundary to the weakest.
_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_PAGE_MARKER = re.compile(r"\[(?:page|slide) (\d+)\]")


@dataclass
class Chunk:
    """One indexable unit of text."""

    text: str
    source: str
    chunk_id: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Human-readable origin, e.g. ``Masterclass.pdf p.19``."""
        name = self.metadata.get("filename", self.source)
        page = self.metadata.get("page")
        return f"{name} p.{page}" if page else str(name)


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _split_fixed(text: str, size: int, overlap: int) -> list[str]:
    """Fixed-width windows. Fast, but cuts through the middle of sentences."""
    if size <= overlap:
        raise ValueError("chunk_size must be greater than chunk_overlap")
    step = size - overlap
    return [text[i : i + size] for i in range(0, len(text), step)]


def _split_sentences(text: str, size: int, overlap: int) -> list[str]:
    """Pack whole sentences until the size budget is reached."""
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sentence in sentences:
        if length + len(sentence) > size and current:
            chunks.append(" ".join(current))
            # Carry the tail over, so a fact split across the boundary survives.
            carried: list[str] = []
            carried_len = 0
            for previous in reversed(current):
                if carried_len + len(previous) > overlap:
                    break
                carried.insert(0, previous)
                carried_len += len(previous)
            current, length = carried, carried_len
        current.append(sentence)
        length += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_recursive(text: str, size: int, overlap: int, separators: list[str] | None = None) -> list[str]:
    """Split on the strongest available boundary, recursing when still too long.

    This keeps paragraphs intact whenever possible and only falls back to
    harsher cuts for oversized blocks.
    """
    if len(text) <= size:
        return [text]
    separators = separators if separators is not None else _SEPARATORS
    for index, separator in enumerate(separators):
        if separator not in text:
            continue
        pieces = text.split(separator)
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            candidate = f"{current}{separator}{piece}" if current else piece
            if len(candidate) <= size:
                current = candidate
                continue
            if current:
                chunks.append(current)
            if len(piece) > size:
                chunks.extend(_split_recursive(piece, size, overlap, separators[index + 1 :]))
                current = ""
            else:
                current = piece
        if current:
            chunks.append(current)
        return _apply_overlap(chunks, overlap)
    return _split_fixed(text, size, overlap)


def _apply_overlap(chunks: list[str], overlap: int) -> list[str]:
    """Prefix each chunk with the tail of the previous one."""
    if overlap <= 0 or len(chunks) < 2:
        return chunks
    overlapped = [chunks[0]]
    for previous, chunk in zip(chunks, chunks[1:]):
        overlapped.append(f"{previous[-overlap:].lstrip()} {chunk}".strip())
    return overlapped


def _split_pages(text: str) -> list[tuple[int | None, str]]:
    """Split text on the page markers injected by the PDF/PPTX loaders.

    Chunking page by page keeps every citation exact: a chunk can never
    straddle two pages, so "p.19" in an answer really means page 19.
    """
    matches = list(_PAGE_MARKER.finditer(text))
    if not matches:
        return [(None, text)]
    pages: list[tuple[int | None, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        pages.append((None, preamble))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if body:
            pages.append((int(match.group(1)), body))
    return pages


def _strip_page_number(text: str, page: int | None) -> str:
    """Drop the slide's own page number, left dangling by text extraction."""
    if page is None:
        return text.strip()
    return re.sub(rf"(?:(?<=\s)|^){page}\s*$", "", text.strip()).strip()


def fingerprint(text: str) -> str:
    """Normalised signature used to detect near-duplicate chunks."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def chunk_document(document: Document, config: ChunkingConfig, start_id: int = 0) -> list[Chunk]:
    """Turn one document into chunks, page by page."""
    strategy = {
        "fixed": lambda t: _split_fixed(t, config.chunk_size, config.chunk_overlap),
        "sentence": lambda t: _split_sentences(t, config.chunk_size, config.chunk_overlap),
        "recursive": lambda t: _split_recursive(t, config.chunk_size, config.chunk_overlap),
    }.get(config.strategy)
    if strategy is None:
        raise ValueError(f"Unknown chunking strategy: {config.strategy!r}")

    chunks: list[Chunk] = []
    for page, page_text in _split_pages(_normalize(document.text)):
        page_text = _strip_page_number(page_text, page)
        for piece in strategy(page_text):
            piece = piece.strip()
            if len(piece) < config.min_chunk_size:
                continue
            metadata = dict(document.metadata)
            metadata |= {"collection": document.collection, "page": page}
            chunks.append(
                Chunk(
                    text=piece,
                    source=document.source,
                    chunk_id=start_id + len(chunks),
                    metadata=metadata,
                )
            )
    return chunks


def chunk_corpus(
    documents: list[Document], config: ChunkingConfig, deduplicate: bool = True
) -> list[Chunk]:
    """Chunk a corpus, optionally dropping duplicate chunks.

    Slide decks are built incrementally, so consecutive slides repeat almost
    verbatim (pages 6-11 and 33-41 of the course deck). Indexing all of them
    produces the "Redundancy and Repetition" failure listed on slide 16: the
    top-k fills up with copies of one passage and the LLM sees less distinct
    evidence. Dropping exact duplicates costs nothing and frees those slots.
    """
    chunks: list[Chunk] = []
    seen: dict[str, Chunk] = {}
    duplicates = 0

    for document in documents:
        for chunk in chunk_document(document, config, start_id=0):
            signature = fingerprint(chunk.text)
            if not signature:
                continue
            if deduplicate and signature in seen:
                duplicates += 1
                original = seen[signature]
                # Remember every page the passage appeared on, for citations.
                pages = original.metadata.setdefault("duplicate_pages", [])
                page = chunk.metadata.get("page")
                if page is not None and page not in pages:
                    pages.append(page)
                continue
            chunk.chunk_id = len(chunks)  # ids stay contiguous after filtering
            chunks.append(chunk)
            seen[signature] = chunk

    if duplicates:
        logger.info("Dropped %d duplicate chunks, kept %d", duplicates, len(chunks))
    return chunks
