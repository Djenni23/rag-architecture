"""Document loading: the parsing step that precedes chunking (slide 6).

Supports the document types named on slide 15 (PDF, TXT, PPTX) plus Markdown
and Word, so any file dropped into ``data/raw/`` is picked up automatically.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".docx", ".pptx"}

# Folder documentation describes the corpus; indexing it would add noise.
EXCLUDED_NAMES = {"readme.md", "readme.txt", "readme"}


@dataclass
class Document:
    """A source document before chunking."""

    text: str
    source: str  # path relative to the corpus root
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def collection(self) -> str:
        """Top-level folder the document came from (course / public / custom)."""
        parts = Path(self.source).parts
        return parts[0] if len(parts) > 1 else "root"


def _read_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            # The page marker lets us cite "slide 19" in an answer.
            pages.append(f"[page {number}]\n{text}")
    return "\n\n".join(pages), {"pages": len(reader.pages)}


def _read_text(path: Path) -> tuple[str, dict[str, Any]]:
    return path.read_text(encoding="utf-8", errors="replace"), {}


def _read_docx(path: Path) -> tuple[str, dict[str, Any]]:
    import docx  # python-docx

    document = docx.Document(str(path))
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs), {"paragraphs": len(paragraphs)}


def _read_pptx(path: Path) -> tuple[str, dict[str, Any]]:
    from pptx import Presentation

    presentation = Presentation(str(path))
    slides: list[str] = []
    for number, slide in enumerate(presentation.slides, start=1):
        lines = [
            shape.text.strip()
            for shape in slide.shapes
            if getattr(shape, "has_text_frame", False) and shape.text.strip()
        ]
        if lines:
            slides.append(f"[slide {number}]\n" + "\n".join(lines))
    return "\n\n".join(slides), {"slides": len(presentation.slides)}


_READERS = {
    ".pdf": _read_pdf,
    ".txt": _read_text,
    ".md": _read_text,
    ".markdown": _read_text,
    ".docx": _read_docx,
    ".pptx": _read_pptx,
}


def load_document(path: Path, corpus_root: Path | None = None) -> Document | None:
    """Load a single file, or return ``None`` if it cannot be parsed."""
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        logger.warning("Skipping unsupported file type: %s", path.name)
        return None
    try:
        text, metadata = reader(path)
    except Exception as exc:  # a corrupt file must not kill the whole ingest
        logger.error("Could not read %s: %s", path.name, exc)
        return None
    if not text.strip():
        logger.warning("No extractable text in %s (scanned image? needs OCR)", path.name)
        return None
    relative = path.relative_to(corpus_root) if corpus_root else Path(path.name)
    metadata |= {"filename": path.name, "suffix": path.suffix.lower(), "bytes": path.stat().st_size}
    return Document(text=text, source=relative.as_posix(), metadata=metadata)


def load_corpus(corpus_dir: Path, suffixes: Iterable[str] | None = None) -> list[Document]:
    """Recursively load every supported document under ``corpus_dir``."""
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    allowed = {s.lower() for s in (suffixes or SUPPORTED_SUFFIXES)}
    documents: list[Document] = []
    for path in sorted(corpus_dir.rglob("*")):
        if path.name.lower() in EXCLUDED_NAMES:
            continue
        if path.is_file() and path.suffix.lower() in allowed:
            document = load_document(path, corpus_root=corpus_dir)
            if document is not None:
                documents.append(document)
    logger.info("Loaded %d documents from %s", len(documents), corpus_dir)
    return documents
