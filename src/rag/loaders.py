"""Document loading: the parsing step that precedes chunking (slide 6).

Supports the document types named on slide 15 (PDF, TXT, PPTX) plus Markdown
and Word, so any file dropped into ``data/raw/`` is picked up automatically.

A file that cannot be parsed never stops the ingest, but it must not vanish
either: an unreadable document used to be reported to the log, which nobody
reads, while the app looked as if the file had been indexed. Every failure is
now recorded as a LoadFailure so the UI can say which file, and why.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".docx", ".pptx"}

# Parsers that are not part of the standard library, named per format so a
# missing one can be reported as an install instruction instead of a traceback.
PACKAGES = {".pdf": "pypdf", ".docx": "python-docx", ".pptx": "python-pptx"}

# Folder documentation describes the corpus; indexing it would add noise.
EXCLUDED_NAMES = {"readme.md", "readme.txt", "readme"}


@dataclass
class LoadFailure:
    """A document that was found but could not be turned into text."""

    filename: str
    reason: str
    hint: str = ""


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

    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[str] = []
    tables = 0
    # Walking the body in document order, instead of reading
    # ``document.paragraphs``, keeps table content. An exam paper, a syllabus
    # or a datasheet puts a good part of its facts in tables, and dropping
    # them would leave answers ungrounded while the file still looked indexed.
    for element in document.element.body.iterchildren():
        tag = str(element.tag)
        if tag.endswith("}p"):
            if text := Paragraph(element, document).text.strip():
                blocks.append(text)
        elif tag.endswith("}tbl"):
            tables += 1
            rows = [
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in Table(element, document).rows
            ]
            if kept := [row for row in rows if row.replace("|", "").strip()]:
                blocks.append("\n".join(kept))
    return "\n\n".join(blocks), {"blocks": len(blocks), "tables": tables}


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


def load_document(
    path: Path,
    corpus_root: Path | None = None,
    failures: list[LoadFailure] | None = None,
) -> Document | None:
    """Load a single file, or return ``None`` if it cannot be parsed.

    Appends a LoadFailure to ``failures`` whenever ``None`` is returned, so
    the caller can tell the user instead of quietly indexing less.
    """
    suffix = path.suffix.lower()

    def failed(reason: str, hint: str = "") -> None:
        logger.warning("Could not read %s: %s", path.name, reason)
        if failures is not None:
            failures.append(LoadFailure(path.name, reason, hint))

    reader = _READERS.get(suffix)
    if reader is None:
        failed(f"{suffix or 'this'} files are not supported")
        return None
    try:
        text, metadata = reader(path)
    except ModuleNotFoundError as exc:
        package = PACKAGES.get(suffix, exc.name or "")
        failed(f"the parser for {suffix} files is not installed",
               f"pip install {package}")
        return None
    except Exception as exc:  # a corrupt file must not kill the whole ingest
        failed(f"{type(exc).__name__}: {exc}", "the file may be corrupt or password-protected")
        return None
    if not text.strip():
        failed("it contains no text layer, only images",
               "a scan or a photographed document: it needs OCR before it can be searched")
        return None
    relative = path.relative_to(corpus_root) if corpus_root else Path(path.name)
    metadata |= {"filename": path.name, "suffix": path.suffix.lower(), "bytes": path.stat().st_size}
    return Document(text=text, source=relative.as_posix(), metadata=metadata)


def load_corpus(
    corpus_dir: Path,
    suffixes: Iterable[str] | None = None,
    failures: list[LoadFailure] | None = None,
    exclude_collections: Iterable[str] = (),
) -> list[Document]:
    """Recursively load every supported document under ``corpus_dir``.

    ``exclude_collections`` names top-level folders to skip. The evaluation
    uses it to leave out ``custom/``: the gold questions are about the
    committed corpus, and a measurement that silently depends on whatever
    the user happened to upload is not reproducible.
    """
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    allowed = {s.lower() for s in (suffixes or SUPPORTED_SUFFIXES)}
    excluded = set(exclude_collections)
    documents: list[Document] = []
    for path in sorted(corpus_dir.rglob("*")):
        if path.name.lower() in EXCLUDED_NAMES:
            continue
        if excluded and set(path.relative_to(corpus_dir).parts[:-1]) & excluded:
            continue
        if path.is_file() and path.suffix.lower() in allowed:
            document = load_document(path, corpus_root=corpus_dir, failures=failures)
            if document is not None:
                documents.append(document)
    logger.info("Loaded %d documents from %s", len(documents), corpus_dir)
    return documents
