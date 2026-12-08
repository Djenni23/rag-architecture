"""Corpus file management: adding and removing the user's own documents.

Kept free of Streamlit so the rules that matter - where an uploaded file may
land, and when the index must be rebuilt - can be unit tested without a
browser or an app runtime.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from .loaders import EXCLUDED_NAMES, SUPPORTED_SUFFIXES

logger = logging.getLogger(__name__)


def fingerprint(corpus_dir: Path) -> str:
    """Hash the corpus contents, for use as part of a cache key.

    A pipeline cached on its settings alone would ignore a document the user
    just added. Size and modification time also catch an edited file whose
    name did not change, without re-reading every PDF on each rerun.
    """
    digest = hashlib.blake2b(digest_size=16)
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        return digest.hexdigest()
    for path in sorted(corpus_dir.rglob("*")):
        if path.is_file() and is_supported(path.name):
            stat = path.stat()
            relative = path.relative_to(corpus_dir).as_posix()
            digest.update(f"{relative}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def is_supported(filename: str) -> bool:
    """Whether a file belongs to the corpus.

    Mirrors the loader exactly, folder READMEs included: a file the loader
    skips must not be listed as a document the user can delete, and a file
    the user can see must be one that actually reaches the index.
    """
    name = Path(filename).name
    return name.lower() not in EXCLUDED_NAMES and Path(name).suffix.lower() in SUPPORTED_SUFFIXES


def safe_destination(filename: str, target_dir: Path) -> Path | None:
    """Resolve where an uploaded file may be written, or ``None`` if nowhere.

    Only the base name is kept: a name such as ``../../.streamlit/config.toml``
    would otherwise escape the corpus folder and overwrite a project file.
    The result is then checked to be inside ``target_dir``, which also rejects
    names that are empty or consist only of separators and dots.
    """
    name = Path(filename).name
    if not name or name in {".", ".."} or not is_supported(name):
        return None
    target_dir = Path(target_dir).resolve()
    destination = (target_dir / name).resolve()
    if destination.parent != target_dir:
        logger.warning("Rejected upload %r: resolves outside %s", filename, target_dir)
        return None
    return destination


def save_upload(filename: str, payload: bytes, target_dir: Path) -> tuple[Path | None, bool]:
    """Store one uploaded file.

    Returns the destination and whether it was written. An identical file
    already on disk is not rewritten, so a rerun does not touch the corpus
    and therefore does not change its fingerprint.
    """
    destination = safe_destination(filename, target_dir)
    if destination is None:
        return None, False
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.read_bytes() == payload:
        return destination, False
    destination.write_bytes(payload)
    return destination, True


def list_documents(directory: Path) -> list[Path]:
    """Supported documents directly inside ``directory``, sorted by name."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(
        path for path in directory.glob("*")
        if path.is_file() and is_supported(path.name)
    )


def delete_document(path: Path, allowed_root: Path) -> bool:
    """Delete a document, but only from inside ``allowed_root``.

    Two checks, because each catches a different mistake. Containment keeps a
    crafted path from reaching the course deck, the downloaded papers, or
    anything else outside the user's own folder. The corpus check keeps the
    folder's own README - which the loader skips, so it is not a document -
    from being offered for deletion and removed.
    """
    path, allowed_root = Path(path).resolve(), Path(allowed_root).resolve()
    if allowed_root not in path.parents:
        logger.warning("Refused to delete %s: outside %s", path, allowed_root)
        return False
    if not is_supported(path.name):
        logger.warning("Refused to delete %s: not a corpus document", path)
        return False
    if not path.is_file():
        return False
    path.unlink()
    return True
