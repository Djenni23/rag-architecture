"""Download the public papers behind the course deck.

The slides summarise published research; indexing the papers themselves lets
the revision assistant answer beyond the bullet points. The PDFs are fetched
from arXiv rather than committed, so the repository stays small and nobody
redistributes someone else's paper.

Run:  python scripts/download_corpus.py
      python scripts/download_corpus.py --list
"""
from __future__ import annotations

import argparse
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_DIR = PROJECT_ROOT / "data" / "raw" / "public"

# arXiv id -> (filename, why it belongs in a revision corpus for this course)
PAPERS: dict[str, tuple[str, str]] = {
    "2312.10997": (
        "rag-survey-gao-2023.pdf",
        "Survey that defines the Naive / Advanced / Modular RAG taxonomy of slides 13-21",
    ),
    "2005.11401": (
        "rag-lewis-2020.pdf",
        "The original RAG paper: retrieval-augmented generation for knowledge-intensive NLP",
    ),
    "2106.09685": (
        "lora-hu-2021.pdf",
        "LoRA: low-rank adaptation, the method of slides 33-41",
    ),
    "1908.10084": (
        "sentence-bert-reimers-2019.pdf",
        "Sentence-BERT: the bi-encoder family MiniLM-L6-v2 (slide 14) comes from",
    ),
    "2004.04906": (
        "dense-passage-retrieval-karpukhin-2020.pdf",
        "Dense Passage Retrieval: dense vs lexical retrieval, the trade-off behind hybrid search",
    ),
    "1706.03762": (
        "attention-vaswani-2017.pdf",
        "Attention Is All You Need: the encoder/decoder split discussed on slide 26",
    ),
}

# Generic client string: no personal information is sent.
USER_AGENT = "rag-coursework-corpus-fetcher/1.0"


def ssl_context() -> ssl.SSLContext:
    """TLS context with a usable CA bundle.

    A stock Python install on Windows often has no root certificates, which
    makes every HTTPS request fail with CERTIFICATE_VERIFY_FAILED. certifi
    ships Mozilla's bundle, so we point OpenSSL at it. Verification stays
    on - disabling it would make the download trivially interceptable.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download(arxiv_id: str, filename: str, directory: Path, timeout: int = 60) -> bool:
    destination = directory / filename
    if destination.exists() and destination.stat().st_size > 10_000:
        print(f"  = {filename} (already present)")
        return True

    url = f"https://arxiv.org/pdf/{arxiv_id}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=ssl_context()) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"  ! {filename}: download failed ({exc})")
        return False

    if not payload.startswith(b"%PDF"):
        print(f"  ! {filename}: server did not return a PDF ({len(payload)} bytes)")
        return False

    destination.write_bytes(payload)
    print(f"  + {filename} ({len(payload) / 1_048_576:.1f} MB)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch the public papers behind the course deck.")
    parser.add_argument("--list", action="store_true", help="show the papers without downloading")
    parser.add_argument("--dir", type=Path, default=TARGET_DIR)
    args = parser.parse_args()

    if args.list:
        for arxiv_id, (filename, reason) in PAPERS.items():
            print(f"arXiv:{arxiv_id:<12} {filename}\n    {reason}\n")
        return

    args.dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(PAPERS)} papers into {args.dir}\n")
    succeeded = 0
    for index, (arxiv_id, (filename, _reason)) in enumerate(PAPERS.items()):
        if index:
            time.sleep(1)  # be polite to arXiv
        succeeded += download(arxiv_id, filename, args.dir)

    print(f"\n{succeeded}/{len(PAPERS)} downloaded.")
    print("Next: python scripts/ingest.py")
    sys.exit(0 if succeeded else 1)


if __name__ == "__main__":
    main()
