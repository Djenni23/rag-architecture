"""Smoke test for the Streamlit app.

A server that starts is not proof that the page renders: Streamlit executes
the script when a client connects, so a broken widget or a bad f-string only
surfaces then. AppTest runs the script the same way and re-raises whatever it
throws.

Slower than the unit tests because it builds a real index, so it lives in its
own file:

    RAG_EMBEDDING_BACKEND=hashing python tests/test_app_smoke.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Keep the smoke test offline and fast unless asked otherwise.
os.environ.setdefault("RAG_EMBEDDING_BACKEND", "hashing")


def test_app_renders_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=600)
    app.run()

    assert not app.exception, f"app raised: {[str(e) for e in app.exception]}"
    assert any("Course Revision Assistant" in t.value for t in app.title)
    # The corpus summary and the module metrics must both be populated.
    assert app.metric, "no metrics rendered - pipeline did not build"
    chunk_metric = next(m for m in app.metric if m.label == "Chunks indexed")
    assert int(chunk_metric.value) > 10, f"only {chunk_metric.value} chunks indexed"
    assert app.selectbox, "sidebar controls missing"


def test_app_answers_a_question() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=600)
    app.run()
    app.text_input[0].set_value("Which metrics are used to evaluate retrieval?")
    app.button[0].click().run()

    assert not app.exception, f"app raised: {[str(e) for e in app.exception]}"
    assert any("Answer" in h.value for h in app.subheader), "no answer section rendered"
    assert len(app.expander) > 1, "retrieved passages were not rendered"


if __name__ == "__main__":
    failures = 0
    for name, test in sorted(
        (n, o) for n, o in globals().items() if n.startswith("test_") and callable(o)
    ):
        try:
            test()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}: {exc}")
        except Exception as exc:
            failures += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
    sys.exit(1 if failures else 0)
