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
sys.path.insert(0, str(PROJECT_ROOT))

# Keep the smoke test offline and fast unless asked otherwise.
os.environ.setdefault("RAG_EMBEDDING_BACKEND", "hashing")


def test_app_renders_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=600)
    app.run()

    assert not app.exception, f"app raised: {[str(e) for e in app.exception]}"
    assert any("Ask your documents" in t.value for t in app.title)
    assert app.chat_input, "the question input did not render"
    assert app.selectbox, "sidebar controls missing"
    # Users must be able to add their own documents from the UI.
    assert app.file_uploader, "the document uploader did not render"
    # The corpus summary names how many chunks were indexed.
    assert any("chunks" in e.label for e in app.expander), "corpus summary missing"


def test_app_answers_a_question() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=600)
    app.run()
    app.chat_input[0].set_value("Which metrics are used to evaluate retrieval?").run()

    assert not app.exception, f"app raised: {[str(e) for e in app.exception]}"
    assert len(app.chat_message) >= 2, "the question and its reply were not rendered"
    assert any("Sources" in e.label for e in app.expander), "sources were not rendered"


def test_a_user_document_is_indexed_and_listed() -> None:
    """A file in the custom folder must reach the index, not just the disk.

    This is the regression guard for the cache key: when the pipeline was
    cached on the sidebar settings alone, a document added through the UI was
    silently ignored.
    """
    from streamlit.testing.v1 import AppTest

    custom_dir = PROJECT_ROOT / "data" / "raw" / "custom"
    custom_dir.mkdir(parents=True, exist_ok=True)
    marker = custom_dir / "smoke_test_document.md"
    sentinel = "Zarquon beetles migrate every fourth winter across the Kessel plains."
    marker.write_text(
        f"""# Smoke test document

{sentinel}
""",
        encoding="utf-8",
    )

    try:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=600)
        app.run()
        assert not app.exception, f"app raised: {[str(e) for e in app.exception]}"

        # The sidebar lists each document as the label of its own removal
        # popover, whose body names the file in full.
        listed = any(marker.name in m.value for m in app.markdown)
        assert listed, "the uploaded document was not listed in the sidebar"

        app.chat_input[0].set_value("When do Zarquon beetles migrate?").run()
        assert not app.exception, f"app raised: {[str(e) for e in app.exception]}"
        rendered = " ".join(
            [c.value for c in app.caption] + [m.value for m in app.markdown]
            + [t.value for t in app.text]
        )
        assert marker.name in rendered, "the new document was not retrieved as a source"
    finally:
        marker.unlink(missing_ok=True)


def test_the_privacy_and_terms_pages_render() -> None:
    """They are part of the app, so they are part of the smoke test."""
    from streamlit.testing.v1 import AppTest

    for path, heading in (
        ("app_pages/privacy.py", "Privacy"),
        ("app_pages/terms.py", "Terms of use"),
    ):
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=600)
        app.run()
        app.switch_page(path).run()
        assert not app.exception, f"{path} raised: {[str(e) for e in app.exception]}"
        assert any(heading in t.value for t in app.title), f"{path} has no heading"


def test_the_public_demo_does_not_offer_uploading() -> None:
    """A hosted instance shares one filesystem between every visitor.

    Leaving the uploader on there would publish one visitor's document to
    the next, so the deployment switch has to actually remove it.
    """
    import importlib

    from streamlit.testing.v1 import AppTest

    import deployment

    os.environ["RAG_PUBLIC_DEMO"] = "1"
    try:
        importlib.reload(deployment)
        assert deployment.PUBLIC_DEMO, "the switch did not take effect"

        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=600)
        app.run()
        assert not app.exception, f"app raised: {[str(e) for e in app.exception]}"
        assert not app.file_uploader, "the public demo still offers uploading"
        assert app.chat_input, "the public demo cannot be asked anything"
    finally:
        del os.environ["RAG_PUBLIC_DEMO"]
        importlib.reload(deployment)


def test_a_streamlit_cloud_checkout_is_read_only_without_being_told() -> None:
    """The host checks the repository out under a path no laptop uses."""
    import importlib

    import deployment

    assert not deployment._hosted(), "this checkout looks like a host"
    assert deployment._looks_like_a_host("/mount/src/rag-architecture")
    assert not deployment._looks_like_a_host("D:\advanced-ai-hw")
    importlib.reload(deployment)


def test_a_hosted_space_is_read_only_without_being_told() -> None:
    """Forgetting a variable must not be what decides this.

    If the switch were the only way in, a deployment that missed it would
    quietly let strangers write to - and delete from - a shared disk.
    """
    import importlib

    import deployment

    os.environ["SPACE_ID"] = "someone/ask-your-documents"
    try:
        importlib.reload(deployment)
        assert deployment.PUBLIC_DEMO, "a Space was treated as a private laptop"
    finally:
        del os.environ["SPACE_ID"]
        importlib.reload(deployment)
        assert not deployment.PUBLIC_DEMO, "read-only mode leaked into local use"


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
