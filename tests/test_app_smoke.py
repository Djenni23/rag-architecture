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


def test_the_backend_secrets_reach_the_environment_from_any_entry_point() -> None:
    """A host can be pointed at a page, which never executes app.py.

    The key would then be absent and the app would answer extractively -
    working, quoting, and looking merely dull rather than misconfigured.
    So the copy belongs to the module every page imports, not to the entry
    point, and an environment variable still wins over a stored secret.
    """
    import deployment

    stored = {"OPENAI_API_KEY": "from-secrets", "RAG_OPENAI_MODEL": "from-secrets"}
    original_setting, original_env = deployment.setting, dict(os.environ)
    deployment.setting = lambda name: stored.get(name, "")
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ["RAG_OPENAI_MODEL"] = "set-by-the-operator"
    try:
        deployment.export_backend_settings()
        assert os.environ.get("OPENAI_API_KEY") == "from-secrets", "the secret never arrived"
        assert os.environ["RAG_OPENAI_MODEL"] == "set-by-the-operator", "a secret overrode the environment"
    finally:
        deployment.setting = original_setting
        os.environ.clear()
        os.environ.update(original_env)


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


def test_the_hosted_entry_point_shows_the_whole_app() -> None:
    """The deployed app is not started from app.py, and used to show one page.

    Community Cloud was pointed at app_pages/assistant.py and cannot be
    repointed, so that file has to work as an entry script: st.navigation and
    st.set_page_config only take effect in the script the host launched. While
    it drew the chat alone, Evaluation, Privacy and Terms were reachable on a
    laptop and nowhere else, which is the worst kind of defect to have in a
    project that is graded by a live demo.
    """
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(PROJECT_ROOT / "app_pages" / "assistant.py"), default_timeout=600
    )
    app.run()

    assert not app.exception, f"the hosted entry point raised: {[str(e) for e in app.exception]}"
    assert any("Ask your documents" in t.value for t in app.title), "the assistant is not the default page"
    assert app.chat_input, "the question input did not render"

    # Pages are addressed relative to the main script, which here is the one
    # inside app_pages/ - the host's doing, and the whole point of the test.
    for page, heading in (("evaluation.py", "Evaluation"), ("privacy.py", "Privacy")):
        app.switch_page(page).run()
        assert not app.exception, f"{page} raised: {[str(e) for e in app.exception]}"
        assert any(heading in t.value for t in app.title), f"{page} is unreachable from the hosted entry point"


def test_the_public_demo_still_offers_uploading() -> None:
    """A shared deployment takes documents too, one session at a time.

    What keeps that safe is isolation, not refusal: see
    test_one_visitors_documents_do_not_reach_anothers_index in test_rag.py.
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
        assert app.file_uploader, "the public demo cannot be given a document"
        assert app.chat_input, "the public demo cannot be asked anything"
    finally:
        del os.environ["RAG_PUBLIC_DEMO"]
        importlib.reload(deployment)


def test_a_streamlit_cloud_checkout_is_recognised_as_shared() -> None:
    """The host checks the repository out under a path no laptop uses."""
    import deployment

    assert not deployment._hosted(), "this checkout looks like a host"
    assert deployment._looks_like_a_host("/mount/src/rag-architecture")
    assert not deployment._looks_like_a_host("D:\advanced-ai-hw")


def test_a_hosted_space_is_recognised_without_being_told() -> None:
    """Forgetting a variable must not be what decides this.

    If the switch were the only way in, a deployment that missed it would
    hand every visitor the same folder to write to and delete from.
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
        assert not deployment.PUBLIC_DEMO, "shared mode leaked into local use"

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
