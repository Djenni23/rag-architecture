"""Where the application is running, and what that changes.

Kept out of the page modules because more than one page needs it, and a
page module is a script: importing one would run the whole application.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st


def setting(name: str) -> str:
    """Read a deployment switch from secrets, falling back to the environment.

    ``st.secrets`` raises rather than returning a default when there is no
    secrets file, which is the normal case on a laptop.
    """
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return str(value if value is not None else os.getenv(name, ""))


def export_backend_settings() -> None:
    """Copy the generation backend's secrets into the environment.

    The pipeline in src/rag/ is a library and has no business importing
    Streamlit, so it is configured through the environment. On Streamlit
    Community Cloud the same values arrive as secrets instead, and this
    copies them across before any page builds a pipeline. setdefault, not
    assignment: a real environment variable set by whoever runs the app
    wins over a secret stored in a deployment.

    It lives here, and runs when this module is imported, because a host
    can be pointed at any file in the repository. A deployment whose main
    file is a page never executes app.py, and a key read only there would
    be silently absent: the app would answer extractively and look merely
    dull rather than misconfigured.
    """
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "RAG_OPENAI_MODEL", "OLLAMA_URL"):
        value = setting(name)
        if value:
            os.environ.setdefault(name, value)


export_backend_settings()


def _hosted() -> bool:
    """True when something other than a laptop is running this.

    Read-only mode must not depend on remembering to set a variable: the
    failure that matters is a public instance left writable, where one
    visitor's upload is readable and deletable by the next. So the
    environment is read directly, by two signs that cost nothing to check:

    - Hugging Face names the Space it is serving.
    - Streamlit Community Cloud checks the repository out under /mount/src,
      a path no laptop uses.

    Neither is a contract, which is why RAG_PUBLIC_DEMO still exists.
    """
    if os.getenv("SPACE_ID") or os.getenv("SPACE_HOST"):
        return True
    return _looks_like_a_host(str(Path(__file__).resolve().parent))


def _looks_like_a_host(root: str) -> bool:
    """Whether this checkout sits where a host puts one."""
    return root.startswith("/mount/src")


# One container serves every visitor of a hosted instance, and they share
# its filesystem. Uploading into the shared corpus there would publish your
# document to whoever opens the page next, and let them delete it - so on a
# hosted instance each session uploads into a folder of its own instead.
# See uploads_dir() in app_pages/assistant.py.
#
# The explicit switch is for hosts that announce themselves less clearly.
PUBLIC_DEMO = setting("RAG_PUBLIC_DEMO") == "1" or _hosted()
