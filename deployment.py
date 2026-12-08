"""Where the application is running, and what that changes.

Kept out of the page modules because more than one page needs it, and a
page module is a script: importing one would run the whole application.
"""
from __future__ import annotations

import os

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


def _hosted() -> bool:
    """True when something other than a laptop is running this.

    Hugging Face names the Space it is serving in the environment. Reading
    it means the read-only mode cannot be lost by forgetting to set a
    variable, which is the failure that would matter: it would leave
    strangers writing to a shared disk.
    """
    return bool(os.getenv("SPACE_ID") or os.getenv("SPACE_HOST"))


# One container serves every visitor of a hosted instance, and they share
# its filesystem. Uploading there would publish your document to whoever
# opens the page next, and let them delete it. On a public deployment the
# corpus is therefore fixed and read-only; private documents are what
# running it yourself is for.
#
# The explicit switch is for hosts that announce themselves less clearly.
PUBLIC_DEMO = setting("RAG_PUBLIC_DEMO") == "1" or _hosted()
