"""Entry point: page configuration and navigation.

The assistant is one page among three. The other two state, in plain words,
what the application does with the documents it is given and what it does
not promise - claims that are checkable against the source in this
repository rather than boilerplate.

Run:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Ask your documents",
    page_icon=":material/quick_reference_all:",
    # Centred rather than wide: this is a reading surface - questions,
    # answers and quoted passages - and full-width prose is hard to read.
    layout="centered",
)

# Three pages, so the navigation sits on top and leaves the sidebar to the
# assistant's own controls.
page = st.navigation(
    [
        st.Page(
            "app_pages/assistant.py",
            title="Assistant",
            icon=":material/forum:",
            default=True,
            help=(
                "Ask questions about your own documents. Every answer quotes "
                "the passages it was built from, with the file and page each "
                "one came from."
            ),
        ),
        st.Page(
            "app_pages/privacy.py",
            title="Privacy",
            icon=":material/lock:",
            help=(
                "Where the documents go, what leaves the machine and what "
                "does not, and how to delete everything."
            ),
        ),
        st.Page(
            "app_pages/terms.py",
            title="Terms",
            icon=":material/gavel:",
            help=(
                "What this application is, what it does not promise, and the "
                "third-party models and papers it depends on."
            ),
        ),
    ],
    position="top",
)

# Re-asserted after st.navigation: navigation sets the browser tab from the
# current page, so without this the tab reads "Assistant" or "Privacy" and
# the favicon changes as you move between them. The last call wins, so the
# tab keeps the name of the application and one icon throughout.
st.set_page_config(
    page_title="Ask your documents",
    page_icon=":material/quick_reference_all:",
)

page.run()
