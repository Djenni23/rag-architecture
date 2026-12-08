"""Privacy page.

Every claim here is checkable against the source in this repository. Nothing
on this page is boilerplate: where a statement depends on configuration, the
file that sets it is named.
"""
import streamlit as st

st.title("Privacy")
st.caption("Last reviewed 8 December 2026")

st.markdown(
    """
This application runs on the computer that started it. It has no account, no
sign-in and no server of its own.

### Your documents stay on this machine

A document added through the sidebar is written to the folder
`data/raw/custom/` on this computer. It is read, split into passages and
turned into numbers (embeddings) in memory. Nothing is uploaded, copied to a
service, or sent to a third party.

The folder is listed in `.gitignore`, so your documents are not committed to
version control and are not published if the repository is pushed to GitHub.

### What leaves the machine, and what does not

| What | Leaves the machine? |
|---|---|
| Your documents | **No** |
| Your questions | **No**, in the default configuration |
| The answers and the passages quoted | **No** |
| Usage statistics | **No** — disabled in `.streamlit/config.toml` |

Three exceptions, all visible in the source:

- **Fonts.** The page asks Google Fonts for the two typefaces used by the
  theme. That request comes from the browser, carries no document content,
  and happens on any page that uses a web font. Remove the `font` lines from
  `.streamlit/config.toml` to stop it.
- **Models, once.** The first run downloads the embedding and re-ranking
  models from Hugging Face, then reuses the local copy. The download sends no
  document content.
- **A language model, only if you configure one.** The answer is written by
  whichever generation backend is available. With none, the application
  quotes sentences from your own documents and nothing is sent anywhere. If
  Ollama is running it stays on this machine. If an `OPENAI_API_KEY` is set,
  the question and the retrieved passages are sent to OpenAI - that is the
  one configuration in which your document text leaves the computer, and it
  is off unless you turn it on. The active backend is named in the sidebar
  under **Models** and in the corpus summary at the top of the assistant.

### The network

The server binds to `localhost` only, so the application is not reachable
from the local network or the internet.

Streamlit sets one cookie in the browser, for cross-site request protection.
It holds no personal data. The conversation lives in the browser session and
disappears when the tab is closed; it is never written to disk.

### Deleting things

Removing a document from the sidebar deletes the file from
`data/raw/custom/` and rebuilds the index without it. Deleting the folder
`data/index/` removes any index saved by the command-line tools. There is
nothing else to delete, because there is nowhere else anything was stored.
"""
)
