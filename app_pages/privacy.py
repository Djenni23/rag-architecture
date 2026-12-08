"""Privacy page.

The same code serves two very different situations - a laptop and a shared
host - and the honest answer differs between them, so the page says which
one you are looking at rather than making one claim for both.
"""
import sys
from pathlib import Path

import streamlit as st

# See the note in assistant.py: a page cannot assume the host put the
# repository root on sys.path.
_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from deployment import PUBLIC_DEMO  # noqa: E402

st.title("Privacy")
st.caption("Last reviewed 8 December 2026")

if PUBLIC_DEMO:
    st.markdown(
        """
**You are using the shared public demo.** It runs on a server that does not
belong to you, and every visitor shares it.

### Nothing of yours is stored here, because nothing can be added

Uploading is switched off on this deployment. The corpus is fixed - the
course slide deck that ships with the repository - and it is the same for
everyone. That is deliberate: one machine serves every visitor, so a
document uploaded here would sit on a disk the next visitor can read from
and delete.

### Your questions

A question you type is sent to this server, because that is where the
search runs. It is used to retrieve passages and compose the answer, and
it is not written to a database. It can appear in the host's ordinary
server logs, which belong to the hosting platform and not to this project.
**Do not type anything confidential into a public demo** - here or
anywhere else.

The conversation itself lives in your browser session. Closing the tab
ends it.

### What this deployment sends elsewhere

- **Fonts** from Google, requested by your browser for the two typefaces
  in the theme. No content of yours is attached.
- **The models**, downloaded once from Hugging Face when the server starts.
- **Nothing to any language model.** No API key is configured, so answers
  are sentences quoted from the indexed documents rather than written by a
  remote model.

The hosting platform may collect its own traffic data. That is outside
this project and governed by the platform's terms.

### If you want to use your own documents

Clone the repository and run it on your own computer. The application is
then exactly what the section below describes, and nothing you add ever
leaves your machine.
"""
    )
else:
    st.markdown(
        """
**You are running this on your own computer.** It has no account, no
sign-in and no server of its own.

### Your documents stay on this machine

A document added through the sidebar is written to the folder
`data/raw/custom/` on this computer. It is read, split into passages and
turned into numbers (embeddings) in memory. Nothing is uploaded, copied to
a service, or sent to a third party.

The folder is listed in `.gitignore`, so your documents are not committed
to version control and are not published if the repository is pushed to
GitHub.

### What leaves the machine, and what does not

| What | Leaves the machine? |
|---|---|
| Your documents | **No** |
| Your questions | **No**, in the default configuration |
| The answers and the passages quoted | **No** |
| Usage statistics | **No** - disabled in `.streamlit/config.toml` |

Three exceptions, all visible in the source:

- **Fonts.** The page asks Google Fonts for the two typefaces used by the
  theme. That request comes from the browser, carries no document content,
  and happens on any page that uses a web font. Remove the `font` lines
  from `.streamlit/config.toml` to stop it.
- **Models, once.** The first run downloads the embedding and re-ranking
  models from Hugging Face, then reuses the local copy. The download sends
  no document content.
- **A language model, only if you configure one.** With none, the
  application quotes sentences from your own documents and nothing is sent
  anywhere. If Ollama is running it stays on this machine. If an
  `OPENAI_API_KEY` is set, the question and the retrieved passages are sent
  to OpenAI - the one configuration in which your document text leaves the
  computer, and it is off unless you turn it on. The active backend is
  named in the sidebar under **Models**.

### The network

Started with `--server.address=localhost`, as the README instructs, the
application is not reachable from the local network or the internet.

Streamlit sets one cookie in the browser, for cross-site request
protection. It holds no personal data. The conversation lives in the
browser session and disappears when the tab is closed; it is never written
to disk.

### Deleting things

Removing a document from the sidebar deletes the file from
`data/raw/custom/` and rebuilds the index without it. Deleting the folder
`data/index/` removes any index saved by the command-line tools. There is
nothing else to delete, because there is nowhere else anything was stored.
"""
    )
