"""Entry point: page configuration and navigation.

The assistant is one page among four. Evaluation reports how well retrieval
measurably works rather than how well it feels to use. Privacy and Terms
state, in plain words, what the application does with the documents it is
given and what it does not promise - claims that are checkable against the
source in this repository rather than boilerplate.

All of that is assembled in shell.py, because this is not the only file that
can start the application: the deployed app is started from
app_pages/assistant.py and has to produce the same four pages.

Run:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shell import run  # noqa: E402

run()
