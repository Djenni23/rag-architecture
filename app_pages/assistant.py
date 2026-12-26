"""The file the deployed app is started from, kept as an entry point.

Streamlit Community Cloud was pointed at this path when the app was first
deployed, and it offers no way to change a deployment's main file afterwards
- only deleting the app and deploying it again would, which would mean
handing out the URL again. So this file stays where the host expects it, and
behaves the way the host needs an entry script to behave: it configures the
page and draws the navigation, exactly as app.py does on a laptop, by
calling the same shell.

The chat interface that used to live here is now chat.py, one page among
four. It cannot stay in this file: the entry script runs on every rerun, so
whatever it draws would appear underneath Evaluation, Privacy and Terms as
well.

Run:  streamlit run app.py   - locally; this file and app.py agree.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Streamlit puts the folder of the script it launched on sys.path, which here
# is app_pages/, not the repository root. Nothing in the project would import
# without this.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shell import run  # noqa: E402

run()
