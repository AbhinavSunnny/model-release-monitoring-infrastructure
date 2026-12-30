"""Make the streamlit_app package importable for the frontend tests.

Append (do not prepend) so this directory's ``app.py`` never shadows the
backend ``app`` package when the backend and frontend test suites are
collected in a single pytest invocation.
"""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]

if str(APP_DIR) not in sys.path:
    sys.path.append(str(APP_DIR))
