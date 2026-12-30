"""AppTest smoke tests for the Streamlit dashboard.

Runs the real app script headlessly and asserts every section renders
without an unhandled exception. The API URL is pointed at a closed port so
requests fail fast (connection refused) and each section degrades
gracefully rather than timing out.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"

SECTIONS = [
    "Overview",
    "Predict",
    "Metrics",
    "Drift",
    "Model Registry",
    "AI Assistant",
]


@pytest.fixture(autouse=True)
def _fast_unreachable_api(monkeypatch):
    monkeypatch.setenv("MRE_API_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MRE_PROMETHEUS_URL", "http://127.0.0.1:9")


def test_app_runs_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()

    assert not at.exception, at.exception
    assert at.title[0].value == "Model Release Monitoring Infrastructure"


def test_every_section_renders():
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()

    radio = at.sidebar.radio[0]
    for section in SECTIONS:
        radio.set_value(section).run()
        assert not at.exception, f"exception in section {section}"
