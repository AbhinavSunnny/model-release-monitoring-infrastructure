"""Health checks for auxiliary dependencies and their recovery.

Readiness reflects serving capability (>=1 model), while unhealthy
auxiliary dependencies (MLflow store, prediction log, thresholds) surface
as ``degraded`` rather than a hard 503.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import settings
from app.monitoring.health_manager import health_manager


client = TestClient(app)


@pytest.fixture(autouse=True)
def _reset():
    health_manager.update_model_status(
        {"primary_model": "healthy", "backup_model": "healthy"}
    )
    health_manager._cache = {"checked_at": 0.0, "aux": {}}
    yield
    health_manager._cache = {"checked_at": 0.0, "aux": {}}
    health_manager.update_model_status(
        {"primary_model": "not_loaded", "backup_model": "not_loaded"}
    )


def test_ready_with_all_deps_present():
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    for dep in ("mlflow_store", "prediction_log", "thresholds"):
        assert dep in body["dependencies"]


def test_degraded_when_mlflow_store_unhealthy(monkeypatch):
    monkeypatch.setattr(
        settings, "MLFLOW_TRACKING_URI", "sqlite:////nonexistent/mlflow.db"
    )
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    assert body["degraded"] is True
    assert body["dependencies"]["mlflow_store"] == "unhealthy"


def test_degraded_when_thresholds_missing(monkeypatch):
    monkeypatch.setattr(settings, "THRESHOLDS_PATH", "/nonexistent/thresholds.json")
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    assert body["degraded"] is True
    assert body["dependencies"]["thresholds"] == "missing"


def test_prediction_log_missing_is_not_fatal(monkeypatch):
    monkeypatch.setattr(
        settings, "PREDICTION_LOG_PATH", "/nonexistent/predictions.db"
    )
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    assert body["dependencies"]["prediction_log"] == "missing"


def test_dependency_recovers(monkeypatch):
    original = settings.THRESHOLDS_PATH
    monkeypatch.setattr(settings, "THRESHOLDS_PATH", "/nonexistent/thresholds.json")
    assert client.get("/ready").json()["dependencies"]["thresholds"] == "missing"

    # Restore the real path and force a re-probe.
    monkeypatch.setattr(settings, "THRESHOLDS_PATH", original)
    health_manager._cache = {"checked_at": 0.0, "aux": {}}
    body = client.get("/ready").json()
    assert body["dependencies"]["thresholds"] == "healthy"
