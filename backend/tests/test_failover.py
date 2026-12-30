"""Deterministic fault-injection tests for runtime failover and recovery.

These tests fault the primary/backup models in-process (via fake model
objects) and never touch the running Docker deployment or the real model
artifacts. The audit store is redirected to a per-test temp database.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.monitoring.audit import AuditStore
from app.services import model_service


client = TestClient(app)

VALID_PAYLOAD = {
    "type": "M",
    "air_temperature": 300.0,
    "process_temperature": 310.0,
    "rotational_speed": 1500.0,
    "torque": 40.0,
    "tool_wear": 10.0,
}


class _Model:
    """Controllable model: either predicts or raises."""

    def __init__(self, proba=0.8, fail=False):
        self._proba = proba
        self.fail = fail

    def predict_proba(self, X):
        if self.fail:
            raise RuntimeError("injected inference failure")
        return [[1.0 - self._proba, self._proba]]


@pytest.fixture(autouse=True)
def audit(monkeypatch, tmp_path):
    """Isolate the audit store and reset the model manager per test."""
    store = AuditStore(str(tmp_path / "audit.db"))
    monkeypatch.setattr(model_service, "audit_store", store)
    mm = model_service.model_manager
    mm.primary = mm.backup = mm.active = None
    mm._primary_healthy = True
    mm._primary_fail_until = 0.0
    yield store
    mm.primary = mm.backup = mm.active = None
    mm._primary_healthy = True
    mm._primary_fail_until = 0.0


def _set(primary=None, backup=None):
    mm = model_service.model_manager
    mm.primary = primary
    mm.backup = backup
    mm.active = primary or backup
    mm._primary_healthy = primary is not None
    mm._primary_fail_until = 0.0


def test_primary_failure_falls_back_to_backup(audit):
    _set(
        primary=(_Model(fail=True), "random_forest", 0.15),
        backup=(_Model(fail=False), "xgboost", 0.30),
    )

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "xgboost"
    assert body["fallback"] is True

    events = audit.list_events()
    assert any(e["event_type"] == "fallback" for e in events)


def test_both_models_fail_returns_503(audit):
    _set(
        primary=(_Model(fail=True), "random_forest", 0.15),
        backup=(_Model(fail=True), "xgboost", 0.30),
    )

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 503
    types = {e["event_type"] for e in audit.list_events()}
    assert "fallback" in types
    assert "failure" in types


def test_primary_recovers_and_fails_back(audit):
    mm = model_service.model_manager
    _set(
        primary=(_Model(fail=True), "random_forest", 0.15),
        backup=(_Model(fail=False), "xgboost", 0.30),
    )

    first = client.post("/predict", json=VALID_PAYLOAD).json()
    assert first["fallback"] is True
    assert first["model_name"] == "xgboost"

    # Repair the primary and simulate the cooldown elapsing.
    mm.primary = (_Model(fail=False), "random_forest", 0.15)
    mm._primary_fail_until = 0.0

    second = client.post("/predict", json=VALID_PAYLOAD).json()
    assert second["fallback"] is False
    assert second["model_name"] == "random_forest"

    assert any(e["event_type"] == "recovery" for e in audit.list_events())


def test_invalid_input_does_not_trigger_fallback(audit):
    _set(
        primary=(_Model(fail=True), "random_forest", 0.15),
        backup=(_Model(fail=False), "xgboost", 0.30),
    )

    response = client.post("/predict", json={**VALID_PAYLOAD, "type": "X"})

    # Rejected at validation, before any model is invoked.
    assert response.status_code == 422
    assert audit.list_events() == []


def test_no_model_loaded_returns_503(audit):
    _set(primary=None, backup=None)
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 503
