"""Tests for the prediction endpoint."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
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


class _FakeModel:
    """A model whose predict_proba returns a controllable failure class."""

    def __init__(self, positive_proba=0.8):
        self._proba = positive_proba

    def predict_proba(self, X):
        return [[1.0 - self._proba, self._proba]]


def _set_models(primary=None, backup=None):
    mm = model_service.model_manager
    mm.primary = primary
    mm.backup = backup
    mm.active = primary or backup
    mm._primary_healthy = primary is not None
    mm._primary_fail_until = 0.0


@pytest.fixture(autouse=True)
def _reset_state():
    yield
    mm = model_service.model_manager
    mm.primary = mm.backup = mm.active = None
    mm._primary_healthy = True
    mm._primary_fail_until = 0.0


def test_predict_failure_class():
    _set_models(primary=(_FakeModel(0.8), "random_forest", 0.15))
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["probability"] == pytest.approx(0.8)
    assert body["prediction"] == 1
    assert body["prediction_label"] == "Failure"
    assert body["model_name"] == "random_forest"
    assert body["threshold"] == 0.15
    assert body["fallback"] is False


def test_predict_normal_class():
    _set_models(primary=(_FakeModel(0.05), "xgboost", 0.30))
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 0
    assert body["prediction_label"] == "Normal"
    assert body["model_name"] == "xgboost"
    assert body["fallback"] is False


def test_predict_invalid_machine_type():
    payload = {**VALID_PAYLOAD, "type": "X"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_out_of_range_value():
    payload = {**VALID_PAYLOAD, "air_temperature": 999.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_field():
    payload = {key: value for key, value in VALID_PAYLOAD.items() if key != "torque"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_no_model_loaded():
    _set_models(primary=None, backup=None)
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 503


def test_predict_endpoint_with_loaded_model():
    # Exercises the full path (build_features -> real predict -> response)
    # to confirm the endpoint works end-to-end.
    _set_models(primary=(_FakeModel(0.8), "random_forest", 0.15))

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["probability"] == pytest.approx(0.8)
    assert body["prediction"] == 1
    assert body["prediction_label"] == "Failure"
    assert body["model_name"] == "random_forest"
    assert body["threshold"] == 0.15
    assert body["fallback"] is False
