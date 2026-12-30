"""Project 09 release-store, artifact-verification and cohort-routing tests."""

import json

import joblib
import pytest

from app.releases.artifacts import (
    ReleaseArtifactError,
    load_model_bundle,
    sha256_file,
)
from app.releases.runtime import ReleaseRuntime
from app.releases.store import ReleaseConflict, ReleaseStore
from app.core.config import settings
from ml.common import FEATURES


class FakePipeline:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, frame):
        return [[1 - self.probability, self.probability]]


def _write_artifact(root, version, probability, model_name="manufacturing-failure-primary"):
    target = root / model_name / f"v{version}"
    target.mkdir(parents=True, exist_ok=True)
    model_path = target / "model.joblib"
    joblib.dump(FakePipeline(probability), model_path)
    manifest = {
        "registry_model_name": model_name,
        "model_type": "random_forest",
        "version": str(version),
        "source_run_id": f"run-{version}",
        "model_file": "model.joblib",
        "artifact_sha256": sha256_file(model_path),
        "threshold": 0.15,
        "features": FEATURES,
        "metrics": {"recall": 0.82, "precision": 0.50, "pr_auc": 0.78, "f1_score": 0.62},
        "validation_status": "passed",
        "validated_at": "2026-12-29T12:00:00+00:00",
    }
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_artifact_loader_verifies_checksum_and_schema(tmp_path, monkeypatch):
    _write_artifact(tmp_path, 1, 0.7)
    monkeypatch.setattr(settings, "RELEASE_ARTIFACT_ROOT", str(tmp_path))

    bundle = load_model_bundle("manufacturing-failure-primary", "1")
    assert bundle.version == "1"
    assert bundle.model_type == "random_forest"
    assert bundle.threshold == pytest.approx(0.15)
    assert bundle.pipeline.predict_proba(None)[0][1] == pytest.approx(0.7)

    model_path = (
        tmp_path / "manufacturing-failure-primary" / "v1" / "model.joblib"
    )
    model_path.write_bytes(model_path.read_bytes() + b"tamper")
    with pytest.raises(ReleaseArtifactError, match="checksum"):
        load_model_bundle("manufacturing-failure-primary", "1")


def test_release_store_lifecycle_and_post_promotion_rollback(tmp_path):
    store = ReleaseStore(tmp_path / "audit.db")
    model_name = "manufacturing-failure-primary"

    initialized = store.initialize(model_name, "1", "operator-a")
    assert initialized["status"] == "stable"
    assert initialized["stable_version"] == "1"

    canary = store.start_canary(
        model_name, "2", 10, "operator-a", "candidate test"
    )
    assert canary["status"] == "canary"
    assert canary["candidate_version"] == "2"
    assert canary["traffic_percent"] == 10

    adjusted = store.set_traffic(model_name, 25, "operator-b", "increase after review")
    assert adjusted["traffic_percent"] == 25

    promoted = store.promote(model_name, "operator-b", "candidate passed")
    assert promoted["status"] == "promoted"
    assert promoted["stable_version"] == "2"
    assert promoted["previous_stable_version"] == "1"
    assert promoted["candidate_version"] is None

    rolled_back = store.rollback(model_name, "operator-c", "latency regression")
    assert rolled_back["status"] == "rolled_back"
    assert rolled_back["stable_version"] == "1"
    assert rolled_back["previous_stable_version"] is None

    actions = [event["action"] for event in store.events(model_name)]
    assert actions == [
        "rollback", "promote", "set_traffic", "start_canary", "initialize"
    ]


def test_candidate_pause_resume_and_rollback(tmp_path):
    store = ReleaseStore(tmp_path / "audit.db")
    name = "manufacturing-failure-primary"
    store.initialize(name, "1", "operator")
    store.start_canary(name, "2", 5, "operator", "test")
    paused = store.pause(name, "operator", "investigate")
    assert paused["status"] == "paused"
    assert paused["traffic_percent"] == 0

    resumed = store.resume(name, 15, "operator", "investigation cleared")
    assert resumed["status"] == "canary"
    assert resumed["traffic_percent"] == 15

    rolled_back = store.rollback(name, "operator", "candidate unhealthy")
    assert rolled_back["status"] == "rolled_back"
    assert rolled_back["stable_version"] == "1"
    assert rolled_back["candidate_version"] is None


def test_release_store_rejects_duplicate_and_invalid_transitions(tmp_path):
    store = ReleaseStore(tmp_path / "audit.db")
    name = "manufacturing-failure-primary"
    store.initialize(name, "1", "operator")

    with pytest.raises(ReleaseConflict):
        store.initialize(name, "1", "operator")

    with pytest.raises(ReleaseConflict):
        store.promote(name, "operator", "no canary")

    with pytest.raises(ReleaseConflict):
        store.start_canary(name, "1", 5, "operator", "same version")


def test_release_runtime_routes_deterministically_and_with_expected_ratio(
    tmp_path, monkeypatch
):
    model_name = "manufacturing-failure-primary"
    _write_artifact(tmp_path / "artifacts", 1, 0.2)
    _write_artifact(tmp_path / "artifacts", 2, 0.8)
    monkeypatch.setattr(
        settings, "RELEASE_ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )

    store = ReleaseStore(tmp_path / "audit.db")
    store.initialize(model_name, "1", "operator")
    store.start_canary(model_name, "2", 25, "operator", "canary")
    runtime = ReleaseRuntime(store)
    runtime.reload_all()

    first = runtime.select(model_name, "fixed-request-id")
    second = runtime.select(model_name, "fixed-request-id")
    assert first.cohort == second.cohort

    selections = [
        runtime.select(model_name, f"request-{index}").cohort
        for index in range(1000)
    ]
    candidate_count = selections.count("candidate")
    assert 180 <= candidate_count <= 320

    store.pause(model_name, "operator", "pause")
    runtime.refresh(model_name)
    paused_selection = runtime.select(model_name, "any-request")
    assert paused_selection.cohort == "stable"


def test_release_api_requires_token_and_executes_initialize(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.api import releases as release_api
    from app.core.config import settings as app_settings
    from app.main import app

    model_name = "manufacturing-failure-primary"
    artifact_root = tmp_path / "artifacts"
    _write_artifact(artifact_root, 7, 0.7)
    monkeypatch.setattr(app_settings, "RELEASE_ARTIFACT_ROOT", str(artifact_root))
    monkeypatch.setattr(app_settings, "RELEASE_CONTROL_TOKEN", "test-secret")
    monkeypatch.setattr(app_settings, "RELEASE_MODEL_NAME", model_name)

    isolated_store = ReleaseStore(tmp_path / "api-audit.db")
    isolated_runtime = ReleaseRuntime(isolated_store)
    monkeypatch.setattr(release_api, "release_store", isolated_store)
    monkeypatch.setattr(release_api, "release_runtime", isolated_runtime)

    client = TestClient(app)
    url = f"/releases/{model_name}/initialize"
    payload = {"stable_version": "7", "actor": "test-operator"}

    unauthorized = client.post(url, json=payload)
    assert unauthorized.status_code == 401

    authorized = client.post(
        url,
        json=payload,
        headers={"X-Release-Token": "test-secret"},
    )
    assert authorized.status_code == 200
    body = authorized.json()
    assert body["stable_version"] == "7"
    assert body["status"] == "stable"
    assert body["runtime_loaded"] is True


def test_release_event_table_rejects_mutation_and_deletion(tmp_path):
    import sqlite3

    store = ReleaseStore(tmp_path / "audit.db")
    name = "manufacturing-failure-primary"
    store.initialize(name, "1", "operator")

    conn = sqlite3.connect(tmp_path / "audit.db")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE release_events SET reason = 'tampered' WHERE id = 1")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM release_events WHERE id = 1")
    conn.close()


def test_request_id_cannot_be_used_to_steer_canary_routing():
    import asyncio

    from starlette.requests import Request
    from starlette.responses import Response

    from app.core.middleware import RequestTrackingMiddleware

    middleware = RequestTrackingMiddleware(app=None)
    observed = []

    async def exercise():
        for _ in range(2):
            scope = {
                "type": "http",
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/health",
                "raw_path": b"/health",
                "query_string": b"",
                "headers": [(b"x-request-id", b"operator-chosen-id")],
                "client": ("127.0.0.1", 12345),
                "server": ("127.0.0.1", 8000),
            }

            async def call_next(request):
                observed.append(
                    (
                        request.state.request_id,
                        request.state.release_routing_key,
                    )
                )
                return Response("ok")

            await middleware.dispatch(Request(scope), call_next)

    asyncio.run(exercise())
    assert observed[0][0] == observed[1][0] == "operator-chosen-id"
    assert observed[0][1] != observed[1][1]


def test_invalid_candidate_keeps_stable_release_available(tmp_path, monkeypatch):
    model_name = "manufacturing-failure-primary"
    artifact_root = tmp_path / "artifacts"
    _write_artifact(artifact_root, 1, 0.2)
    _write_artifact(artifact_root, 2, 0.8)
    monkeypatch.setattr(settings, "RELEASE_ARTIFACT_ROOT", str(artifact_root))

    store = ReleaseStore(tmp_path / "audit.db")
    store.initialize(model_name, "1", "operator")
    store.start_canary(model_name, "2", 10, "operator", "candidate test")

    candidate_path = artifact_root / model_name / "v2" / "model.joblib"
    candidate_path.write_bytes(candidate_path.read_bytes() + b"tamper")

    runtime = ReleaseRuntime(store)
    runtime.reload_all()
    state = runtime.state(model_name)
    assert state["runtime_loaded"] is True
    assert state["candidate_loaded"] is False
    assert state["effective_candidate_traffic_percent"] == 0
    assert "checksum" in state["runtime_load_error"].lower()

    selected = runtime.select(model_name, "any-request")
    assert selected.cohort == "stable"
    assert selected.selected.version == "1"


def test_api_blocks_promotion_until_candidate_has_minimum_observations(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient

    from app.api import releases as release_api
    from app.core.config import settings as app_settings
    from app.main import app

    model_name = "manufacturing-failure-primary"
    artifact_root = tmp_path / "artifacts"
    _write_artifact(artifact_root, 7, 0.2)
    _write_artifact(artifact_root, 8, 0.8)
    monkeypatch.setattr(app_settings, "RELEASE_ARTIFACT_ROOT", str(artifact_root))
    monkeypatch.setattr(app_settings, "RELEASE_CONTROL_TOKEN", "test-secret")
    monkeypatch.setattr(app_settings, "RELEASE_MODEL_NAME", model_name)
    monkeypatch.setattr(app_settings, "RELEASE_MAX_CANARY_PERCENT", 50)
    monkeypatch.setattr(app_settings, "RELEASE_MIN_CANARY_REQUESTS", 20)

    isolated_store = ReleaseStore(tmp_path / "promotion-audit.db")
    isolated_runtime = ReleaseRuntime(isolated_store)
    monkeypatch.setattr(release_api, "release_store", isolated_store)
    monkeypatch.setattr(release_api, "release_runtime", isolated_runtime)

    class FakePredictionLogger:
        count = 0

        def count_release_predictions(self, release_id, cohort):
            assert cohort == "candidate"
            return self.count

    fake_logger = FakePredictionLogger()
    monkeypatch.setattr(release_api, "prediction_logger", fake_logger)

    client = TestClient(app)
    headers = {"X-Release-Token": "test-secret"}

    stable = client.post(
        f"/releases/{model_name}/initialize",
        json={"stable_version": "7", "actor": "operator"},
        headers=headers,
    )
    assert stable.status_code == 200

    canary = client.post(
        f"/releases/{model_name}/canary",
        json={
            "candidate_version": "8",
            "traffic_percent": 5,
            "actor": "operator",
            "reason": "candidate smoke test",
        },
        headers=headers,
    )
    assert canary.status_code == 200

    blocked = client.post(
        f"/releases/{model_name}/promote",
        json={"actor": "operator", "reason": "premature"},
        headers=headers,
    )
    assert blocked.status_code == 409
    assert "20 successful candidate predictions" in blocked.json()["detail"]

    fake_logger.count = 20
    promoted = client.post(
        f"/releases/{model_name}/promote",
        json={"actor": "operator", "reason": "minimum sample collected"},
        headers=headers,
    )
    assert promoted.status_code == 200
    assert promoted.json()["stable_version"] == "8"
