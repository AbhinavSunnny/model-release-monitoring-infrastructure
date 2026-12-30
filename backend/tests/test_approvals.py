"""Governance read endpoints (promotions + audit events)."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api import approvals
from app.monitoring.audit import AuditStore


client = TestClient(app)


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = AuditStore(str(tmp_path / "audit.db"))
    monkeypatch.setattr(approvals, "audit_store", s)
    return s


def test_list_promotions_empty(store):
    resp = client.get("/promotions")
    assert resp.status_code == 200
    assert resp.json() == {"promotions": []}


def test_list_promotions_after_create(store):
    rid = store.create_promotion_request(
        "manufacturing-failure-primary", "3", champion_version="2"
    )
    resp = client.get("/promotions")
    body = resp.json()
    assert body["promotions"][0]["id"] == rid
    assert body["promotions"][0]["status"] == "pending"


def test_list_promotions_filter_by_status(store):
    store.create_promotion_request("manufacturing-failure-primary", "3")
    approved = store.create_promotion_request(
        "manufacturing-failure-backup", "2"
    )
    store.decide_promotion(approved, "approved", approver="alice")

    resp = client.get("/promotions", params={"status": "pending"})
    assert len(resp.json()["promotions"]) == 1

    resp = client.get("/promotions", params={"status": "approved"})
    assert len(resp.json()["promotions"]) == 1


def test_get_promotion_404(store):
    resp = client.get("/promotions/999")
    assert resp.status_code == 404


def test_audit_events_endpoint(store):
    store.record_event(
        "fallback", model_name="random_forest", detail={"error": "x"}
    )
    resp = client.get("/audit/events")
    body = resp.json()
    assert body["events"][0]["event_type"] == "fallback"
    assert body["events"][0]["model_name"] == "random_forest"
