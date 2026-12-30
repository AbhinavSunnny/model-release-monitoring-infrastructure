"""Governance read endpoints: promotion requests and the audit event log.

These are read-only views over the SQLite audit ledger. Approval *actions*
(setting the MLflow production alias) are performed via the CLI
(`python -m ml.registry.promotion`) or the Streamlit dashboard, both of
which run in the development environment that has MLflow installed. The
serving image stays MLflow-free.
"""

from fastapi import APIRouter, HTTPException

from app.monitoring.audit import audit_store


router = APIRouter(tags=["Governance"])


@router.get("/promotions")
def list_promotions(status: str | None = None):
    return {"promotions": audit_store.list_promotion_requests(status)}


@router.get("/promotions/{request_id}")
def get_promotion(request_id: int):
    request = audit_store.get_promotion_request(request_id)
    if request is None:
        raise HTTPException(status_code=404, detail="Promotion request not found")
    return request


@router.get("/audit/events")
def list_events(limit: int = 100):
    return {"events": audit_store.list_events(limit)}
