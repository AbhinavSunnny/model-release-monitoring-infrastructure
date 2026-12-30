"""Champion/challenger promotion with an explicit human approval gate.

The champion is the version currently under the "production" alias. A
challenger is *eligible* for promotion only if it passes the absolute
validation gates AND is no worse than the champion on every gate metric
(within tolerance) AND is strictly better on at least one.

Eligibility no longer promotes automatically: ``request_promotion`` records a
``pending`` approval request in the audit ledger, and only an explicit
``approve_promotion`` call (with an approver identity) moves the "production"
alias. ``rollback_production`` re-points "production" to a known-good version.

CLI:
    python -m ml.registry.promotion request --model-name NAME --version V
    python -m ml.registry.promotion approve --request-id ID --approver NAME
    python -m ml.registry.promotion reject  --request-id ID --approver NAME --reason "..."
    python -m ml.registry.promotion list [--status pending|approved|rejected]
    python -m ml.registry.promotion rollback --model-name NAME --version V
"""

import argparse

from mlflow.tracking import MlflowClient

from ml.common import VALIDATION_THRESHOLDS
from ml.registry.register_models import set_model_alias
from ml.registry.validate_models import validate_metrics
from ml.tracking.mlflow_config import configure_mlflow

from backend.app.monitoring.audit import audit_store


def should_promote(challenger_metrics, champion_metrics, tolerance=0.0):
    """True if the challenger is safe to promote over the champion.

    With no champion (None/empty), the challenger is eligible. Otherwise it
    must not regress on any gate metric (within `tolerance`) and must
    strictly improve on at least one gate metric.
    """
    if not champion_metrics:
        return True

    improved = False
    for metric in VALIDATION_THRESHOLDS:
        challenger_value = challenger_metrics.get(metric)
        champion_value = champion_metrics.get(metric)
        if challenger_value is None or champion_value is None:
            continue
        if challenger_value < champion_value - tolerance:
            return False
        if challenger_value > champion_value + tolerance:
            improved = True

    return improved


def get_version_metrics(client, model_name, version):
    """Return the gate metrics recorded in a version's source run."""
    model_version = client.get_model_version(
        name=model_name, version=str(version)
    )
    run = client.get_run(model_version.run_id)
    return run.data.metrics


def get_champion_version(client, model_name):
    """Return the production-alias ModelVersion, or None if there is none."""
    try:
        return client.get_model_version_by_alias(model_name, "production")
    except Exception:
        return None


def evaluate_challenger(client, model_name, challenger_version):
    """Validate a challenger against the champion (no alias change).

    Returns a decision dict with ``promotion_eligible``. Promoting is a
    separate, explicit step that requires human approval.
    """
    challenger_metrics = get_version_metrics(
        client, model_name, challenger_version
    )

    champion = get_champion_version(client, model_name)
    champion_metrics = (
        get_version_metrics(client, model_name, champion.version)
        if champion is not None
        else None
    )

    checks = validate_metrics(challenger_metrics)
    passes_absolute = all(check["passed"] for check in checks.values())
    better = should_promote(challenger_metrics, champion_metrics)

    eligible = passes_absolute and better
    if not passes_absolute:
        reason = "rejected: failed absolute gates"
    elif not better:
        reason = "rejected: not better than champion"
    else:
        reason = "eligible: pending approval"

    return {
        "model_name": model_name,
        "challenger_version": str(challenger_version),
        "champion_version": (
            str(champion.version) if champion is not None else None
        ),
        "promotion_eligible": eligible,
        "reason": reason,
    }


def request_promotion(client, model_name, challenger_version, store=None):
    """Evaluate a challenger and, if eligible, file a pending approval.

    Returns the evaluation decision plus a ``request_id`` (and ``status``)
    when a pending request was created.
    """
    if store is None:
        store = audit_store

    decision = evaluate_challenger(client, model_name, challenger_version)
    if not decision["promotion_eligible"]:
        decision["request_id"] = None
        decision["status"] = "rejected"
        return decision

    request_id = store.create_promotion_request(
        model_name=model_name,
        version=decision["challenger_version"],
        champion_version=decision["champion_version"],
        reason="champion/challenger gate passed",
    )
    decision["request_id"] = request_id
    decision["status"] = "pending"
    return decision


def approve_promotion(client, request_id, approver, store=None):
    """Approve a pending promotion: set the production alias + record it."""
    if store is None:
        store = audit_store

    req = store.get_promotion_request(request_id)
    if req is None:
        raise ValueError(f"Unknown promotion request {request_id}")
    if req["status"] != "pending":
        raise ValueError(
            f"Promotion request {request_id} is already {req['status']}"
        )

    set_model_alias(client, req["model_name"], req["version"], "production")
    store.decide_promotion(request_id, "approved", approver=approver)
    store.record_event(
        "approval",
        model_name=req["model_name"],
        detail={
            "version": req["version"],
            "decision": "approved",
            "approver": approver,
        },
    )
    return {
        "request_id": request_id,
        "model_name": req["model_name"],
        "version": req["version"],
        "status": "approved",
        "approver": approver,
    }


def reject_promotion(request_id, approver, reason="", store=None):
    """Reject a pending promotion without touching the production alias."""
    if store is None:
        store = audit_store

    req = store.get_promotion_request(request_id)
    if req is None:
        raise ValueError(f"Unknown promotion request {request_id}")
    if req["status"] != "pending":
        raise ValueError(
            f"Promotion request {request_id} is already {req['status']}"
        )

    store.decide_promotion(
        request_id, "rejected", approver=approver, reason=reason
    )
    store.record_event(
        "approval",
        model_name=req["model_name"],
        detail={
            "version": req["version"],
            "decision": "rejected",
            "approver": approver,
            "reason": reason,
        },
    )
    return {
        "request_id": request_id,
        "model_name": req["model_name"],
        "version": req["version"],
        "status": "rejected",
        "approver": approver,
    }


def rollback_production(client, model_name, version):
    """Re-point the production alias to a known-good version (rollback)."""
    set_model_alias(client, model_name, str(version), "production")


def main():
    parser = argparse.ArgumentParser(
        description="Model promotion approval gate (CLI)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_req = sub.add_parser("request", help="File a pending promotion request")
    p_req.add_argument("--model-name", required=True)
    p_req.add_argument("--version", required=True)

    p_app = sub.add_parser("approve", help="Approve a pending request")
    p_app.add_argument("--request-id", type=int, required=True)
    p_app.add_argument("--approver", required=True)

    p_rej = sub.add_parser("reject", help="Reject a pending request")
    p_rej.add_argument("--request-id", type=int, required=True)
    p_rej.add_argument("--approver", required=True)
    p_rej.add_argument("--reason", default="")

    p_lst = sub.add_parser("list", help="List promotion requests")
    p_lst.add_argument("--status", default=None)

    p_rb = sub.add_parser("rollback", help="Re-point production to a version")
    p_rb.add_argument("--model-name", required=True)
    p_rb.add_argument("--version", required=True)

    args = parser.parse_args()

    if args.command == "list":
        for row in audit_store.list_promotion_requests(args.status):
            print(row)
        return

    configure_mlflow()
    client = MlflowClient()

    if args.command == "request":
        print(request_promotion(client, args.model_name, args.version))
    elif args.command == "approve":
        print(approve_promotion(client, args.request_id, args.approver))
    elif args.command == "reject":
        print(
            reject_promotion(
                args.request_id, args.approver, args.reason
            )
        )
    elif args.command == "rollback":
        rollback_production(client, args.model_name, args.version)
        print(
            f"Rolled back '{args.model_name}' production to version "
            f"{args.version}."
        )


if __name__ == "__main__":
    main()
