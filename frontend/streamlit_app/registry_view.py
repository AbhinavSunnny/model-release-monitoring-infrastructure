"""Model registry, governance & approvals section.

Reuses MLflow + the Phase 6 champion/challenger gate, plus the persistent
approval ledger: pending promotion requests are listed here and an operator
can approve or reject each one. Approval actions set the MLflow "production"
alias and are recorded (approver, timestamp, decision) in the audit ledger.
"""

import streamlit as st
from mlflow.tracking import MlflowClient

from backend.app.core.config import settings
from backend.app.monitoring.audit import AuditStore
from ml.common import MODEL_CANDIDATES
from ml.registry.promotion import (
    approve_promotion,
    get_champion_version,
    get_version_metrics,
    reject_promotion,
)
from ml.tracking.mlflow_config import configure_mlflow
from theme import kpi_card, section


def _connect():
    configure_mlflow()
    return MlflowClient()


def _approvals_store():
    return AuditStore(settings.AUDIT_DB_PATH)


def _render_approvals(client):
    store = _approvals_store()
    pending = store.list_promotion_requests("pending")

    st.markdown("---")
    st.markdown("**Pending promotion approvals**")
    if not pending:
        st.caption("No pending promotion requests.")
    else:
        for req in pending:
            with st.container(border=True):
                st.markdown(
                    f"**{req['model_name']}** — promote v{req['version']} "
                    f"(champion v{req['champion_version'] or 'none'})"
                )
                st.caption(f"Requested {req['requested_at']}")

                c1, c2 = st.columns(2)
                approver = c1.text_input(
                    "Approver identity",
                    key=f"approver_{req['id']}",
                    help="Record who is making this decision (required).",
                )
                reason = c2.text_input(
                    "Rejection reason (optional)",
                    key=f"reason_{req['id']}",
                )

                b1, b2 = st.columns(2)
                if b1.button("Approve", key=f"approve_{req['id']}"):
                    if not approver.strip():
                        st.error("Enter an approver identity first.")
                    else:
                        try:
                            approve_promotion(
                                client, req["id"], approver.strip(), store
                            )
                            st.success(f"Approved v{req['version']}.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Approval failed: {exc}")
                if b2.button("Reject", key=f"reject_{req['id']}"):
                    if not approver.strip():
                        st.error("Enter an approver identity first.")
                    else:
                        try:
                            reject_promotion(
                                req["id"],
                                approver.strip(),
                                reason or "rejected",
                                store,
                            )
                            st.success("Rejected.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Rejection failed: {exc}")

    history = store.list_promotion_requests()
    if history:
        st.markdown("**Promotion history**")
        rows = [
            {
                "ID": r["id"],
                "Model": r["model_name"],
                "Version": r["version"],
                "Champion": r["champion_version"],
                "Status": r["status"],
                "Approver": r["approver"],
                "Requested": r["requested_at"],
                "Decided": r["decided_at"],
            }
            for r in history
        ]
        st.dataframe(rows, width="stretch", hide_index=True)


def render_registry():
    section(
        "Model Registry & Governance",
        "Champion = the version under the 'production' alias. Challengers "
        "are promoted only through the champion/challenger gate and an "
        "explicit approval.",
    )

    try:
        client = _connect()
    except Exception as exc:
        st.error(f"Could not connect to MLflow: {exc}")
        return

    info = {}
    for model_name, model_type in MODEL_CANDIDATES.items():
        try:
            champion = get_champion_version(client, model_name)
        except Exception:
            champion = None
        try:
            versions = client.search_model_versions(f"name = '{model_name}'")
            latest = (
                max(versions, key=lambda mv: int(mv.version))
                if versions
                else None
            )
        except Exception:
            latest = None
        info[model_name] = {
            "type": model_type,
            "champion": champion.version if champion else None,
            "latest": latest.version if latest else None,
        }

    # Governance table.
    rows = [
        {
            "Model": model_name,
            "Type": v["type"],
            "Champion (production)": v["champion"],
            "Latest version": v["latest"],
        }
        for model_name, v in info.items()
    ]
    st.dataframe(rows, width="stretch", hide_index=True)

    st.markdown("---")

    # Champion metrics per model.
    for model_name, v in info.items():
        if v["champion"] is None:
            st.caption(f"{model_name}: no champion promoted yet.")
            continue

        try:
            metrics = get_version_metrics(client, model_name, v["champion"])
        except Exception as exc:
            st.warning(
                f"{model_name}: could not read champion metrics ({exc})."
            )
            continue

        st.markdown(f"**{model_name}** · v{v['champion']}")
        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, round(value, 4))

    _render_approvals(client)
