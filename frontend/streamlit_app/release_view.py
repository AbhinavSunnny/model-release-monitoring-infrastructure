"""Project 09 release operations and audit screen."""

import os

import pandas as pd
import streamlit as st

from api_client import (
    ApiError,
    get_release,
    get_release_events,
    release_action,
)
from theme import badge, kpi_card, section


MODEL_NAME = os.environ.get(
    "MRE_RELEASE_MODEL_NAME",
    os.environ.get("RELEASE_MODEL_NAME", "manufacturing-failure-primary"),
)

try:
    MAX_CANARY_PERCENT = max(1, min(100, int(os.environ.get("RELEASE_MAX_CANARY_PERCENT", "50"))))
except ValueError:
    MAX_CANARY_PERCENT = 50


def _sync_mlflow_production_alias(version: str):
    """Sync the MLflow alias after the serving runtime has changed successfully."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from backend.app.core.config import settings

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="production",
        version=str(version),
    )


def _action_payload(actor, reason):
    return {"actor": actor.strip(), "reason": reason.strip()}


def _render_events():
    try:
        body = get_release_events(MODEL_NAME, limit=100)
    except ApiError as exc:
        st.warning(f"Release history unavailable: {exc}")
        return
    events = body.get("events", [])
    if not events:
        st.caption("No release events recorded yet.")
        return
    rows = [
        {
            "Time (UTC)": item.get("created_at"),
            "Action": item.get("action"),
            "From": item.get("from_status"),
            "To": item.get("to_status"),
            "Actor": item.get("actor"),
            "Reason": item.get("reason"),
            "Details": str(item.get("metadata") or {}),
        }
        for item in events
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_releases():
    section(
        "Model Release Monitoring",
        "Manage the stable and candidate versions of the primary Random Forest "
        "model. Project 06's XGBoost failover remains available behind this release path.",
    )

    actor = st.text_input(
        "Operator identity",
        key="release_actor",
        placeholder="e.g. abhinav.s",
        help="This identity is recorded in the release audit history.",
    )
    reason = st.text_input(
        "Change reason",
        key="release_reason",
        placeholder="Why is this release action being performed?",
    )

    try:
        state = get_release(MODEL_NAME)
    except ApiError as exc:
        message = str(exc)
        if "404" in message or "not initialized" in message.lower():
            state = None
        else:
            st.error(f"Could not read release state: {exc}")
            return

    if state is None:
        st.info(
            "No Project 09 release is initialized. First export and validate "
            "the current Project 06 primary model as a stable version."
        )
        with st.form("initialize_release"):
            stable_version = st.text_input("Stable MLflow version", placeholder="e.g. 3")
            submitted = st.form_submit_button("Initialize stable release")
        if submitted:
            if not actor.strip() or not stable_version.strip():
                st.error("Enter the operator identity and stable version.")
            else:
                try:
                    result = release_action(
                        "POST",
                        f"/releases/{MODEL_NAME}/initialize",
                        {
                            "stable_version": stable_version.strip(),
                            "actor": actor.strip(),
                        },
                    )
                    try:
                        _sync_mlflow_production_alias(result["stable_version"])
                    except Exception as alias_error:
                        st.warning(
                            "The runtime stable release is initialized, but the "
                            "MLflow production alias could not be synchronized. "
                            f"Run `python -m ml.registry.sync_release_alias`: {alias_error}"
                        )
                    else:
                        st.success(
                            f"Initialized stable version {result.get('stable_version')} "
                            "and synchronized the MLflow production alias."
                        )
                    st.rerun()
                except ApiError as exc:
                    st.error(f"Initialization failed: {exc}")
        _render_events()
        return

    status = state.get("status", "unknown")
    status_tone = (
        "success" if status in ("stable", "promoted")
        else "warning" if status in ("canary", "paused")
        else "failure" if status == "rolled_back"
        else "neutral"
    )
    badge(f"Release status: {status.upper()}", status_tone)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Stable version", str(state.get("stable_version", "—")))
    with c2:
        kpi_card("Candidate version", str(state.get("candidate_version") or "—"))
    with c3:
        kpi_card("Candidate traffic", f"{state.get('traffic_percent', 0)}%")
    with c4:
        kpi_card("Release ID", str(state.get("release_id", "—"))[:8])

    st.caption(
        f"Updated {state.get('updated_at', 'unknown')} by "
        f"{state.get('updated_by', 'unknown')}."
    )
    if state.get("runtime_load_error"):
        st.warning(
            "A release artifact could not be loaded. Stable serving is retained "
            "where available, and candidate traffic is disabled: "
            f"{state['runtime_load_error']}"
        )
    if state.get("candidate_version") and not state.get("candidate_loaded", True):
        st.warning("Candidate artifact is not loaded; do not promote this release.")

    candidate = state.get("candidate_version")
    if candidate:
        observed = int(state.get("candidate_successful_predictions", 0))
        required = int(state.get("minimum_canary_requests", 20))
        st.caption(
            f"Successful candidate observations: {observed} / {required} "
            "required before promotion."
        )
    if status in ("stable", "promoted", "rolled_back"):
        st.markdown("### Start a candidate canary")
        with st.form("start_canary"):
            candidate_version = st.text_input(
                "Validated candidate MLflow version",
                placeholder="e.g. 4",
            )
            traffic = st.slider(
                "Initial candidate traffic (%)",
                min_value=1,
                max_value=MAX_CANARY_PERCENT,
                value=min(5, MAX_CANARY_PERCENT),
                step=1,
            )
            submitted = st.form_submit_button("Start canary")
        if submitted:
            if not actor.strip() or not candidate_version.strip():
                st.error("Enter the operator identity and candidate version.")
            else:
                try:
                    result = release_action(
                        "POST",
                        f"/releases/{MODEL_NAME}/canary",
                        {
                            "candidate_version": candidate_version.strip(),
                            "traffic_percent": int(traffic),
                            **_action_payload(actor, reason or "Canary release started"),
                        },
                    )
                    st.success(
                        f"Canary started: candidate v{result.get('candidate_version')} "
                        f"receives {result.get('traffic_percent')}% of routed requests."
                    )
                    st.rerun()
                except ApiError as exc:
                    st.error(f"Could not start canary: {exc}")

    if status == "canary":
        st.markdown("### Canary controls")
        left, right = st.columns(2)
        with left:
            new_traffic = st.slider(
                "Candidate traffic (%)",
                min_value=1,
                max_value=MAX_CANARY_PERCENT,
                value=max(1, min(MAX_CANARY_PERCENT, int(state.get("traffic_percent", 5)))),
                step=1,
                key="canary_traffic_slider",
            )
            if st.button("Update traffic", use_container_width=True):
                if not actor.strip():
                    st.error("Enter the operator identity.")
                else:
                    try:
                        release_action(
                            "PATCH",
                            f"/releases/{MODEL_NAME}/traffic",
                            {
                                "traffic_percent": int(new_traffic),
                                **_action_payload(actor, reason or "Canary traffic adjusted"),
                            },
                        )
                        st.success("Canary traffic updated.")
                        st.rerun()
                    except ApiError as exc:
                        st.error(f"Traffic update failed: {exc}")
        with right:
            if st.button("Pause canary", use_container_width=True):
                if not actor.strip():
                    st.error("Enter the operator identity.")
                else:
                    try:
                        release_action(
                            "POST",
                            f"/releases/{MODEL_NAME}/pause",
                            _action_payload(actor, reason or "Canary paused by operator"),
                        )
                        st.success("Canary paused; all traffic returns to stable.")
                        st.rerun()
                    except ApiError as exc:
                        st.error(f"Pause failed: {exc}")

        st.warning(
            "Review Prometheus/Grafana stable-versus-candidate request rate, "
            "latency and error metrics before promoting."
        )

    if status == "paused" and candidate:
        with st.form("resume_canary"):
            resume_traffic = st.slider(
                "Resume candidate traffic (%)",
                min_value=1,
                max_value=MAX_CANARY_PERCENT,
                value=min(5, MAX_CANARY_PERCENT),
            )
            resume = st.form_submit_button(
                "Resume canary",
                # Resume is allowed before the sample gate so the operator can
                # continue collecting candidate observations. The API still
                # blocks promotion until the minimum is reached.
                disabled=not state.get("candidate_loaded", True),
            )
        if resume:
            if not actor.strip():
                st.error("Enter the operator identity.")
            else:
                try:
                    release_action(
                        "POST",
                        f"/releases/{MODEL_NAME}/resume",
                        {
                            "traffic_percent": int(resume_traffic),
                            **_action_payload(actor, reason or "Canary resumed"),
                        },
                    )
                    st.success("Canary resumed.")
                    st.rerun()
                except ApiError as exc:
                    st.error(f"Resume failed: {exc}")

    if candidate and status in ("canary", "paused"):
        st.markdown("### Candidate release actions")
        action_columns = st.columns(2) if status == "canary" else st.columns(1)
        promote_col = action_columns[0]
        rollback_col = action_columns[-1]

        if status == "canary" and promote_col.button(
            "Promote candidate to stable",
            type="primary",
            use_container_width=True,
            disabled=(
                not state.get("candidate_loaded", True)
                or int(state.get("candidate_successful_predictions", 0))
                < int(state.get("minimum_canary_requests", 20))
            ),
        ):
            if not actor.strip():
                st.error("Enter the operator identity.")
            else:
                try:
                    promoted = release_action(
                        "POST",
                        f"/releases/{MODEL_NAME}/promote",
                        _action_payload(
                            actor, reason or "Candidate promoted after canary review"
                        ),
                    )
                    try:
                        _sync_mlflow_production_alias(promoted["stable_version"])
                    except Exception as alias_error:
                        # Compensate runtime promotion if registry alias sync fails.
                        rolled_back = release_action(
                            "POST",
                            f"/releases/{MODEL_NAME}/rollback",
                            _action_payload(
                                actor,
                                "Automatic compensation: MLflow production alias sync failed",
                            ),
                        )
                        try:
                            _sync_mlflow_production_alias(
                                rolled_back["stable_version"]
                            )
                        except Exception:
                            pass
                        st.error(
                            "Runtime promotion was compensated because the MLflow "
                            f"production alias could not be synchronized: {alias_error}"
                        )
                    else:
                        st.success(
                            f"Promoted version {promoted['stable_version']} and "
                            "synchronized the MLflow production alias."
                        )
                    st.rerun()
                except ApiError as exc:
                    st.error(f"Promotion failed: {exc}")

        if rollback_col.button("Rollback candidate", use_container_width=True):
            if not actor.strip():
                st.error("Enter the operator identity.")
            else:
                try:
                    rolled_back = release_action(
                        "POST",
                        f"/releases/{MODEL_NAME}/rollback",
                        _action_payload(
                            actor, reason or "Candidate rollback requested by operator"
                        ),
                    )
                    try:
                        _sync_mlflow_production_alias(rolled_back["stable_version"])
                    except Exception as alias_error:
                        st.error(
                            "Runtime rollback succeeded but MLflow alias sync failed. "
                            f"Run the alias-sync CLI manually: {alias_error}"
                        )
                    else:
                        st.success(
                            f"Candidate removed; stable version "
                            f"{rolled_back['stable_version']} remains active."
                        )
                    st.rerun()
                except ApiError as exc:
                    st.error(f"Rollback failed: {exc}")

    if status == "promoted" and state.get("previous_stable_version"):
        st.markdown("### Post-promotion rollback")
        if st.button("Restore previous stable version", use_container_width=True):
            if not actor.strip():
                st.error("Enter the operator identity.")
            else:
                try:
                    rolled_back = release_action(
                        "POST",
                        f"/releases/{MODEL_NAME}/rollback",
                        _action_payload(
                            actor, reason or "Post-promotion rollback requested"
                        ),
                    )
                    try:
                        _sync_mlflow_production_alias(rolled_back["stable_version"])
                    except Exception as alias_error:
                        st.error(
                            "Runtime rollback succeeded but MLflow alias sync failed. "
                            f"Run alias-sync CLI manually: {alias_error}"
                        )
                    else:
                        st.success(
                            f"Restored stable version {rolled_back['stable_version']}."
                        )
                    st.rerun()
                except ApiError as exc:
                    st.error(f"Rollback failed: {exc}")

    st.markdown("### Artifact integrity")
    st.write({
        "stable_artifact_sha256": state.get("stable_artifact_sha256"),
        "candidate_artifact_sha256": state.get("candidate_artifact_sha256"),
    })
    _render_events()
