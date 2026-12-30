"""AI Assistant section — conversational explanations grounded in live MRE data.

The assistant is a frontend-only feature. On each user message it gathers a
compact snapshot of the current MRE state (API health, model names/thresholds,
Prometheus metrics, drift results, MLflow registry, most recent prediction log
reading) and passes it to an OpenAI chat model as system context. It never
calls the /predict endpoint and never writes to the prediction log, so it stays
out of the prediction-serving path.

Requires OPENAI_API_KEY (and optionally OPENAI_MODEL, default gpt-4o-mini) in
the environment or the project ``.env``. Without a key the section shows a
hint and the rest of the dashboard is unaffected.
"""

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from api_client import (
    ApiError,
    counter_sum,
    gauge_map,
    health,
    histogram_stats,
    metrics,
    ready,
)
from backend.app.core.config import settings
from ml.common import EVALUATION_DIR, MODEL_CANDIDATES, VALIDATION_THRESHOLDS
from ml.drift.detect_drift import (
    MIN_SAMPLES,
    MODERATE,
    SIGNIFICANT,
    drift_report,
    load_predictions,
)
from theme import section

_REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_REPO_ROOT / ".env")

HISTORY_LIMIT = 8
DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are the MRE AI Assistant for a manufacturing predictive-maintenance "
    "system (AI4I 2020). The system serves machine-failure predictions from a "
    "random-forest primary model with an XGBoost backup. A prediction is a "
    "failure probability between 0 and 1; the model flags 'Failure' when "
    "probability >= its decision threshold, otherwise 'Normal'.\n\n"
    "You are given a JSON snapshot of the CURRENT system state. Follow these "
    "rules:\n"
    "1. Answer using ONLY the information in the snapshot.\n"
    "2. If a field is null, missing, or marked unavailable, say that data is "
    "not currently available instead of guessing.\n"
    "3. Never invent numbers, metrics, model outputs, or probabilities.\n"
    "4. Explain in plain, understandable language; define any jargon.\n"
    "5. Be concise and cite the specific values you use.\n"
    "6. For anything outside the snapshot (a live prediction for new inputs, "
    "training details, raw logs), say you don't have it and point to the "
    "dashboard section that does (Predict, Metrics, Drift, Model Registry).\n"
)


def _json_default(o):
    """Serialize numpy scalars (from pandas) to native Python types."""
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _guard(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def _severity(psi):
    if psi >= SIGNIFICANT:
        return "significant"
    if psi >= MODERATE:
        return "moderate"
    return "none"


def _serving_state():
    """Fetch health/readiness once, tolerating each failure independently."""
    out = {"health": None, "ready": None}
    try:
        health()
        out["health"] = "healthy"
    except ApiError:
        pass
    try:
        body, code = ready()
        out["ready"] = body
        out["ready_code"] = code
    except ApiError:
        pass
    return out


def _load_thresholds():
    with open(settings.THRESHOLDS_PATH) as f:
        return json.load(f)


def _metrics_snapshot(m):
    total = counter_sum(m, "mre_predictions_total")
    errors = counter_sum(m, "mre_prediction_errors_total")
    loaded = gauge_map(m, "mre_model_loaded")
    latency = histogram_stats(m, "mre_prediction_latency_seconds")
    mix = [
        {
            "model": labels.get("model_name", "?"),
            "label": labels.get("prediction_label", "?"),
            "count": int(value),
        }
        for _, labels, value in m.get("mre_predictions", [])
    ]
    return {
        "predictions_total": total,
        "prediction_errors_total": errors,
        "models_loaded": loaded,
        "avg_latency_ms": {
            k: round(v["avg"] * 1000, 2) for k, v in latency.items()
        },
        "predictions_by_model_and_label": mix,
    }


def _drift_snapshot():
    log_path = settings.PREDICTION_LOG_PATH
    ref_path = EVALUATION_DIR / "reference_stats.json"
    out = {"available": False, "min_required": MIN_SAMPLES}

    if not os.path.exists(log_path):
        out["note"] = "no prediction log yet"
        return out
    df = load_predictions(log_path, limit=1000)
    if df.empty:
        out["note"] = "prediction log is empty"
        return out

    n = len(df)
    out["sample_count"] = n
    if not os.path.exists(ref_path):
        out["note"] = "reference statistics missing"
        return out
    if n < MIN_SAMPLES:
        out["note"] = f"only {n} samples (need {MIN_SAMPLES})"
        return out

    with open(ref_path) as f:
        reference_stats = json.load(f)
    report = drift_report(df, reference_stats)

    top = sorted(report.items(), key=lambda kv: -kv[1])[:4]
    out["available"] = True
    out["top_features"] = [
        {"feature": feat, "psi": round(score, 4), "severity": _severity(score)}
        for feat, score in top
    ]
    out["significant_count"] = sum(1 for s in report.values() if s >= SIGNIFICANT)
    out["moderate_count"] = sum(
        1 for s in report.values() if MODERATE <= s < SIGNIFICANT
    )
    return out


def _registry_snapshot():
    import mlflow
    from mlflow.tracking import MlflowClient

    from ml.registry.promotion import (
        get_champion_version,
        get_version_metrics,
    )

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    out = {}
    for model_name in MODEL_CANDIDATES:
        entry = {"champion_version": None, "gate_metrics": None}
        try:
            champion = get_champion_version(client, model_name)
            if champion is not None:
                entry["champion_version"] = champion.version
                raw = get_version_metrics(client, model_name, champion.version)
                entry["gate_metrics"] = {
                    key: round(raw[key], 4)
                    for key in VALIDATION_THRESHOLDS
                    if key in raw
                }
        except Exception:
            pass
        out[model_name] = entry
    return out


def _latest_reading_snapshot():
    log_path = settings.PREDICTION_LOG_PATH
    if not os.path.exists(log_path):
        return None
    df = load_predictions(log_path, limit=1)
    if df.empty:
        return None
    row = df.iloc[0]
    return {
        "timestamp": str(row.get("timestamp")),
        "inputs": {
            "type": str(row.get("type")),
            "air_temperature": float(row.get("air_temperature")),
            "process_temperature": float(row.get("process_temperature")),
            "rotational_speed": float(row.get("rotational_speed")),
            "torque": float(row.get("torque")),
            "tool_wear": float(row.get("tool_wear")),
        },
        "note": (
            "The prediction log stores the input features, the model that "
            "served the reading, the fallback flag and the predicted label; "
            "the raw probability is not recorded."
        ),
    }


def build_context():
    """Return a compact, JSON-safe snapshot of the current MRE state."""
    state = _serving_state()
    ready_body = state.get("ready") or {}

    thresholds = _guard(_load_thresholds)
    m = _guard(metrics)

    return {
        "api": {
            "health": state.get("health"),
            "ready_status": ready_body.get("status"),
            "degraded": ready_body.get("degraded"),
            "primary_model_status": ready_body.get("dependencies", {}).get(
                "primary_model"
            ),
            "backup_model_status": ready_body.get("dependencies", {}).get(
                "backup_model"
            ),
        },
        "models": {
            "primary": {
                "name": settings.PRIMARY_MODEL_NAME,
                "threshold": (
                    thresholds[settings.PRIMARY_MODEL_NAME]["selected_threshold"]
                    if thresholds
                    else None
                ),
            },
            "backup": {
                "name": settings.BACKUP_MODEL_NAME,
                "threshold": (
                    thresholds[settings.BACKUP_MODEL_NAME]["selected_threshold"]
                    if thresholds
                    else None
                ),
            },
            "registered": MODEL_CANDIDATES,
        },
        "metrics": _metrics_snapshot(m) if m else None,
        "drift": _guard(_drift_snapshot),
        "registry": _guard(_registry_snapshot),
        "latest_reading": _guard(_latest_reading_snapshot),
    }


def _ask_openai(context_json, history):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    messages = [
        {
            "role": "system",
            "content": (
                SYSTEM_PROMPT + "\n\nCURRENT MRE STATE (JSON):\n" + context_json
            ),
        }
    ] + history

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=400,
    )
    return resp.choices[0].message.content


def render_assistant():
    section(
        "AI Assistant",
        "Ask about the MRE in plain language — health, serving metrics, drift, "
        "and the model registry, grounded in live data.",
    )

    if not os.environ.get("OPENAI_API_KEY"):
        st.warning(
            "OPENAI_API_KEY is not set. Add it to `.env` (or export it) and "
            "restart the dashboard to enable the assistant."
        )
        return

    if "mre_chat" not in st.session_state:
        st.session_state["mre_chat"] = []

    if st.button("Clear conversation"):
        st.session_state["mre_chat"] = []
        st.rerun()

    for msg in st.session_state["mre_chat"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input(
        'e.g. "Is the API healthy and are both models loaded?"'
    )
    if not prompt:
        return

    st.session_state["mre_chat"].append({"role": "user", "content": prompt})

    with st.spinner("Gathering live MRE state and answering…"):
        context = build_context()
        context_json = json.dumps(context, default=_json_default)
        history = st.session_state["mre_chat"][-HISTORY_LIMIT:]
        try:
            reply = _ask_openai(context_json, history)
        except Exception as exc:
            reply = (
                "I couldn't reach the language model right now "
                f"({exc}). Check the OPENAI_API_KEY and network, then try again."
            )

    st.session_state["mre_chat"].append({"role": "assistant", "content": reply})
    st.rerun()
