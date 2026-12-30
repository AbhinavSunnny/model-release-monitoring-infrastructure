"""Thin HTTP client for the MRE serving API, Prometheus text parsing, and
optional Prometheus time-series queries."""

import os
import time

import requests
from prometheus_client.parser import text_string_to_metric_families


API_BASE_URL = os.environ.get("MRE_API_URL", "http://localhost:8001")
PROMETHEUS_URL = os.environ.get("MRE_PROMETHEUS_URL", "http://localhost:9092")


class ApiError(Exception):
    """Raised when the API is unreachable or returns an error status."""


def _request(method, path, payload=None, timeout=5, raise_on_error=True, headers=None):
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.request(method, url, json=payload, headers=headers, timeout=timeout)
        if raise_on_error:
            resp.raise_for_status()
        return resp
    except requests.RequestException as exc:
        raise ApiError(f"{method} {path}: {exc}") from exc


def health():
    """GET /health -> {status, service}."""
    return _request("GET", "/health").json()


def ready():
    """GET /ready -> (body, status_code); 503 when not ready."""
    resp = _request("GET", "/ready", raise_on_error=False)
    return resp.json(), resp.status_code


def predict(payload):
    """POST /predict -> PredictionResponse dict."""
    return _request("POST", "/predict", payload=payload, timeout=10).json()


def metrics():
    """GET /metrics -> {metric_name: [(sample_name, labels, value), ...]}."""
    resp = _request("GET", "/metrics")
    out = {}
    for family in text_string_to_metric_families(resp.text):
        out[family.name] = [
            (sample.name, sample.labels, sample.value)
            for sample in family.samples
        ]
    return out


def counter_sum(m, name):
    """Sum a Counter family by its total samples.

    The Prometheus text parser strips the mandatory ``_total`` suffix from a
    counter's TYPE line, so the family is keyed without it (e.g. the metric
    ``mre_predictions_total`` is exposed under the family ``mre_predictions``,
    with each sample named ``mre_predictions_total``). Accept either form and
    sum every sample in the family (``_created`` samples live in a separate
    family, so none need filtering here).
    """
    key = name if name in m else name.removesuffix("_total")
    return int(sum(v for _, _, v in m.get(key, [])))


def gauge_map(m, name, label="model_name"):
    """Return {label_value: value} for a Gauge family."""
    return {
        labels.get(label, "?"): v
        for n, labels, v in m.get(name, [])
        if not n.endswith("_created")
    }


def histogram_stats(m, name, label="model_name"):
    """Return {label_value: {"count": int, "sum": float, "avg": float}}."""
    out = {}
    for sname, labels, v in m.get(name, []):
        key = labels.get(label, "?")
        if sname.endswith("_count"):
            out.setdefault(key, {})["count"] = int(v)
        elif sname.endswith("_sum"):
            out.setdefault(key, {})["sum"] = float(v)
    for key, stats in out.items():
        count = stats.get("count", 0)
        stats["avg"] = (stats.get("sum", 0.0) / count) if count else 0.0
    return out


def prometheus_query_range(query, minutes=60, step="60s"):
    """Prometheus /api/v1/query_range -> [(metric_labels, [(ts, value), ...])]."""
    end = time.time()
    start = end - minutes * 60
    try:
        resp = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query_range",
            params={"query": query, "start": start, "end": end, "step": step},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        raise ApiError(f"Prometheus query failed: {exc}") from exc

    if data.get("status") != "success":
        raise ApiError(f"Prometheus query error: {data.get('error')}")

    return [
        (result["metric"], [(float(ts), float(val)) for ts, val in result["values"]])
        for result in data["data"]["result"]
    ]


# Project 09 release-control API helpers.
RELEASE_CONTROL_TOKEN = (
    os.environ.get("MRE_RELEASE_CONTROL_TOKEN")
    or os.environ.get("RELEASE_CONTROL_TOKEN", "")
)


def get_release(model_name):
    """GET one model release state."""
    return _request("GET", f"/releases/{model_name}", timeout=10).json()


def get_releases():
    """GET all configured release states."""
    return _request("GET", "/releases", timeout=10).json()


def get_release_events(model_name, limit=100):
    """GET append-only release event history."""
    return _request(
        "GET", f"/releases/{model_name}/events?limit={int(limit)}", timeout=10
    ).json()


def release_action(method, path, payload):
    """Execute a protected release mutation."""
    if not RELEASE_CONTROL_TOKEN:
        raise ApiError(
            "Release controls are disabled in this dashboard process. "
            "Set MRE_RELEASE_CONTROL_TOKEN to the same value as the API's "
            "RELEASE_CONTROL_TOKEN."
        )
    return _request(
        method,
        path,
        payload=payload,
        timeout=20,
        headers={"X-Release-Token": RELEASE_CONTROL_TOKEN},
    ).json()
