"""Low-cardinality Prometheus metrics for model releases."""

from prometheus_client import Counter, Gauge, Histogram

RELEASE_REQUESTS = Counter(
    "mre_release_requests_total",
    "Prediction requests routed through a release, by model and cohort.",
    ["model_name", "cohort"],
)

RELEASE_INFERENCE_ERRORS = Counter(
    "mre_release_inference_errors_total",
    "Inference failures observed by release cohort.",
    ["model_name", "cohort"],
)

RELEASE_ROLLBACKS = Counter(
    "mre_release_rollbacks_total",
    "Release rollback actions completed, by model.",
    ["model_name"],
)

RELEASE_ACTIVE = Gauge(
    "mre_release_active",
    "1 when a release deployment is initialized for the model.",
    ["model_name"],
)

RELEASE_CANDIDATE_TRAFFIC_PERCENT = Gauge(
    "mre_release_candidate_traffic_percent",
    "Configured candidate traffic percentage for an active release.",
    ["model_name"],
)


RELEASE_PREDICTION_LATENCY = Histogram(
    "mre_release_prediction_latency_seconds",
    "Prediction latency by stable/candidate release cohort.",
    ["model_name", "cohort"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
