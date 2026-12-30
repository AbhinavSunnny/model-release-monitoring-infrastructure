"""Locust load tests for the MRE serving API (/predict and /ready).

Run (install locust first: `pip install locust`, or use requirements-dev.txt):

    # interactive web UI
    locust -f locustfile.py --host http://localhost:8000

    # headless smoke: 10 users, spawn 2/s, run 60s
    locust -f locustfile.py --host http://localhost:8000 \
        --headless -u 10 -r 2 -t 60s --csv=locust_report

Scenarios:
  PredictUser   — normal traffic: valid single readings at /predict.
  FailureUser   — failure traffic: 3/4 valid + 1/4 invalid (422) requests.
  ReadinessUser — polls /ready and /health.

Interpreting results (headless logs + CSV):
  - Aggregated "Requests/s" (throughput) and "Failure %" per endpoint.
  - /predict latency percentiles (50/90/99%) vs. the readiness path.
  - FailureUser expects a ~25% failure rate from the deliberately invalid
    payloads (HTTP 422) — that is by design, not a defect. A defect shows up
    as 5xx on the *valid* traffic or on /ready.
"""

import random

from locust import HttpUser, between, task


def random_payload():
    return {
        "type": random.choice(["L", "M", "H"]),
        "air_temperature": random.uniform(295, 310),
        "process_temperature": random.uniform(305, 315),
        "rotational_speed": random.uniform(1200, 1800),
        "torque": random.uniform(30, 60),
        "tool_wear": random.uniform(0, 200),
    }


class PredictUser(HttpUser):
    """Normal traffic: valid single-reading predictions."""

    wait_time = between(0.2, 1.0)

    @task
    def predict(self):
        self.client.post("/predict", json=random_payload())


class FailureUser(HttpUser):
    """Failure traffic: valid requests mixed with invalid inputs (422)."""

    wait_time = between(0.5, 1.5)

    @task(3)
    def valid(self):
        self.client.post("/predict", json=random_payload())

    @task(1)
    def invalid(self):
        payload = random_payload()
        payload["type"] = "X"  # invalid machine type -> 422
        self.client.post("/predict", json=payload)


class ReadinessUser(HttpUser):
    """Exercise the health/readiness path."""

    wait_time = between(0.5, 2.0)

    @task(2)
    def ready(self):
        self.client.get("/ready")

    @task(1)
    def health(self):
        self.client.get("/health")
