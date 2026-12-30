"""Unit + integration tests for the dashboard API client (no new deps)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import api_client


# --- Pure Prometheus parsing helpers -------------------------------

def test_counter_sum_handles_total_suffix():
    m = {
        "mre_predictions": [
            ("mre_predictions_total", {"model_name": "rf"}, 3.0),
            ("mre_predictions_total", {"model_name": "xgb"}, 2.0),
        ]
    }
    assert api_client.counter_sum(m, "mre_predictions_total") == 5
    assert api_client.counter_sum(m, "mre_predictions") == 5


def test_gauge_map():
    m = {
        "mre_model_loaded": [
            ("mre_model_loaded", {"model_name": "random_forest"}, 1.0),
            ("mre_model_loaded", {"model_name": "xgboost"}, 0.0),
        ]
    }
    assert api_client.gauge_map(m, "mre_model_loaded") == {
        "random_forest": 1.0,
        "xgboost": 0.0,
    }


def test_histogram_stats_avg():
    m = {
        "mre_prediction_latency_seconds": [
            ("mre_prediction_latency_seconds_count", {"model_name": "rf"}, 10.0),
            ("mre_prediction_latency_seconds_sum", {"model_name": "rf"}, 2.0),
        ]
    }
    stats = api_client.histogram_stats(m, "mre_prediction_latency_seconds")
    assert stats["rf"]["count"] == 10
    assert stats["rf"]["sum"] == 2.0
    assert stats["rf"]["avg"] == pytest.approx(0.2)


# --- HTTP integration against an in-process stub server ------------

_METRICS_BODY = (
    "# HELP mre_predictions_total Predictions served.\n"
    "# TYPE mre_predictions_total counter\n"
    'mre_predictions_total{model_name="random_forest",'
    'prediction_label="Normal"} 1.0\n'
)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "healthy", "service": "mre"})
        elif self.path == "/ready":
            self._json(
                200,
                {
                    "status": "ready",
                    "degraded": False,
                    "dependencies": {"primary_model": "healthy"},
                },
            )
        elif self.path == "/metrics":
            body = _METRICS_BODY.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json(404, {})

    def do_POST(self):
        if self.path == "/predict":
            self._json(
                200,
                {
                    "probability": 0.01,
                    "prediction": 0,
                    "prediction_label": "Normal",
                    "model_name": "random_forest",
                    "threshold": 0.15,
                    "fallback": False,
                },
            )
        else:
            self._json(404, {})

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch):
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(
        api_client, "API_BASE_URL", f"http://127.0.0.1:{httpd.server_port}"
    )
    yield httpd
    httpd.shutdown()


def test_health_ready_predict_metrics_roundtrip(server):
    assert api_client.health()["status"] == "healthy"

    body, code = api_client.ready()
    assert code == 200
    assert body["status"] == "ready"

    result = api_client.predict({"type": "M"})
    assert result["prediction"] == 0
    assert result["model_name"] == "random_forest"

    m = api_client.metrics()
    assert "mre_predictions" in m
    assert api_client.counter_sum(m, "mre_predictions_total") == 1
