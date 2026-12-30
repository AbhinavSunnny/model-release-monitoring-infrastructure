"""Health and dependency status for readiness reporting.

Readiness means "can serve": the service is ready as long as at least one
model is loaded. Auxiliary dependencies (MLflow tracking store, prediction
log database, threshold artifact) are reported separately and contribute to
the ``degraded`` flag rather than failing readiness outright — a primary
model failure must not return 503 while the backup still serves.

Auxiliary checks are cached for a short TTL so /ready (polled by the
dashboard and load balancers) does not re-open SQLite connections on every
request.
"""

import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone

from app.core.config import settings


class HealthManager:

    def __init__(self):
        self._model_deps = {
            "primary_model": "not_loaded",
            "backup_model": "not_loaded",
        }
        self._cache = {"checked_at": 0.0, "aux": {}}
        self._lock = threading.Lock()

    def update_model_status(self, status):
        with self._lock:
            self._model_deps.update(status)

    # --- Dependency probes ---------------------------------------------

    def _check_mlflow_store(self):
        uri = settings.MLFLOW_TRACKING_URI
        if not uri.startswith("sqlite:///"):
            # Non-local backend: cannot probe cheaply; report unknown as
            # "healthy" rather than a false failure.
            return "healthy"
        db_path = uri[len("sqlite:///"):]
        if not os.path.exists(db_path):
            return "unhealthy"
        try:
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("SELECT 1 FROM runs LIMIT 1")
            finally:
                conn.close()
            return "healthy"
        except Exception:
            return "unhealthy"

    def _check_prediction_log(self):
        path = settings.PREDICTION_LOG_PATH
        if not os.path.exists(path):
            # Absent is not fatal: the log is created lazily on first write.
            return "missing"
        try:
            conn = sqlite3.connect(path)
            try:
                conn.execute("SELECT 1 FROM predictions LIMIT 1")
            finally:
                conn.close()
            return "healthy"
        except Exception:
            return "unhealthy"

    def _check_thresholds(self):
        path = settings.THRESHOLDS_PATH
        if not os.path.exists(path):
            return "missing"
        try:
            with open(path) as f:
                data = json.load(f)
            return "healthy" if data else "unhealthy"
        except Exception:
            return "unhealthy"

    def _probe_aux(self):
        return {
            "mlflow_store": self._check_mlflow_store(),
            "prediction_log": self._check_prediction_log(),
            "thresholds": self._check_thresholds(),
        }

    def _aux_status(self):
        now = time.monotonic()
        with self._lock:
            stale = now - self._cache["checked_at"] >= settings.HEALTH_CHECK_TTL_SECONDS
            if stale or not self._cache["aux"]:
                aux = self._probe_aux()
                self._cache = {"checked_at": now, "aux": aux}
            return dict(self._cache["aux"])

    def get_health_status(self):
        aux = self._aux_status()
        with self._lock:
            model_deps = dict(self._model_deps)

        healthy_models = [
            s for s in model_deps.values() if s == "healthy"
        ]
        is_ready = len(healthy_models) >= 1

        models_ok = all(s == "healthy" for s in model_deps.values())
        aux_ok = all(s == "healthy" for s in aux.values())
        is_degraded = is_ready and (not models_ok or not aux_ok)

        dependencies = dict(model_deps)
        dependencies.update(aux)

        return {
            "status": "ready" if is_ready else "not_ready",
            "degraded": is_degraded,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dependencies": dependencies,
        }


health_manager = HealthManager()
