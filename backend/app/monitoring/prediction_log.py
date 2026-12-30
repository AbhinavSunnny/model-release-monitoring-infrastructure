"""Append-only, backward-compatible SQLite prediction evidence log."""

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import settings


_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    air_temperature REAL NOT NULL,
    process_temperature REAL NOT NULL,
    rotational_speed REAL NOT NULL,
    torque REAL NOT NULL,
    tool_wear REAL NOT NULL
)
"""

_ADDED_COLUMNS = (
    ("served_model", "served_model TEXT"),
    ("fallback", "fallback INTEGER"),
    ("prediction_label", "prediction_label TEXT"),
    ("request_id", "request_id TEXT"),
    ("model_version", "model_version TEXT"),
    ("release_id", "release_id TEXT"),
    ("release_status", "release_status TEXT"),
    ("release_cohort", "release_cohort TEXT"),
    ("probability", "probability REAL"),
    ("threshold", "threshold REAL"),
    ("latency_seconds", "latency_seconds REAL"),
    ("failure_reason", "failure_reason TEXT"),
)


class PredictionLogger:
    """Thread-safe writer; old prediction rows remain valid after migration."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._conn = None

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None,
            timeout=15,
        )
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(_SCHEMA)
        self._migrate(conn)
        return conn

    @staticmethod
    def _migrate(conn):
        existing = {
            row[1] for row in conn.execute("PRAGMA table_info(predictions)")
        }
        for name, ddl in _ADDED_COLUMNS:
            if name not in existing:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {ddl}")

    def log(
        self,
        input_data,
        served_model=None,
        fallback=False,
        prediction_label=None,
        request_id=None,
        model_version=None,
        release_id=None,
        release_status=None,
        release_cohort=None,
        probability=None,
        threshold=None,
        latency_seconds=None,
        failure_reason=None,
    ):
        record = input_data.model_dump()
        values = (
            datetime.now(timezone.utc).isoformat(),
            record["type"],
            record["air_temperature"],
            record["process_temperature"],
            record["rotational_speed"],
            record["torque"],
            record["tool_wear"],
            served_model,
            int(bool(fallback)),
            prediction_label,
            request_id,
            model_version,
            release_id,
            release_status,
            release_cohort,
            probability,
            threshold,
            latency_seconds,
            failure_reason,
        )
        with self._lock:
            if self._conn is None:
                self._conn = self._connect()
            self._conn.execute(
                """
                INSERT INTO predictions (
                    timestamp, type, air_temperature, process_temperature,
                    rotational_speed, torque, tool_wear, served_model,
                    fallback, prediction_label, request_id, model_version,
                    release_id, release_status, release_cohort, probability,
                    threshold, latency_seconds, failure_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )


    def count_release_predictions(self, release_id, cohort):
        """Count successful prediction records observed for one release cohort."""
        if not release_id or not cohort:
            return 0
        with self._lock:
            if self._conn is None:
                self._conn = self._connect()
            row = self._conn.execute(
                "SELECT COUNT(*) FROM predictions "
                "WHERE release_id = ? AND release_cohort = ?",
                (release_id, cohort),
            ).fetchone()
            return int(row[0]) if row else 0



prediction_logger = PredictionLogger(settings.PREDICTION_LOG_PATH)
