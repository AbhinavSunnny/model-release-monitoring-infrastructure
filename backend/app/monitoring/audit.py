"""Append-only audit log + promotion-request ledger (stdlib SQLite).

Two tables in one database:

- ``audit_events`` is append-only: every row is a timestamped event
  (fallback, failure, recovery, approval decisions) with an optional
  request id and JSON detail. Rows are never updated or deleted.
- ``promotion_requests`` is the persistent approval gate for model
  promotion: a row is created ``pending`` and later transitions to
  ``approved`` or ``rejected`` with the approver identity and timestamp.

The store is deliberately dependency-free (stdlib ``sqlite3``) so the
serving image can read and write it without pulling in MLflow.
"""

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from backend.app.core.config import settings


_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    model_name TEXT,
    detail TEXT,
    request_id TEXT
);

CREATE TABLE IF NOT EXISTS promotion_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    version TEXT NOT NULL,
    champion_version TEXT,
    status TEXT NOT NULL,
    reason TEXT,
    approver TEXT,
    requested_at TEXT NOT NULL,
    decided_at TEXT
);
"""


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


class AuditStore:
    """Thread-safe SQLite audit ledger with a single shared connection."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._conn = None

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        return conn

    def _cursor(self):
        # Ensure the connection exists and return it; callers must hold
        # self._lock so a single connection is reused safely.
        if self._conn is None:
            self._conn = self._connect()
        return self._conn

    # --- Append-only event log ----------------------------------------

    def record_event(self, event_type, model_name=None, detail=None,
                     request_id=None):
        with self._lock:
            conn = self._cursor()
            conn.execute(
                "INSERT INTO audit_events "
                "(timestamp, event_type, model_name, detail, request_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    _now_iso(),
                    event_type,
                    model_name,
                    json.dumps(detail) if detail is not None else None,
                    request_id,
                ),
            )

    def list_events(self, limit=100):
        with self._lock:
            conn = self._cursor()
            rows = conn.execute(
                "SELECT id, timestamp, event_type, model_name, detail, "
                "request_id FROM audit_events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "timestamp": r[1],
                "event_type": r[2],
                "model_name": r[3],
                "detail": json.loads(r[4]) if r[4] else None,
                "request_id": r[5],
            }
            for r in rows
        ]

    # --- Promotion-request ledger (approval gate) ---------------------

    def create_promotion_request(self, model_name, version,
                                 champion_version=None, reason=None):
        with self._lock:
            conn = self._cursor()
            cursor = conn.execute(
                "INSERT INTO promotion_requests "
                "(model_name, version, champion_version, status, reason, "
                "approver, requested_at, decided_at) "
                "VALUES (?, ?, ?, 'pending', ?, NULL, ?, NULL)",
                (model_name, version, champion_version, reason, _now_iso()),
            )
            return cursor.lastrowid

    def decide_promotion(self, request_id, decision, approver=None,
                         reason=None):
        """Transition a request to 'approved' or 'rejected'."""
        with self._lock:
            conn = self._cursor()
            conn.execute(
                "UPDATE promotion_requests SET status = ?, approver = ?, "
                "reason = ?, decided_at = ? WHERE id = ?",
                (decision, approver, reason, _now_iso(), request_id),
            )

    def list_promotion_requests(self, status=None):
        with self._lock:
            conn = self._cursor()
            if status is None:
                rows = conn.execute(
                    "SELECT id, model_name, version, champion_version, "
                    "status, reason, approver, requested_at, decided_at "
                    "FROM promotion_requests ORDER BY id DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, model_name, version, champion_version, "
                    "status, reason, approver, requested_at, decided_at "
                    "FROM promotion_requests WHERE status = ? ORDER BY id DESC",
                    (status,),
                ).fetchall()
        return [
            {
                "id": r[0],
                "model_name": r[1],
                "version": r[2],
                "champion_version": r[3],
                "status": r[4],
                "reason": r[5],
                "approver": r[6],
                "requested_at": r[7],
                "decided_at": r[8],
            }
            for r in rows
        ]

    def get_promotion_request(self, request_id):
        with self._lock:
            conn = self._cursor()
            row = conn.execute(
                "SELECT id, model_name, version, champion_version, status, "
                "reason, approver, requested_at, decided_at "
                "FROM promotion_requests WHERE id = ?",
                (request_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "model_name": row[1],
            "version": row[2],
            "champion_version": row[3],
            "status": row[4],
            "reason": row[5],
            "approver": row[6],
            "requested_at": row[7],
            "decided_at": row[8],
        }

    # --- Health probe ---------------------------------------------------

    def health_check(self):
        """Cheap liveness probe: can we open the DB and read a table?"""
        try:
            with self._lock:
                conn = self._cursor()
                conn.execute("SELECT COUNT(*) FROM audit_events")
            return True, "ok"
        except Exception as exc:  # pragma: no cover - defensive
            return False, str(exc)


audit_store = AuditStore(settings.AUDIT_DB_PATH)
