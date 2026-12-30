"""Transactional SQLite store for release deployments and append-only history."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS release_deployments (
    model_name TEXT PRIMARY KEY,
    release_id TEXT NOT NULL,
    stable_version TEXT NOT NULL,
    candidate_version TEXT,
    previous_stable_version TEXT,
    traffic_percent INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    reason TEXT
);

CREATE TABLE IF NOT EXISTS release_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    release_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    action TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT,
    metadata_json TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_release_events_model_created
ON release_events(model_name, created_at DESC);

CREATE TRIGGER IF NOT EXISTS trg_release_events_no_update
BEFORE UPDATE ON release_events
BEGIN
    SELECT RAISE(ABORT, 'release_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_release_events_no_delete
BEFORE DELETE ON release_events
BEGIN
    SELECT RAISE(ABORT, 'release_events is append-only');
END;
"""


class ReleaseConflict(RuntimeError):
    """Raised when an action conflicts with the current release state."""


class ReleaseNotFound(RuntimeError):
    """Raised when no release has been initialized for a model."""


class ReleaseStore:
    """SQLite release state.

    A fresh connection is opened per operation. BEGIN IMMEDIATE serializes
    state-changing operations and guarded WHERE clauses prevent duplicate
    promotion/rollback actions from silently succeeding.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._init_lock = threading.Lock()
        self._initialized = False
        self._initialize()

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=15, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        return conn

    def _initialize(self):
        with self._init_lock:
            if self._initialized:
                return
            conn = self._connect()
            conn.close()
            self._initialized = True

    @staticmethod
    def _dict(row):
        return dict(row) if row is not None else None

    def _event(
        self, conn, *, release_id, model_name, action, from_status,
        to_status, actor, reason=None, metadata=None
    ):
        conn.execute(
            """INSERT INTO release_events
               (release_id, model_name, action, from_status, to_status,
                actor, reason, metadata_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                release_id, model_name, action, from_status, to_status,
                actor, reason,
                json.dumps(metadata, sort_keys=True) if metadata is not None else None,
                _now(),
            ),
        )

    def get(self, model_name: str):
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM release_deployments WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            return self._dict(row)
        finally:
            conn.close()

    def list_all(self):
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM release_deployments ORDER BY model_name"
            ).fetchall()
            return [self._dict(row) for row in rows]
        finally:
            conn.close()

    def initialize(self, model_name: str, stable_version: str, actor: str):
        now = _now()
        release_id = str(uuid.uuid4())
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute(
                "SELECT * FROM release_deployments WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            if current:
                raise ReleaseConflict(
                    f"{model_name} is already initialized; use release actions instead"
                )
            conn.execute(
                """INSERT INTO release_deployments
                   (model_name, release_id, stable_version, candidate_version,
                    previous_stable_version, traffic_percent, status,
                    updated_at, updated_by, reason)
                   VALUES (?, ?, ?, NULL, NULL, 0, 'stable', ?, ?, ?)""",
                (model_name, release_id, stable_version, now, actor, "Initial stable release"),
            )
            self._event(
                conn, release_id=release_id, model_name=model_name,
                action="initialize", from_status=None, to_status="stable",
                actor=actor, reason="Initial stable release",
                metadata={"stable_version": stable_version},
            )
            conn.commit()
            return self.get(model_name)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def start_canary(
        self, model_name: str, candidate_version: str,
        traffic_percent: int, actor: str, reason: str
    ):
        now = _now()
        new_release_id = str(uuid.uuid4())
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM release_deployments WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            if row is None:
                raise ReleaseNotFound(f"{model_name} is not initialized")
            current = self._dict(row)
            if current["status"] in ("canary", "paused"):
                raise ReleaseConflict("A canary release is already in progress")
            if str(candidate_version) == str(current["stable_version"]):
                raise ReleaseConflict("Candidate and stable versions must differ")

            cursor = conn.execute(
                """UPDATE release_deployments
                   SET release_id = ?, candidate_version = ?,
                       previous_stable_version = NULL, traffic_percent = ?,
                       status = 'canary', updated_at = ?, updated_by = ?, reason = ?
                   WHERE model_name = ? AND status = ?""",
                (
                    new_release_id, candidate_version, traffic_percent,
                    now, actor, reason, model_name, current["status"],
                ),
            )
            if cursor.rowcount != 1:
                raise ReleaseConflict("Release state changed concurrently")
            self._event(
                conn, release_id=new_release_id, model_name=model_name,
                action="start_canary", from_status=current["status"],
                to_status="canary", actor=actor, reason=reason,
                metadata={
                    "stable_version": current["stable_version"],
                    "candidate_version": candidate_version,
                    "traffic_percent": traffic_percent,
                },
            )
            conn.commit()
            return self.get(model_name)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def set_traffic(self, model_name: str, traffic_percent: int, actor: str, reason: str):
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM release_deployments WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            if row is None:
                raise ReleaseNotFound(f"{model_name} is not initialized")
            current = self._dict(row)
            if current["status"] != "canary" or not current["candidate_version"]:
                raise ReleaseConflict("Traffic can only be changed during an active canary")
            cursor = conn.execute(
                """UPDATE release_deployments
                   SET traffic_percent = ?, updated_at = ?, updated_by = ?, reason = ?
                   WHERE model_name = ? AND status = 'canary'""",
                (traffic_percent, _now(), actor, reason, model_name),
            )
            if cursor.rowcount != 1:
                raise ReleaseConflict("Release state changed concurrently")
            self._event(
                conn, release_id=current["release_id"], model_name=model_name,
                action="set_traffic", from_status="canary", to_status="canary",
                actor=actor, reason=reason,
                metadata={"traffic_percent": traffic_percent},
            )
            conn.commit()
            return self.get(model_name)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def pause(self, model_name: str, actor: str, reason: str):
        return self._transition_to_paused(model_name, actor, reason)

    def _transition_to_paused(self, model_name, actor, reason):
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM release_deployments WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            if row is None:
                raise ReleaseNotFound(f"{model_name} is not initialized")
            current = self._dict(row)
            if current["status"] != "canary":
                raise ReleaseConflict("Only an active canary can be paused")
            cursor = conn.execute(
                """UPDATE release_deployments
                   SET traffic_percent = 0, status = 'paused',
                       updated_at = ?, updated_by = ?, reason = ?
                   WHERE model_name = ? AND status = 'canary'""",
                (_now(), actor, reason, model_name),
            )
            if cursor.rowcount != 1:
                raise ReleaseConflict("Release state changed concurrently")
            self._event(
                conn, release_id=current["release_id"], model_name=model_name,
                action="pause", from_status="canary", to_status="paused",
                actor=actor, reason=reason,
                metadata={"candidate_version": current["candidate_version"]},
            )
            conn.commit()
            return self.get(model_name)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def resume(self, model_name: str, traffic_percent: int, actor: str, reason: str):
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM release_deployments WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            if row is None:
                raise ReleaseNotFound(f"{model_name} is not initialized")
            current = self._dict(row)
            if current["status"] != "paused" or not current["candidate_version"]:
                raise ReleaseConflict("Only a paused canary can be resumed")
            cursor = conn.execute(
                """UPDATE release_deployments
                   SET traffic_percent = ?, status = 'canary',
                       updated_at = ?, updated_by = ?, reason = ?
                   WHERE model_name = ? AND status = 'paused'""",
                (traffic_percent, _now(), actor, reason, model_name),
            )
            if cursor.rowcount != 1:
                raise ReleaseConflict("Release state changed concurrently")
            self._event(
                conn, release_id=current["release_id"], model_name=model_name,
                action="resume", from_status="paused", to_status="canary",
                actor=actor, reason=reason,
                metadata={"traffic_percent": traffic_percent},
            )
            conn.commit()
            return self.get(model_name)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def promote(self, model_name: str, actor: str, reason: str):
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM release_deployments WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            if row is None:
                raise ReleaseNotFound(f"{model_name} is not initialized")
            current = self._dict(row)
            if current["status"] != "canary" or not current["candidate_version"]:
                raise ReleaseConflict("Only an active canary can be promoted")
            if int(current["traffic_percent"]) <= 0:
                raise ReleaseConflict("Candidate must receive canary traffic before promotion")

            cursor = conn.execute(
                """UPDATE release_deployments
                   SET previous_stable_version = stable_version,
                       stable_version = candidate_version,
                       candidate_version = NULL, traffic_percent = 0,
                       status = 'promoted', updated_at = ?, updated_by = ?, reason = ?
                   WHERE model_name = ? AND status = 'canary'""",
                (_now(), actor, reason, model_name),
            )
            if cursor.rowcount != 1:
                raise ReleaseConflict("Release state changed concurrently")
            self._event(
                conn, release_id=current["release_id"], model_name=model_name,
                action="promote", from_status="canary", to_status="promoted",
                actor=actor, reason=reason,
                metadata={
                    "promoted_version": current["candidate_version"],
                    "previous_stable_version": current["stable_version"],
                },
            )
            conn.commit()
            return self.get(model_name)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def rollback(self, model_name: str, actor: str, reason: str):
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM release_deployments WHERE model_name = ?",
                (model_name,),
            ).fetchone()
            if row is None:
                raise ReleaseNotFound(f"{model_name} is not initialized")
            current = self._dict(row)
            if current["status"] in ("canary", "paused") and current["candidate_version"]:
                old_stable = current["stable_version"]
                failed_candidate = current["candidate_version"]
                cursor = conn.execute(
                    """UPDATE release_deployments
                       SET candidate_version = NULL, traffic_percent = 0,
                           status = 'rolled_back', updated_at = ?, updated_by = ?, reason = ?
                       WHERE model_name = ? AND status IN ('canary', 'paused')""",
                    (_now(), actor, reason, model_name),
                )
                if cursor.rowcount != 1:
                    raise ReleaseConflict("Release state changed concurrently")
                metadata = {
                    "rolled_back_candidate": failed_candidate,
                    "stable_version_retained": old_stable,
                }
                from_status = current["status"]
            elif current["status"] == "promoted" and current["previous_stable_version"]:
                promoted = current["stable_version"]
                restored = current["previous_stable_version"]
                cursor = conn.execute(
                    """UPDATE release_deployments
                       SET stable_version = ?, previous_stable_version = NULL,
                           traffic_percent = 0, status = 'rolled_back',
                           updated_at = ?, updated_by = ?, reason = ?
                       WHERE model_name = ? AND status = 'promoted'""",
                    (restored, _now(), actor, reason, model_name),
                )
                if cursor.rowcount != 1:
                    raise ReleaseConflict("Release state changed concurrently")
                metadata = {
                    "rolled_back_version": promoted,
                    "restored_stable_version": restored,
                }
                from_status = "promoted"
            else:
                raise ReleaseConflict("No active canary or recent promotion to roll back")

            self._event(
                conn, release_id=current["release_id"], model_name=model_name,
                action="rollback", from_status=from_status, to_status="rolled_back",
                actor=actor, reason=reason, metadata=metadata,
            )
            conn.commit()
            return self.get(model_name)
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def events(self, model_name: str, limit: int = 100):
        conn = self._connect()
        try:
            rows = conn.execute(
                """SELECT * FROM release_events WHERE model_name = ?
                   ORDER BY id DESC LIMIT ?""",
                (model_name, max(1, min(int(limit), 500))),
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["metadata"] = (
                    json.loads(item.pop("metadata_json"))
                    if item.get("metadata_json") else None
                )
                result.append(item)
            return result
        finally:
            conn.close()
