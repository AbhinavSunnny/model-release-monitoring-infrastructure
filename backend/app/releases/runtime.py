"""Thread-safe in-process cache and deterministic stable/candidate router."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass

from app.core.config import settings
from app.releases.artifacts import ReleaseModelBundle, load_model_bundle
from app.releases.metrics import (
    RELEASE_ACTIVE,
    RELEASE_CANDIDATE_TRAFFIC_PERCENT,
    RELEASE_INFERENCE_ERRORS,
    RELEASE_REQUESTS,
)
from app.releases.store import ReleaseStore


@dataclass(frozen=True)
class ReleaseSelection:
    model_name: str
    release_id: str
    status: str
    stable: ReleaseModelBundle
    candidate: ReleaseModelBundle | None
    selected: ReleaseModelBundle
    cohort: str


class ReleaseRuntime:
    """Keeps verified model artifacts in memory and routes canary requests.

    Routing uses a server-generated per-request key. Client-supplied
    correlation IDs are recorded for audit but cannot steer canary assignment.
    Metrics do not label by version or release ID, avoiding unbounded cardinality.
    """

    def __init__(self, store: ReleaseStore):
        self.store = store
        self._lock = threading.RLock()
        self._cache: dict[str, dict] = {}
        self._load_errors: dict[str, str] = {}

    def _load_state(self, model_name: str):
        state = self.store.get(model_name)
        if state is None:
            return None, None

        # Load the stable version first. If a candidate artifact is missing or
        # corrupted after a restart, stable serving must remain available.
        stable = load_model_bundle(model_name, state["stable_version"])
        candidate = None
        candidate_error = None
        if state.get("candidate_version"):
            try:
                candidate = load_model_bundle(model_name, state["candidate_version"])
            except Exception as exc:
                candidate_error = str(exc)

        return (
            {"state": state, "stable": stable, "candidate": candidate},
            candidate_error,
        )

    def reload_all(self):
        states = self.store.list_all()
        refreshed = {}
        errors = {}
        for state in states:
            model_name = state["model_name"]
            try:
                cached, load_error = self._load_state(model_name)
                if cached is not None:
                    refreshed[model_name] = cached
                if load_error:
                    errors[model_name] = load_error
            except Exception as exc:
                errors[model_name] = str(exc)
        with self._lock:
            self._cache = refreshed
            self._load_errors = errors
        for state in states:
            model_name = state["model_name"]
            loaded = model_name in refreshed
            RELEASE_ACTIVE.labels(model_name=model_name).set(1 if loaded else 0)
            candidate_loaded = bool(
                refreshed.get(model_name)
                and refreshed[model_name].get("candidate") is not None
            )
            RELEASE_CANDIDATE_TRAFFIC_PERCENT.labels(model_name=model_name).set(
                int(state["traffic_percent"])
                if loaded and candidate_loaded else 0
            )

    def refresh(self, model_name: str):
        try:
            refreshed, load_error = self._load_state(model_name)
        except Exception as exc:
            with self._lock:
                self._cache.pop(model_name, None)
                self._load_errors[model_name] = str(exc)
            RELEASE_ACTIVE.labels(model_name=model_name).set(0)
            RELEASE_CANDIDATE_TRAFFIC_PERCENT.labels(model_name=model_name).set(0)
            raise
        with self._lock:
            if load_error:
                self._load_errors[model_name] = load_error
            else:
                self._load_errors.pop(model_name, None)
            if refreshed is None:
                self._cache.pop(model_name, None)
            else:
                self._cache[model_name] = refreshed

        candidate_loaded = bool(refreshed and refreshed.get("candidate") is not None)
        RELEASE_ACTIVE.labels(model_name=model_name).set(1 if refreshed else 0)
        RELEASE_CANDIDATE_TRAFFIC_PERCENT.labels(model_name=model_name).set(
            int(refreshed["state"]["traffic_percent"])
            if refreshed and candidate_loaded else 0
        )

    def state(self, model_name: str):
        state = self.store.get(model_name)
        if state is None:
            return None
        with self._lock:
            cached = self._cache.get(model_name)
            load_error = self._load_errors.get(model_name)
        result = dict(state)
        result["runtime_loaded"] = cached is not None
        result["candidate_loaded"] = bool(cached and cached.get("candidate"))
        result["effective_candidate_traffic_percent"] = (
            int(state["traffic_percent"])
            if cached and cached.get("candidate") is not None else 0
        )
        result["runtime_load_error"] = load_error
        result["stable_artifact_sha256"] = (
            cached["stable"].artifact_sha256 if cached else None
        )
        result["candidate_artifact_sha256"] = (
            cached["candidate"].artifact_sha256 if cached and cached["candidate"] else None
        )
        return result

    def select(self, model_name: str, routing_key: str | None):
        with self._lock:
            cached = self._cache.get(model_name)

        if cached is None:
            return None

        state = cached["state"]
        stable = cached["stable"]
        candidate = cached["candidate"]
        use_candidate = False

        if state["status"] == "canary" and candidate is not None:
            percent = int(state["traffic_percent"])
            if percent > 0:
                key = routing_key or "routing-key-missing"
                bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
                use_candidate = bucket < percent

        selected = candidate if use_candidate else stable
        cohort = "candidate" if use_candidate else "stable"

        RELEASE_REQUESTS.labels(model_name=model_name, cohort=cohort).inc()

        return ReleaseSelection(
            model_name=model_name,
            release_id=state["release_id"],
            status=state["status"],
            stable=stable,
            candidate=candidate,
            selected=selected,
            cohort=cohort,
        )

    @staticmethod
    def record_inference_error(model_name: str, cohort: str):
        RELEASE_INFERENCE_ERRORS.labels(
            model_name=model_name, cohort=cohort
        ).inc()


release_store = ReleaseStore(settings.AUDIT_DB_PATH)
release_runtime = ReleaseRuntime(release_store)
