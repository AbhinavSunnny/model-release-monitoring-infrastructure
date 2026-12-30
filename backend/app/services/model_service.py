"""Version-aware inference with canary routing and existing RF/XGBoost failover.

The release runtime is optional: when no Project 09 release has been
initialized, the original Project 06 primary/backup behaviour is unchanged.
During a canary, a candidate inference error falls back to the stable release
first; only if stable inference also fails does the existing backup model run.
"""

import json
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.common import FEATURES  # noqa: E402

from app.core.config import settings
from app.monitoring.audit import audit_store
from app.monitoring.metrics import MODEL_LOADED
from app.releases.metrics import RELEASE_INFERENCE_ERRORS, RELEASE_REQUESTS


logger = logging.getLogger(__name__)

INPUT_FIELD_TO_COLUMN = {
    "type": "Type",
    "air_temperature": "Air temperature",
    "process_temperature": "Process temperature",
    "rotational_speed": "Rotational speed",
    "torque": "Torque",
    "tool_wear": "Tool wear",
}


class NoModelError(RuntimeError):
    """Raised when no model is loaded at all."""


class AllModelsFailedError(RuntimeError):
    """Raised when the selected/stable/backup inference paths all fail."""


@dataclass
class PredictionResult:
    probability: float
    prediction: int
    model_name: str
    threshold: float
    fallback: bool = False
    failure_reason: Optional[str] = None
    model_version: Optional[str] = None
    release_id: Optional[str] = None
    release_status: Optional[str] = None
    release_cohort: Optional[str] = None


def _safe_audit_event(event_type, model_name=None, detail=None, request_id=None):
    """Audit failures must never interrupt the prediction/failover path."""
    try:
        audit_store.record_event(
            event_type,
            model_name=model_name,
            detail=detail,
            request_id=request_id,
        )
    except Exception:
        logger.exception("Could not persist audit event %s", event_type)


class ModelManager:
    """Loads legacy primary/backup models and optional versioned releases."""

    def __init__(self):
        self.primary = None
        self.backup = None
        self.active = None
        self.release_runtime = None
        self._lock = threading.Lock()
        self._primary_healthy = True
        self._primary_fail_until = 0.0

    def load(self):
        self.primary = self._load_one(
            settings.PRIMARY_MODEL_PATH, settings.PRIMARY_MODEL_NAME
        )
        self.backup = self._load_one(
            settings.BACKUP_MODEL_PATH, settings.BACKUP_MODEL_NAME
        )
        self.active = self.primary if self.primary is not None else self.backup
        with self._lock:
            self._primary_healthy = self.primary is not None
            self._primary_fail_until = 0.0
        MODEL_LOADED.labels(model_name=settings.PRIMARY_MODEL_NAME).set(
            1 if self.primary is not None else 0
        )
        MODEL_LOADED.labels(model_name=settings.BACKUP_MODEL_NAME).set(
            1 if self.backup is not None else 0
        )

    def _load_one(self, path, name):
        try:
            pipeline = joblib.load(path)
            threshold = self._load_threshold(name)
            logger.info(
                "Loaded model %s from %s (threshold=%.3f)",
                name, path, threshold,
            )
            return (pipeline, name, threshold)
        except Exception as exc:
            logger.error("Failed to load model %s from %s: %s", name, path, exc)
            return None

    def _load_threshold(self, name):
        with open(settings.THRESHOLDS_PATH, encoding="utf-8") as file:
            data = json.load(file)
        return float(data[name]["selected_threshold"])

    @staticmethod
    def _entry_parts(entry):
        """Accept both legacy 3-tuples and verified ReleaseModelBundle objects."""
        if entry is None:
            raise NoModelError("No model is loaded")
        if isinstance(entry, tuple):
            pipeline, name, threshold = entry
            return pipeline, name, float(threshold), None, None
        return (
            entry.pipeline,
            entry.model_type,
            float(entry.threshold),
            str(entry.version),
            str(entry.registry_model_name),
        )

    def _infer(self, entry, features_df):
        pipeline, name, threshold, version, registry_name = self._entry_parts(entry)
        probability = float(pipeline.predict_proba(features_df)[0][1])
        prediction = int(probability >= threshold)
        return probability, prediction, name, threshold, version

    def _try_primary(self):
        with self._lock:
            return (
                self.primary is not None
                and (
                    self._primary_healthy
                    or time.monotonic() >= self._primary_fail_until
                )
            )

    def _predict_backup(self, features_df, request_id=None, selection=None,
                        failure_reason=None):
        if self.backup is None:
            raise AllModelsFailedError(
                "The selected release and backup model are unavailable"
            )
        try:
            prob, pred, name, thr, _ = self._infer(self.backup, features_df)
        except Exception as exc:
            _safe_audit_event(
                "failure",
                model_name=settings.BACKUP_MODEL_NAME,
                detail={"error": str(exc), "source": "release_fallback"},
                request_id=request_id,
            )
            raise AllModelsFailedError(
                "Stable release and backup inference both failed"
            ) from exc
        if selection is not None:
            RELEASE_REQUESTS.labels(
                model_name=selection.model_name, cohort="backup"
            ).inc()
        return PredictionResult(
            prob,
            pred,
            name,
            thr,
            fallback=True,
            failure_reason=failure_reason,
            release_id=selection.release_id if selection else None,
            release_status=selection.status if selection else None,
            release_cohort="backup" if selection else None,
        )

    def _predict_release(self, selection, features_df, request_id=None):
        selected = selection.selected
        try:
            prob, pred, name, thr, version = self._infer(selected, features_df)
            return PredictionResult(
                probability=prob,
                prediction=pred,
                model_name=name,
                threshold=thr,
                fallback=False,
                model_version=version,
                release_id=selection.release_id,
                release_status=selection.status,
                release_cohort=selection.cohort,
            )
        except Exception as selected_error:
            RELEASE_INFERENCE_ERRORS.labels(
                model_name=selection.model_name,
                cohort=selection.cohort,
            ).inc()
            _safe_audit_event(
                "release_inference_failure",
                model_name=selection.model_name,
                detail={
                    "release_id": selection.release_id,
                    "cohort": selection.cohort,
                    "version": selected.version,
                    "error": str(selected_error),
                },
                request_id=request_id,
            )

        # A failed canary candidate falls back to stable before the older
        # project-wide backup model. A stable failure goes directly to backup.
        if selection.cohort == "candidate":
            try:
                prob, pred, name, thr, version = self._infer(
                    selection.stable, features_df
                )
                RELEASE_REQUESTS.labels(
                    model_name=selection.model_name, cohort="stable_fallback"
                ).inc()
                return PredictionResult(
                    probability=prob,
                    prediction=pred,
                    model_name=name,
                    threshold=thr,
                    fallback=True,
                    failure_reason="candidate_inference_failed",
                    model_version=version,
                    release_id=selection.release_id,
                    release_status=selection.status,
                    release_cohort="stable_fallback",
                )
            except Exception as stable_error:
                RELEASE_INFERENCE_ERRORS.labels(
                    model_name=selection.model_name,
                    cohort="stable",
                ).inc()
                _safe_audit_event(
                    "release_stable_inference_failure",
                    model_name=selection.model_name,
                    detail={
                        "release_id": selection.release_id,
                        "version": selection.stable.version,
                        "error": str(stable_error),
                    },
                    request_id=request_id,
                )
                return self._predict_backup(
                    features_df,
                    request_id=request_id,
                    selection=selection,
                    failure_reason="candidate_and_stable_inference_failed",
                )

        return self._predict_backup(
            features_df,
            request_id=request_id,
            selection=selection,
            failure_reason="stable_inference_failed",
        )

    def predict(self, features_df, request_id=None, routing_key=None):
        """Serve a prediction with release-aware routing and RF/XGB failover."""
        if self.release_runtime is not None:
            try:
                selection = self.release_runtime.select(
                    settings.RELEASE_MODEL_NAME, routing_key or request_id
                )
            except Exception:
                logger.exception("Release runtime selection failed; using Project 06 path")
                selection = None
            if selection is not None:
                return self._predict_release(
                    selection, features_df, request_id=request_id
                )

        if self._try_primary():
            try:
                prob, pred, name, thr, _ = self._infer(self.primary, features_df)
            except Exception as exc:
                _safe_audit_event(
                    "fallback",
                    model_name=settings.PRIMARY_MODEL_NAME,
                    detail={"error": str(exc)},
                    request_id=request_id,
                )
                with self._lock:
                    self._primary_healthy = False
                    self._primary_fail_until = (
                        time.monotonic() + settings.FAILOVER_COOLDOWN_SECONDS
                    )
                logger.warning(
                    "Primary model failed; falling back to backup (%s)", exc
                )
            else:
                with self._lock:
                    recovered = not self._primary_healthy
                    self._primary_healthy = True
                if recovered:
                    _safe_audit_event(
                        "recovery",
                        model_name=settings.PRIMARY_MODEL_NAME,
                        detail={"event": "primary_failback"},
                        request_id=request_id,
                    )
                return PredictionResult(prob, pred, name, thr, fallback=False)

        if self.backup is not None:
            try:
                prob, pred, name, thr, _ = self._infer(self.backup, features_df)
            except Exception as exc:
                _safe_audit_event(
                    "failure",
                    model_name=settings.BACKUP_MODEL_NAME,
                    detail={"error": str(exc)},
                    request_id=request_id,
                )
                raise AllModelsFailedError(
                    "Primary and backup inference both failed"
                ) from exc
            return PredictionResult(prob, pred, name, thr, fallback=True)

        raise NoModelError("No model is loaded")

    def status(self):
        return {
            "primary_model": (
                "healthy" if self.primary is not None else "not_loaded"
            ),
            "backup_model": (
                "healthy" if self.backup is not None else "not_loaded"
            ),
        }


def build_features(input_data):
    """Convert a validated PredictionInput into a model-ready DataFrame."""
    record = {
        INPUT_FIELD_TO_COLUMN[key]: value
        for key, value in input_data.model_dump().items()
    }
    return pd.DataFrame([record], columns=FEATURES)


model_manager = ModelManager()
