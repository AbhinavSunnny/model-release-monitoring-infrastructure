"""Prediction endpoint with release-aware evidence capture."""

import logging
import time

from fastapi import APIRouter, HTTPException, Request

from app.core.config import settings

from app.monitoring.metrics import (
    PREDICTION_ERRORS,
    PREDICTION_LATENCY,
    PREDICTION_TOTAL,
)
from app.monitoring.prediction_log import prediction_logger
from app.releases.metrics import RELEASE_PREDICTION_LATENCY
from app.schemas import PredictionInput, PredictionResponse
from app.services.model_service import (
    AllModelsFailedError,
    NoModelError,
    build_features,
    model_manager,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict(request: Request, input_data: PredictionInput):
    started = time.perf_counter()
    request_id = getattr(request.state, "request_id", None)
    routing_key = getattr(request.state, "release_routing_key", None)

    try:
        features_df = build_features(input_data)
        result = model_manager.predict(
            features_df, request_id=request_id, routing_key=routing_key
        )
    except AllModelsFailedError as exc:
        PREDICTION_ERRORS.labels(error_type="all_models_failed").inc()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except NoModelError as exc:
        PREDICTION_ERRORS.labels(error_type="no_model_loaded").inc()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        PREDICTION_ERRORS.labels(error_type="internal_error").inc()
        raise

    latency_seconds = time.perf_counter() - started
    prediction_label = "Failure" if result.prediction == 1 else "Normal"

    PREDICTION_TOTAL.labels(
        model_name=result.model_name, prediction_label=prediction_label
    ).inc()
    PREDICTION_LATENCY.labels(model_name=result.model_name).observe(latency_seconds)
    if result.release_id and result.release_cohort:
        RELEASE_PREDICTION_LATENCY.labels(
            model_name=settings.RELEASE_MODEL_NAME,
            cohort=result.release_cohort,
        ).observe(latency_seconds)

    try:
        prediction_logger.log(
            input_data,
            served_model=result.model_name,
            fallback=result.fallback,
            prediction_label=prediction_label,
            request_id=request_id,
            model_version=result.model_version,
            release_id=result.release_id,
            release_status=result.release_status,
            release_cohort=result.release_cohort,
            probability=result.probability,
            threshold=result.threshold,
            latency_seconds=latency_seconds,
            failure_reason=result.failure_reason,
        )
    except Exception:
        # Prediction availability remains primary, but the failure is visible
        # in application logs. Release metrics and API counters remain live.
        logger.exception("Failed to write traceable prediction evidence")

    return PredictionResponse(
        probability=round(result.probability, 6),
        prediction=result.prediction,
        prediction_label=prediction_label,
        model_name=result.model_name,
        threshold=result.threshold,
        fallback=result.fallback,
        model_version=result.model_version,
        release_id=result.release_id,
        release_status=result.release_status,
        release_cohort=result.release_cohort,
        failure_reason=result.failure_reason,
        request_id=request_id,
        latency_ms=round(latency_seconds * 1000, 3),
    )
