"""Protected API for model release lifecycle operations."""

from __future__ import annotations

import hmac

from fastapi import APIRouter, Header, HTTPException, status

from app.core.config import settings
from app.releases.artifacts import ReleaseArtifactError, load_model_bundle
from app.monitoring.prediction_log import prediction_logger
from app.releases.runtime import release_runtime, release_store
from app.releases.schemas import (
    ReleaseActionRequest,
    ReleaseInitializeRequest,
    StartCanaryRequest,
    TrafficUpdateRequest,
)
from app.releases.store import ReleaseConflict, ReleaseNotFound


router = APIRouter(prefix="/releases", tags=["Model Releases"])

# This project permits operational writes only when an explicit control token
# has been configured. Read-only release status endpoints remain available.


def _require_control_token(x_release_token: str | None):
    expected = settings.RELEASE_CONTROL_TOKEN
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Release controls are disabled: configure RELEASE_CONTROL_TOKEN",
        )
    if not x_release_token or not hmac.compare_digest(x_release_token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Release-Token",
        )


def _validate_target_model(model_name: str):
    if model_name != settings.RELEASE_MODEL_NAME:
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_name!r} is not enabled for release management",
        )


def _require_candidate_loaded(model_name: str):
    runtime_state = release_runtime.state(model_name)
    if runtime_state and runtime_state.get("candidate_version") and not runtime_state.get(
        "candidate_loaded", True
    ):
        raise HTTPException(
            status_code=409,
            detail=(
                "Candidate artifact is not loaded in the serving runtime; "
                "restore the verified artifact or roll back before continuing."
            ),
        )


def _release_state_response(model_name: str):
    state = release_runtime.state(model_name)
    if state is None:
        return None
    state["minimum_canary_requests"] = settings.RELEASE_MIN_CANARY_REQUESTS
    state["candidate_successful_predictions"] = (
        prediction_logger.count_release_predictions(
            state["release_id"], "candidate"
        )
        if state.get("candidate_version") else 0
    )
    return state


def _translate_error(exc):
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, ReleaseNotFound):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, (ReleaseConflict, ReleaseArtifactError)):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail="Release operation failed") from exc


@router.get("")
def list_releases():
    result = []
    for row in release_store.list_all():
        enriched = _release_state_response(row["model_name"])
        result.append(enriched or row)
    return {"releases": result}


@router.get("/{model_name}")
def get_release(model_name: str):
    _validate_target_model(model_name)
    result = _release_state_response(model_name)
    if result is None:
        raise HTTPException(status_code=404, detail="Release has not been initialized")
    return result


@router.get("/{model_name}/events")
def get_release_events(model_name: str, limit: int = 100):
    _validate_target_model(model_name)
    return {"events": release_store.events(model_name, limit=limit)}


@router.post("/{model_name}/initialize")
def initialize_release(
    model_name: str,
    payload: ReleaseInitializeRequest,
    x_release_token: str | None = Header(default=None),
):
    _require_control_token(x_release_token)
    _validate_target_model(model_name)
    try:
        # Verify and load before writing initial state. A broken artifact must
        # never become the configured stable release.
        load_model_bundle(model_name, payload.stable_version)
        state = release_store.initialize(
            model_name, payload.stable_version, payload.actor
        )
        release_runtime.refresh(model_name)
        return _release_state_response(model_name) or state
    except Exception as exc:
        _translate_error(exc)


@router.post("/{model_name}/canary")
def start_canary(
    model_name: str,
    payload: StartCanaryRequest,
    x_release_token: str | None = Header(default=None),
):
    _require_control_token(x_release_token)
    _validate_target_model(model_name)
    if payload.traffic_percent > settings.RELEASE_MAX_CANARY_PERCENT:
        raise HTTPException(
            status_code=422,
            detail=(
                "traffic_percent exceeds RELEASE_MAX_CANARY_PERCENT "
                f"({settings.RELEASE_MAX_CANARY_PERCENT})"
            ),
        )
    try:
        state = release_store.get(model_name)
        if state is None:
            raise ReleaseNotFound(f"{model_name} is not initialized")
        if payload.candidate_version == state["stable_version"]:
            raise ReleaseConflict("Candidate and stable versions must differ")
        # Preload the candidate first. The live state is unchanged if loading
        # or checksum verification fails.
        load_model_bundle(model_name, payload.candidate_version)
        result = release_store.start_canary(
            model_name=model_name,
            candidate_version=payload.candidate_version,
            traffic_percent=payload.traffic_percent,
            actor=payload.actor,
            reason=payload.reason,
        )
        release_runtime.refresh(model_name)
        runtime_state = release_runtime.state(model_name) or result
        if not runtime_state.get("candidate_loaded", True):
            # Keep the verified stable model in service and record a safe pause.
            release_store.pause(
                model_name,
                actor="system",
                reason="Candidate artifact failed runtime load; canary automatically paused",
            )
            release_runtime.refresh(model_name)
            raise HTTPException(
                status_code=409,
                detail=(
                    "Candidate could not be loaded by the serving runtime. "
                    "The canary was automatically paused and stable traffic retained."
                ),
            )
        return _release_state_response(model_name) or runtime_state
    except Exception as exc:
        _translate_error(exc)


@router.patch("/{model_name}/traffic")
def update_canary_traffic(
    model_name: str,
    payload: TrafficUpdateRequest,
    x_release_token: str | None = Header(default=None),
):
    _require_control_token(x_release_token)
    _validate_target_model(model_name)
    _require_candidate_loaded(model_name)
    if payload.traffic_percent > settings.RELEASE_MAX_CANARY_PERCENT:
        raise HTTPException(
            status_code=422,
            detail=(
                "traffic_percent exceeds RELEASE_MAX_CANARY_PERCENT "
                f"({settings.RELEASE_MAX_CANARY_PERCENT})"
            ),
        )
    try:
        result = release_store.set_traffic(
            model_name, payload.traffic_percent, payload.actor, payload.reason
        )
        release_runtime.refresh(model_name)
        return _release_state_response(model_name) or result
    except Exception as exc:
        _translate_error(exc)


@router.post("/{model_name}/pause")
def pause_canary(
    model_name: str,
    payload: ReleaseActionRequest,
    x_release_token: str | None = Header(default=None),
):
    _require_control_token(x_release_token)
    _validate_target_model(model_name)
    try:
        result = release_store.pause(model_name, payload.actor, payload.reason)
        release_runtime.refresh(model_name)
        return _release_state_response(model_name) or result
    except Exception as exc:
        _translate_error(exc)


@router.post("/{model_name}/resume")
def resume_canary(
    model_name: str,
    payload: TrafficUpdateRequest,
    x_release_token: str | None = Header(default=None),
):
    _require_control_token(x_release_token)
    _validate_target_model(model_name)
    _require_candidate_loaded(model_name)
    if payload.traffic_percent > settings.RELEASE_MAX_CANARY_PERCENT:
        raise HTTPException(
            status_code=422,
            detail=(
                "traffic_percent exceeds RELEASE_MAX_CANARY_PERCENT "
                f"({settings.RELEASE_MAX_CANARY_PERCENT})"
            ),
        )
    try:
        result = release_store.resume(
            model_name, payload.traffic_percent, payload.actor, payload.reason
        )
        release_runtime.refresh(model_name)
        return _release_state_response(model_name) or result
    except Exception as exc:
        _translate_error(exc)


@router.post("/{model_name}/promote")
def promote_release(
    model_name: str,
    payload: ReleaseActionRequest,
    x_release_token: str | None = Header(default=None),
):
    _require_control_token(x_release_token)
    _validate_target_model(model_name)
    _require_candidate_loaded(model_name)
    runtime_state = _release_state_response(model_name)
    candidate_samples = int(
        (runtime_state or {}).get("candidate_successful_predictions", 0)
    )
    minimum_samples = int(settings.RELEASE_MIN_CANARY_REQUESTS)
    if candidate_samples < minimum_samples:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Promotion requires at least {minimum_samples} successful "
                f"candidate predictions; observed {candidate_samples}."
            ),
        )
    try:
        result = release_store.promote(model_name, payload.actor, payload.reason)
        release_runtime.refresh(model_name)
        return _release_state_response(model_name) or result
    except Exception as exc:
        _translate_error(exc)


@router.post("/{model_name}/rollback")
def rollback_release(
    model_name: str,
    payload: ReleaseActionRequest,
    x_release_token: str | None = Header(default=None),
):
    _require_control_token(x_release_token)
    _validate_target_model(model_name)
    try:
        before = release_store.get(model_name)
        result = release_store.rollback(model_name, payload.actor, payload.reason)
        release_runtime.refresh(model_name)
        if before:
            from app.releases.metrics import RELEASE_ROLLBACKS
            RELEASE_ROLLBACKS.labels(model_name=model_name).inc()
        return _release_state_response(model_name) or result
    except Exception as exc:
        _translate_error(exc)
