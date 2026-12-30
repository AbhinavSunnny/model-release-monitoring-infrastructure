"""Pydantic request/response schemas for the prediction API."""

from typing import Literal

from pydantic import BaseModel, Field


class PredictionInput(BaseModel):
    """A single manufacturing sensor reading."""

    type: Literal["L", "M", "H"] = Field(
        ..., description="Machine type: L (low), M (medium), H (high)"
    )
    air_temperature: float = Field(..., ge=250, le=350)
    process_temperature: float = Field(..., ge=250, le=400)
    rotational_speed: float = Field(..., ge=0, le=10000)
    torque: float = Field(..., ge=0, le=200)
    tool_wear: float = Field(..., ge=0, le=300)


class PredictionResponse(BaseModel):
    """Prediction plus version/release evidence when release routing is active."""

    probability: float
    prediction: int
    prediction_label: str
    model_name: str
    threshold: float
    fallback: bool = False
    model_version: str | None = None
    release_id: str | None = None
    release_status: str | None = None
    release_cohort: str | None = None
    failure_reason: str | None = None
    request_id: str | None = None
    latency_ms: float | None = None
