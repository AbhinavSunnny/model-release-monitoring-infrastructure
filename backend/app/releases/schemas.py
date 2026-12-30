"""Request/response schemas for model release operations."""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ReleaseInitializeRequest(BaseModel):
    stable_version: str = Field(..., min_length=1, max_length=32)
    actor: str = Field(..., min_length=2, max_length=120)

    @field_validator("stable_version")
    @classmethod
    def version_must_be_numeric(cls, value: str) -> str:
        if not value.isdigit():
            raise ValueError("stable_version must be a numeric MLflow version")
        return value


class StartCanaryRequest(BaseModel):
    candidate_version: str = Field(..., min_length=1, max_length=32)
    traffic_percent: int = Field(default=5, ge=1, le=50)
    actor: str = Field(..., min_length=2, max_length=120)
    reason: str = Field(default="Canary release started", max_length=500)

    @field_validator("candidate_version")
    @classmethod
    def version_must_be_numeric(cls, value: str) -> str:
        if not value.isdigit():
            raise ValueError("candidate_version must be a numeric MLflow version")
        return value


class TrafficUpdateRequest(BaseModel):
    traffic_percent: int = Field(..., ge=1, le=50)
    actor: str = Field(..., min_length=2, max_length=120)
    reason: str = Field(default="Canary traffic adjusted", max_length=500)


class ReleaseActionRequest(BaseModel):
    actor: str = Field(..., min_length=2, max_length=120)
    reason: str = Field(default="", max_length=500)


class ReleaseStateResponse(BaseModel):
    model_name: str
    release_id: str
    stable_version: str
    candidate_version: str | None = None
    previous_stable_version: str | None = None
    traffic_percent: int = 0
    status: Literal[
        "stable", "canary", "paused", "promoted", "rolled_back"
    ]
    updated_at: str
    updated_by: str
    stable_artifact_sha256: str | None = None
    candidate_artifact_sha256: str | None = None


class ReleaseEventResponse(BaseModel):
    id: int
    release_id: str
    model_name: str
    action: str
    from_status: str | None
    to_status: str
    actor: str
    reason: str | None
    metadata: dict[str, Any] | None
    created_at: str
