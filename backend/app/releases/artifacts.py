"""Resolve and verify exported MLflow model-version artifacts.

Only artifacts below RELEASE_ARTIFACT_ROOT are accepted. The API never
accepts arbitrary filesystem paths from clients. Joblib artifacts are Python
pickle payloads: only export artifacts from a trusted MLflow registry.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from app.core.config import PROJECT_ROOT, settings
from ml.common import FEATURES, MODEL_CANDIDATES


class ReleaseArtifactError(RuntimeError):
    """Raised when a release artifact or manifest is unsafe or invalid."""


@dataclass(frozen=True)
class ReleaseModelBundle:
    registry_model_name: str
    model_type: str
    version: str
    pipeline: Any
    threshold: float
    artifact_path: str
    artifact_sha256: str
    source_run_id: str
    metrics: dict[str, float]
    validated_at: str


def _safe_model_name(model_name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", model_name):
        raise ReleaseArtifactError("Invalid model name")
    return model_name


def _version_dir(model_name: str, version: str) -> Path:
    model_name = _safe_model_name(model_name)
    if not str(version).isdigit():
        raise ReleaseArtifactError("Model version must be numeric")

    root = Path(settings.RELEASE_ARTIFACT_ROOT).expanduser().resolve()
    target = (root / model_name / f"v{version}").resolve()
    if root != target and root not in target.parents:
        raise ReleaseArtifactError("Artifact path escapes release artifact root")
    return target


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(model_name: str, version: str) -> tuple[dict, Path, Path]:
    version_dir = _version_dir(model_name, version)
    manifest_path = version_dir / "manifest.json"
    model_path = version_dir / "model.joblib"

    if not manifest_path.is_file() or not model_path.is_file():
        raise ReleaseArtifactError(
            f"Exported artifact not found for {model_name} version {version}; "
            "run ml.registry.export_model_version first"
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseArtifactError(f"Cannot read artifact manifest: {exc}") from exc

    expected = {
        "registry_model_name": model_name,
        "version": str(version),
        "model_file": "model.joblib",
    }
    for key, value in expected.items():
        if str(manifest.get(key, "")) != value:
            raise ReleaseArtifactError(
                f"Artifact manifest mismatch for {key}: expected {value!r}"
            )

    expected_model_type = MODEL_CANDIDATES.get(model_name)
    if expected_model_type is None:
        raise ReleaseArtifactError(
            f"Model {model_name!r} is not an approved release target"
        )
    if manifest.get("model_type") != expected_model_type:
        raise ReleaseArtifactError("Manifest model_type does not match registry mapping")

    manifest_features = manifest.get("features")
    if manifest_features != FEATURES:
        raise ReleaseArtifactError(
            "Feature schema mismatch; artifact features do not match API input schema"
        )

    threshold = manifest.get("threshold")
    if not isinstance(threshold, (int, float)) or not 0.0 <= float(threshold) <= 1.0:
        raise ReleaseArtifactError("Manifest threshold must be between 0 and 1")

    if manifest.get("validation_status") != "passed":
        raise ReleaseArtifactError("Only artifacts with passed validation may be released")

    expected_hash = manifest.get("artifact_sha256")
    actual_hash = sha256_file(model_path)
    if not expected_hash or expected_hash != actual_hash:
        raise ReleaseArtifactError("Model artifact checksum mismatch")

    if not manifest.get("source_run_id"):
        raise ReleaseArtifactError("Manifest is missing source_run_id")

    return manifest, manifest_path, model_path


def load_model_bundle(model_name: str, version: str) -> ReleaseModelBundle:
    manifest, _, model_path = read_manifest(model_name, version)
    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        raise ReleaseArtifactError(f"Could not load model artifact: {exc}") from exc

    if not callable(getattr(pipeline, "predict_proba", None)):
        raise ReleaseArtifactError("Artifact does not expose predict_proba")

    metrics = manifest.get("metrics") or {}
    normalized_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            normalized_metrics[str(key)] = float(value)

    return ReleaseModelBundle(
        registry_model_name=model_name,
        model_type=str(manifest["model_type"]),
        version=str(version),
        pipeline=pipeline,
        threshold=float(manifest["threshold"]),
        artifact_path=str(model_path),
        artifact_sha256=str(manifest["artifact_sha256"]),
        source_run_id=str(manifest["source_run_id"]),
        metrics=normalized_metrics,
        validated_at=str(manifest.get("validated_at") or manifest.get("exported_at") or ""),
    )
