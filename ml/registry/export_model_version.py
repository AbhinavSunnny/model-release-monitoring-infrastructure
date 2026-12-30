"""Export a validated MLflow model version for the MLflow-free serving API.

Example:
    python -m ml.registry.export_model_version --version 2 --role stable
    python -m ml.registry.export_model_version --version 3 --role candidate

A matching validation report must exist and have validation_status='passed'.
The exported artifact is a trusted joblib pipeline plus a checksum manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from ml.common import EVALUATION_DIR, FEATURES, MODEL_CANDIDATES, PROJECT_ROOT
from backend.app.core.config import settings


MODEL_NAME = "manufacturing-failure-primary"


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_version(version: str, role: str):
    if not version.isdigit():
        raise ValueError("Model version must be numeric")
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version(MODEL_NAME, version)
    run = client.get_run(mv.run_id)

    report_path = (
        EVALUATION_DIR / "releases" /
        f"validation_{MODEL_NAME}_v{version}.json"
    )
    if not report_path.is_file():
        raise FileNotFoundError(
            f"Validation report missing: {report_path}. Run evaluate_release_candidate first."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("validation_status") != "passed":
        raise ValueError("Only a passed validation report can be exported")
    if report.get("model_name") != MODEL_NAME or str(report.get("version")) != version:
        raise ValueError("Validation report does not match requested model version")
    if report.get("role") != role:
        raise ValueError("Validation report role does not match export role")
    if report.get("feature_schema") != FEATURES:
        raise ValueError("Validation report feature schema mismatch")

    pipeline = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
    if not callable(getattr(pipeline, "predict_proba", None)):
        raise TypeError("Registered model does not expose predict_proba")

    artifact_root = PROJECT_ROOT / "ml" / "release_artifacts"
    target_dir = artifact_root / MODEL_NAME / f"v{version}"
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / "model.joblib"
    manifest_path = target_dir / "manifest.json"
    if model_path.exists() or manifest_path.exists():
        raise FileExistsError(
            f"Release export {MODEL_NAME} v{version} already exists. "
            "Versioned exports are immutable; inspect/remove the existing "
            "directory deliberately before re-exporting."
        )
    temporary_path = target_dir / "model.joblib.tmp"

    joblib.dump(pipeline, temporary_path)
    temporary_path.replace(model_path)

    model_type = MODEL_CANDIDATES[MODEL_NAME]
    manifest = {
        "registry_model_name": MODEL_NAME,
        "model_type": model_type,
        "version": version,
        "source_run_id": mv.run_id,
        "model_file": "model.joblib",
        "artifact_sha256": _sha256(model_path),
        "threshold": float(report["threshold"]),
        "features": FEATURES,
        "metrics": report["metrics"],
        "validation_status": "passed",
        "validation_policy": report.get("validation_policy"),
        "validation_report": str(report_path.relative_to(PROJECT_ROOT)),
        "role": role,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_params": run.data.params,
    }

    manifest_tmp = target_dir / "manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_tmp.replace(manifest_path)

    client.set_model_version_tag(
        MODEL_NAME, version, "project09_exported", "true"
    )
    client.set_model_version_tag(
        MODEL_NAME, version, "project09_artifact_sha256", manifest["artifact_sha256"]
    )

    print(f"Exported {MODEL_NAME} v{version} ({role})")
    print(f"Model:    {model_path}")
    print(f"Manifest: {manifest_path}")
    print(f"SHA-256:  {manifest['artifact_sha256']}")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--role", choices=("stable", "candidate"), required=True)
    args = parser.parse_args()
    export_version(args.version, args.role)


if __name__ == "__main__":
    main()
