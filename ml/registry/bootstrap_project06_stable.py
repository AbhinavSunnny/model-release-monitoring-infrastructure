"""Re-register the actually served Project 06 primary artifact as Project 09 stable.

This is a controlled recovery step because the supplied archive's historical
MLflow artifact URIs point to an absolute path that is not included in the ZIP.
The API itself serves ml/artifacts/random_forest.joblib. This script evaluates
that exact file, logs it into a new portable Project 09 MLflow experiment,
and registers a fresh version without deleting or rewriting historical runs.

Run:
    python -m ml.registry.bootstrap_project06_stable
    python -m ml.registry.bootstrap_project06_stable --set-production

The second command additionally updates the MLflow production alias. Use that
flag only after reviewing the printed validation result and version number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.app.core.config import settings
from ml.common import FEATURES, TARGET, TEST_PATH, VALIDATION_THRESHOLDS
from ml.registry.project09_mlflow import configure_project09_mlflow


MODEL_NAME = "manufacturing-failure-primary"
MODEL_TYPE = "random_forest"


def _metrics(model, frame, threshold):
    y = frame[TARGET]
    probabilities = model.predict_proba(frame[FEATURES])[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1_score": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }


def bootstrap(set_production=False):
    if not TEST_PATH.is_file():
        raise FileNotFoundError(f"AI4I test split not found: {TEST_PATH}")
    model_path = settings.PRIMARY_MODEL_PATH
    if not model_path or not Path(model_path).is_file():
        raise FileNotFoundError(
            "Project 06 primary artifact is missing: "
            f"{model_path}. Restore ml/artifacts/random_forest.joblib."
        )

    with open(settings.THRESHOLDS_PATH, encoding="utf-8") as handle:
        threshold = float(json.load(handle)[MODEL_TYPE]["selected_threshold"])
    frame = pd.read_csv(TEST_PATH)
    pipeline = joblib.load(model_path)
    metrics = _metrics(pipeline, frame, threshold)
    checks = {
        name: {
            "actual": metrics.get(name),
            "required": required,
            "passed": metrics.get(name, -1) >= required,
        }
        for name, required in VALIDATION_THRESHOLDS.items()
    }
    if not all(item["passed"] for item in checks.values()):
        raise RuntimeError(
            "The currently served Project 06 model failed Project 09's "
            f"absolute release gates: {checks}"
        )

    experiment_id = configure_project09_mlflow()
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name="project09-imported-project06-stable-baseline",
    ) as run:
        mlflow.log_params({
            "model_name": MODEL_TYPE,
            "project09_role": "stable_baseline",
            "project06_source_artifact": "ml/artifacts/random_forest.joblib",
            "dataset": "AI4I 2020",
            "decision_threshold": threshold,
            "testing_records": len(frame),
            "feature_schema": "ai4i2020-v1",
        })
        mlflow.log_metrics({
            key: float(value) for key, value in metrics.items()
        })
        mlflow.set_tags({
            "project": "Project 09 — Model Release Monitoring Infrastructure",
            "model_role": "stable_baseline_import",
            "source_project": "Project 06 — Manufacturing Model Reliability Engine",
        })
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=frame[FEATURES].head(3),
            serialization_format="cloudpickle",
        )
        run_id = run.info.run_id

    registered = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=MODEL_NAME,
    )
    version = str(registered.version)
    client = MlflowClient()
    client.wait_until_model_version_ready(
        name=MODEL_NAME, version=version, await_creation_for=120
    )
    client.set_model_version_tag(
        MODEL_NAME, version, "project09_role", "stable_baseline"
    )
    client.set_model_version_tag(
        MODEL_NAME, version, "project09_validation_status", "passed"
    )

    if set_production:
        client.set_registered_model_alias(
            name=MODEL_NAME, alias="production", version=version
        )

    report = {
        "model_name": MODEL_NAME,
        "model_type": MODEL_TYPE,
        "version": version,
        "source_run_id": run_id,
        "source_artifact": str(model_path),
        "threshold": threshold,
        "metrics": metrics,
        "absolute_checks": checks,
        "validation_status": "passed",
        "production_alias_updated": bool(set_production),
        "registered_at": datetime.now(timezone.utc).isoformat(),
    }
    report_dir = Path(__file__).resolve().parents[2] / "ml" / "evaluation" / "releases"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"stable_baseline_{MODEL_NAME}_v{version}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Stable baseline version: {version}")
    print("Next: evaluate and export this version with role=stable.")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--set-production",
        action="store_true",
        help="Update the MLflow production alias after registering the validated baseline.",
    )
    args = parser.parse_args()
    bootstrap(set_production=args.set_production)


if __name__ == "__main__":
    main()
