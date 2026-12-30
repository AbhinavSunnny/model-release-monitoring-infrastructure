"""Evaluate a registered version on the held-out AI4I test set.

Stable baseline:
    python -m ml.evaluation.evaluate_release_candidate --version 2 --role stable

Candidate comparison:
    python -m ml.evaluation.evaluate_release_candidate --version 3 --role candidate

The candidate must pass absolute gates and may not regress on any configured
gate metric relative to the production alias. Evaluation uses the exact same
held-out test file for both versions. Repeated test-set tuning can cause
selection bias; treat this as a controlled portfolio/release demonstration.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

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

from ml.common import (
    EVALUATION_DIR,
    FEATURES,
    MODEL_CANDIDATES,
    TARGET,
    TEST_PATH,
    VALIDATION_THRESHOLDS,
)
from backend.app.core.config import settings


MODEL_NAME = "manufacturing-failure-primary"
MODEL_TYPE = "random_forest"
TOLERANCE = 0.005


def _version_threshold(client, version):
    """Resolve the approved threshold for an exact model version.

    Prefer the version-specific Project 09 threshold tag.
    Fall back to the original immutable MLflow run parameter
    for stable and historical model versions.
    """
    mv = client.get_model_version(MODEL_NAME, str(version))

    raw = (mv.tags or {}).get("project09_decision_threshold")

    if raw is None:
        run = client.get_run(mv.run_id)
        raw = run.data.params.get("decision_threshold")

    if raw is None:
        raise ValueError(
            f"No decision threshold found for "
            f"{MODEL_NAME} v{version}"
        )

    threshold = float(raw)

    if not 0.0 < threshold < 1.0:
        raise ValueError(
            f"Invalid decision threshold {threshold} "
            f"for {MODEL_NAME} v{version}"
        )

    return threshold, mv.run_id


def _evaluate(model, threshold, frame):
    x = frame[FEATURES]
    y = frame[TARGET]
    probabilities = model.predict_proba(x)[:, 1]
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


def evaluate(version: str, role: str, stable_version: str | None = None):
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    if not TEST_PATH.is_file():
        raise FileNotFoundError(f"Missing held-out AI4I test file: {TEST_PATH}")
    frame = pd.read_csv(TEST_PATH)
    if not set(FEATURES + [TARGET]).issubset(frame.columns):
        raise ValueError("AI4I test file does not match the expected feature schema")

    client = MlflowClient()
    threshold, source_run_id = _version_threshold(client, version)
    model_uri = f"models:/{MODEL_NAME}/{version}"
    model = mlflow.sklearn.load_model(model_uri)
    candidate_metrics = _evaluate(model, threshold, frame)

    absolute_checks = {
        metric: {
            "actual": candidate_metrics.get(metric),
            "required": minimum,
            "passed": candidate_metrics.get(metric, -1) >= minimum,
        }
        for metric, minimum in VALIDATION_THRESHOLDS.items()
    }
    absolute_pass = all(check["passed"] for check in absolute_checks.values())

    comparison = None
    comparison_pass = True
    if role == "candidate":
        if not stable_version:
            raise ValueError(
                "Candidate evaluation requires --stable-version so the baseline "
                "is explicit and does not depend on a possibly stale alias."
            )
        if str(stable_version) == str(version):
            raise ValueError("Candidate and stable versions must differ")
        stable_threshold, stable_run_id = _version_threshold(
            client, str(stable_version)
        )
        stable_model = mlflow.sklearn.load_model(
            f"models:/{MODEL_NAME}/{stable_version}"
        )
        stable_metrics = _evaluate(stable_model, stable_threshold, frame)

        non_regression = {}
        strictly_better = False
        for metric in VALIDATION_THRESHOLDS:
            candidate_value = candidate_metrics[metric]
            stable_value = stable_metrics[metric]
            passed = candidate_value >= stable_value - TOLERANCE
            non_regression[metric] = {
                "candidate": candidate_value,
                "stable": stable_value,
                "tolerance": TOLERANCE,
                "passed": passed,
            }
            if candidate_value > stable_value + TOLERANCE:
                strictly_better = True
        comparison_pass = all(item["passed"] for item in non_regression.values()) and strictly_better
        comparison = {
            "stable_version": str(stable_version),
            "stable_source_run_id": stable_run_id,
            "stable_metrics": stable_metrics,
            "non_regression_checks": non_regression,
            "strictly_better_on_at_least_one_gate": strictly_better,
            "passed": comparison_pass,
        }

    validation_status = (
        "passed" if absolute_pass and comparison_pass else "failed"
    )
    report = {
        "model_name": MODEL_NAME,
        "model_type": MODEL_TYPE,
        "version": str(version),
        "source_run_id": source_run_id,
        "role": role,
        "threshold": threshold,
        "feature_schema": FEATURES,
        "test_records": len(frame),
        "metrics": candidate_metrics,
        "absolute_checks": absolute_checks,
        "comparison": comparison,
        "validation_status": validation_status,
        "validation_policy": "project09-release-gates-v1",
        "tolerance": TOLERANCE,
        "validated_at": datetime.now(timezone.utc).isoformat(),
    }

    report_dir = EVALUATION_DIR / "releases"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"validation_{MODEL_NAME}_v{version}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    client.set_model_version_tag(
        MODEL_NAME, str(version), "project09_validation_status", validation_status
    )
    client.set_model_version_tag(
        MODEL_NAME, str(version), "project09_validation_report", str(report_path)
    )

    print(json.dumps(report, indent=2))
    print(f"Saved: {report_path}")
    if validation_status != "passed":
        raise SystemExit(
            "Release validation failed. Do not export or send this version to canary."
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--role", choices=("stable", "candidate"), required=True)
    parser.add_argument(
        "--stable-version",
        help="Required for candidate role; the explicitly evaluated baseline version.",
    )
    args = parser.parse_args()
    evaluate(args.version, args.role, args.stable_version)


if __name__ == "__main__":
    main()
