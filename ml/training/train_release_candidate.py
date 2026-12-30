"""Train a Project 09 Random Forest candidate.

Decision threshold is selected using five-fold out-of-fold predictions
on the training split. The held-out test split is reserved for the
formal release evaluator.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from ml.common import (
    EVALUATION_DIR,
    FEATURES,
    RANDOM_STATE,
    TARGET,
    TRAIN_PATH,
    VALIDATION_THRESHOLDS,
    build_preprocessor,
)
from ml.registry.project09_mlflow import configure_project09_mlflow


MODEL_NAME = "manufacturing-failure-primary"

CV_FOLDS = 5
MIN_CV_PRECISION = 0.50
MIN_CV_RECALL = VALIDATION_THRESHOLDS["recall"]

THRESHOLD_GRID = np.round(
    np.arange(0.10, 0.901, 0.01), 2
)

CANDIDATE_PARAMS = {
    "n_estimators": 500,
    "max_depth": None,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": None,
    "random_state": RANDOM_STATE + 9,
    "n_jobs": -1,
}


def calculate_threshold_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
    }


def select_candidate_threshold(y_true, probabilities):
    """Select a candidate-specific threshold using training OOF predictions."""

    results = []

    for threshold in THRESHOLD_GRID:
        metrics = calculate_threshold_metrics(
            y_true, probabilities, threshold
        )

        results.append({
            "threshold": float(threshold),
            **metrics,
        })

    eligible = [
        item for item in results
        if item["precision"] >= MIN_CV_PRECISION
        and item["recall"] >= MIN_CV_RECALL
    ]

    if not eligible:
        raise RuntimeError(
            "No threshold satisfies the training CV guardrails: "
            f"precision >= {MIN_CV_PRECISION}, "
            f"recall >= {MIN_CV_RECALL}. "
            "Candidate will not be registered."
        )

    # Prioritize recall, then F1, then precision.
    selected = max(
        eligible,
        key=lambda item: (
            item["recall"],
            item["f1_score"],
            item["precision"],
        ),
    )

    return selected, results


def wait_for_registration(client, version, timeout=120):
    """Poll MLflow registration status without unsupported client methods."""

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        model_version = client.get_model_version(
            MODEL_NAME, str(version)
        )

        if model_version.status == "READY":
            return model_version

        if model_version.status == "FAILED_REGISTRATION":
            raise RuntimeError(
                f"MLflow registration failed for version {version}"
            )

        time.sleep(1)

    raise TimeoutError(
        f"MLflow registration timed out for version {version}"
    )


def train_and_register_candidate():
    configure_project09_mlflow()

    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(
            f"AI4I training dataset missing: {TRAIN_PATH}"
        )

    train_df = pd.read_csv(TRAIN_PATH)

    if not set(FEATURES + [TARGET]).issubset(train_df.columns):
        raise ValueError("AI4I training schema is incorrect.")

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    if y_train.nunique() != 2:
        raise ValueError("Training data must contain both target classes.")

    print("\nPROJECT 09 — CANDIDATE TRAINING")
    print("--------------------------------")
    print("Training records:", len(X_train))
    print("Candidate parameters:", CANDIDATE_PARAMS)
    print(f"Running {CV_FOLDS}-fold stratified cross-validation...")

    estimator = RandomForestClassifier(**CANDIDATE_PARAMS)

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", estimator),
    ])

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Each training row receives an out-of-fold probability from a model
    # that did not train on that row.
    oof_probabilities = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    cv_pr_auc = float(
        average_precision_score(y_train, oof_probabilities)
    )

    selected, threshold_results = select_candidate_threshold(
        y_train, oof_probabilities
    )

    threshold = selected["threshold"]

    selected_metrics = {
        "accuracy_at_selected_threshold": float(
            accuracy_score(
                y_train,
                (oof_probabilities >= threshold).astype(int),
            )
        ),
        "precision": selected["precision"],
        "recall": selected["recall"],
        "f1_score": selected["f1_score"],
        "pr_auc": cv_pr_auc,
        "roc_auc": float(
            roc_auc_score(y_train, oof_probabilities)
        ),
    }

    print("\nTRAINING CV RESULTS")
    print(json.dumps({
        "selected_threshold": threshold,
        "metrics": selected_metrics,
    }, indent=2))

    # Refit the final candidate using the complete training split.
    # No test-set data is used during candidate training or calibration.
    print("\nFitting final candidate on complete training data...")

    pipeline.fit(X_train, y_train)

    run_name = (
        f"project09-rf-candidate-"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    )

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "model_name": "random_forest",
            "project": "Model Release Monitoring Infrastructure",
            "dataset": "AI4I 2020",
            "project_release_candidate": "true",
            "training_records": len(X_train),
            "cv_folds": CV_FOLDS,
            "cv_random_state": RANDOM_STATE,
            "decision_threshold": threshold,
            "threshold_selection_method": "stratified_5fold_oof",
            "minimum_cv_precision": MIN_CV_PRECISION,
            "minimum_cv_recall": MIN_CV_RECALL,
            "threshold_selection_policy": (
                "maximize recall, then F1, then precision"
            ),
            "candidate_n_estimators": 500,
            "candidate_max_depth": "None",
            "candidate_min_samples_leaf": 2,
            "candidate_max_features": "sqrt",
            "candidate_class_weight": "None",
            "candidate_random_state": RANDOM_STATE + 9,
        })

        mlflow.log_metrics({
            f"cv_{key}": float(value)
            for key, value in selected_metrics.items()
        })

        mlflow.set_tags({
            "project": "Project 09 — Model Release Monitoring Infrastructure",
            "model_role": "release_candidate",
            "dataset": "AI4I 2020",
            "feature_schema": "ai4i2020-v1",
            "threshold_calibration": "training_only_oof",
        })

        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
        )

        run_id = run.info.run_id

    # Register only after successful model training and CV calibration.
    model_version = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=MODEL_NAME,
        await_registration_for=120,
    )

    client = MlflowClient()

    model_version = wait_for_registration(
        client, model_version.version
    )

    version = str(model_version.version)

    client.set_model_version_tag(
        MODEL_NAME, version, "project09_role", "candidate"
    )

    client.set_model_version_tag(
        MODEL_NAME, version,
        "project09_threshold_calibration",
        "training_only_oof",
    )

    report = {
        "model_name": MODEL_NAME,
        "version": version,
        "source_run_id": run_id,
        "role": "candidate",
        "threshold": threshold,
        "training_records": len(X_train),
        "cross_validation": {
            "folds": CV_FOLDS,
            "method": "StratifiedKFold",
            "random_state": RANDOM_STATE,
            "minimum_precision": MIN_CV_PRECISION,
            "minimum_recall": MIN_CV_RECALL,
            "selected_metrics": selected_metrics,
            "threshold_results": threshold_results,
        },
        "parameters": CANDIDATE_PARAMS,
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Training CV report only. Run the formal Project 09 "
            "held-out release evaluation before export or canary."
        ),
    }

    report_dir = EVALUATION_DIR / "releases"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = (
        report_dir /
        f"training_{MODEL_NAME}_v{version}.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nCANDIDATE REGISTRATION SUCCESSFUL")
    print("Model:", MODEL_NAME)
    print("Version:", version)
    print("Run ID:", run_id)
    print("Threshold:", threshold)
    print("Training report:", report_path)
    print("\nNext: execute the formal stable-versus-candidate evaluation.")

    return report


if __name__ == "__main__":
    train_and_register_candidate()
