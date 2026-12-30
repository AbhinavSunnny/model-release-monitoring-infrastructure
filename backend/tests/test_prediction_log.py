"""Tests for the prediction log."""

import sqlite3
import threading

from app.monitoring.prediction_log import PredictionLogger
from app.schemas import PredictionInput


def _payload():
    return PredictionInput(
        type="M",
        air_temperature=300.0,
        process_temperature=310.0,
        rotational_speed=1500.0,
        torque=40.0,
        tool_wear=10.0,
    )


def test_log_writes_row_with_expected_fields(tmp_path):
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    logger.log(_payload())

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    row = conn.execute(
        "SELECT type, air_temperature, process_temperature, rotational_speed, "
        "torque, tool_wear, timestamp FROM predictions"
    ).fetchone()
    conn.close()

    assert row is not None
    assert row[0] == "M"
    assert row[1] == 300.0
    assert row[4] == 40.0
    assert row[5] == 10.0
    assert row[6]  # timestamp is non-empty


def test_log_retains_only_drift_relevant_columns(tmp_path):
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    logger.log(_payload())

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    columns = {row[1] for row in conn.execute("PRAGMA table_info(predictions)")}
    conn.close()

    # Preserve the original input/drift columns and extend the same durable
    # record with release-level operational evidence.
    assert {
        "id",
        "timestamp",
        "type",
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
        "served_model",
        "fallback",
        "prediction_label",
    }.issubset(columns)
    assert {
        "request_id",
        "model_version",
        "release_id",
        "release_status",
        "release_cohort",
        "probability",
        "threshold",
        "latency_seconds",
        "failure_reason",
    }.issubset(columns)


def test_log_appends_multiple_rows(tmp_path):
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    logger.log(_payload())
    logger.log(_payload())

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    conn.close()
    assert count == 2


def test_log_records_served_model_and_fallback(tmp_path):
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    logger.log(
        _payload(),
        served_model="xgboost",
        fallback=True,
        prediction_label="Normal",
    )

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    row = conn.execute(
        "SELECT served_model, fallback, prediction_label FROM predictions"
    ).fetchone()
    conn.close()

    assert row == ("xgboost", 1, "Normal")


def test_log_creates_parent_directory(tmp_path):
    path = tmp_path / "nested" / "dir" / "predictions.db"
    logger = PredictionLogger(str(path))
    logger.log(_payload())
    assert path.exists()


def test_log_writes_from_multiple_threads(tmp_path):
    # The logger is shared across the FastAPI threadpool; a shared connection
    # must not drop writes across threads (regression for the implicit-
    # transaction commit bug).
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    n_threads = 8
    n_each = 5

    def _write():
        for _ in range(n_each):
            logger.log(_payload())

    threads = [threading.Thread(target=_write) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    conn = sqlite3.connect(str(tmp_path / "predictions.db"))
    count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    conn.close()
    assert count == n_threads * n_each


def test_count_release_predictions_is_scoped_by_release_and_cohort(tmp_path):
    logger = PredictionLogger(str(tmp_path / "predictions.db"))
    logger.log(
        _payload(),
        served_model="random_forest",
        prediction_label="Normal",
        release_id="release-a",
        release_cohort="candidate",
    )
    logger.log(
        _payload(),
        served_model="random_forest",
        prediction_label="Normal",
        release_id="release-a",
        release_cohort="stable",
    )
    logger.log(
        _payload(),
        served_model="random_forest",
        prediction_label="Normal",
        release_id="release-b",
        release_cohort="candidate",
    )

    assert logger.count_release_predictions("release-a", "candidate") == 1
    assert logger.count_release_predictions("release-a", "stable") == 1
    assert logger.count_release_predictions("release-b", "candidate") == 1
    assert logger.count_release_predictions("missing", "candidate") == 0
