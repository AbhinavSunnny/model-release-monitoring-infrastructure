"""Isolated, portable MLflow experiment setup for Project 09.

The supplied Project 06 MLflow database contains historical absolute artifact
locations that may point to a different machine. Project 09 does not rewrite
those records. This helper creates a separate experiment whose artifact store
is inside the current repository's ml/tracking directory.
"""

from pathlib import Path
from urllib.parse import unquote, urlparse

import mlflow
from mlflow.tracking import MlflowClient

from ml.common import PROJECT_ROOT
from backend.app.core.config import settings


def configure_project09_mlflow():
    tracking_uri = settings.MLFLOW_TRACKING_URI
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    experiment_name = settings.PROJECT09_MLFLOW_EXPERIMENT_NAME
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        artifact_dir = (
            PROJECT_ROOT / "ml" / "tracking" / "artifacts" / "project09"
        ).resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        experiment_id = client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_dir.as_uri(),
        )
    else:
        experiment_id = experiment.experiment_id
        artifact_uri = experiment.artifact_location
        parsed = urlparse(artifact_uri)
        expected_root = (
            PROJECT_ROOT / "ml" / "tracking" / "artifacts" / "project09"
        ).resolve()
        if parsed.scheme != "file":
            raise RuntimeError(
                "Project 09 MLflow experiment must use a local file artifact store; "
                f"found {artifact_uri!r}. Set PROJECT09_MLFLOW_EXPERIMENT_NAME "
                "to a new experiment name to create a portable store."
            )
        stored_root = Path(unquote(parsed.path)).resolve()
        if stored_root != expected_root:
            raise RuntimeError(
                "The existing Project 09 MLflow experiment points to a different "
                f"artifact root ({stored_root}). It is not rewritten automatically. "
                "Set PROJECT09_MLFLOW_EXPERIMENT_NAME to a new experiment name "
                "to create a portable store."
            )
        stored_root.mkdir(parents=True, exist_ok=True)

    mlflow.set_experiment(experiment_name)
    return experiment_id
