"""Synchronize MLflow production alias with the serving release state.

Run after an API-side promotion/rollback if the Streamlit dashboard could not
update the registry alias:
    python -m ml.registry.sync_release_alias --model-name manufacturing-failure-primary

The release SQLite ledger is the source for the active serving version.
This command does not change release state; it only aligns MLflow's alias.
"""

import argparse

import mlflow
from mlflow.tracking import MlflowClient

from backend.app.core.config import settings
from backend.app.releases.store import ReleaseStore


def sync(model_name):
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
    store = ReleaseStore(settings.AUDIT_DB_PATH)
    state = store.get(model_name)
    if state is None:
        raise RuntimeError(f"No release state found for {model_name}")
    version = str(state["stable_version"])
    # Verify the registered version exists before moving the alias.
    client.get_model_version(name=model_name, version=version)
    client.set_registered_model_alias(
        name=model_name, alias="production", version=version
    )
    print(
        f"MLflow alias synchronized: {model_name} production -> v{version} "
        f"(release status={state['status']})"
    )
    return version


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default=settings.RELEASE_MODEL_NAME)
    args = parser.parse_args()
    sync(args.model_name)


if __name__ == "__main__":
    main()
