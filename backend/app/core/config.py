"""Application configuration shared by API, ML training and release tooling."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


# backend/app/core/config.py -> repository root
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # Application
    APP_NAME: str = "Model Release Monitoring Infrastructure"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_VERSION: str = "v1"

    # MLflow development/control-plane configuration
    MLFLOW_TRACKING_URI: str = (
        f"sqlite:///{PROJECT_ROOT / 'ml' / 'tracking' / 'mlflow.db'}"
    )
    MLFLOW_EXPERIMENT_NAME: str = "manufacturing-failure-prediction"
    PROJECT09_MLFLOW_EXPERIMENT_NAME: str = "project09-model-release-monitoring"

    # Existing Project 06 model serving
    PRIMARY_MODEL_NAME: str = "random_forest"
    BACKUP_MODEL_NAME: str = "xgboost"
    PRIMARY_MODEL_PATH: str = str(
        PROJECT_ROOT / "ml" / "artifacts" / "random_forest.joblib"
    )
    BACKUP_MODEL_PATH: str = str(
        PROJECT_ROOT / "ml" / "artifacts" / "xgboost.joblib"
    )
    THRESHOLDS_PATH: str = str(
        PROJECT_ROOT / "ml" / "evaluation" / "thresholds.json"
    )
    PREDICTION_LOG_PATH: str = str(
        PROJECT_ROOT / "ml" / "prediction_log" / "predictions.db"
    )
    AUDIT_DB_PATH: str = str(
        PROJECT_ROOT / "ml" / "prediction_log" / "audit.db"
    )

    # Project 09 release management
    RELEASE_MODEL_NAME: str = "manufacturing-failure-primary"
    RELEASE_ARTIFACT_ROOT: str = str(
        PROJECT_ROOT / "ml" / "release_artifacts"
    )
    # Empty means release-changing API endpoints stay disabled. Set a strong
    # random secret in .env and pass it as X-Release-Token.
    RELEASE_CONTROL_TOKEN: str = ""
    RELEASE_MAX_CANARY_PERCENT: int = 50
    RELEASE_MIN_CANARY_REQUESTS: int = 20

    # Existing runtime reliability
    FAILOVER_COOLDOWN_SECONDS: float = 30.0
    HEALTH_CHECK_TTL_SECONDS: float = 30.0

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
