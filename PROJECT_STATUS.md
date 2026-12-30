
# Project 09 — Model Release Monitoring Infrastructure

## Project Objective

Build an MLOps infrastructure solution that supports controlled model deployment, candidate evaluation, canary traffic, monitoring, promotion, rollback, and audit traceability.

## Implementation Status

### Backend and Release Management

- FastAPI model-serving API.
- Health and readiness checks.
- Stable and candidate release management.
- Configurable canary traffic allocation.
- Release promotion and rollback.
- Prediction and release audit persistence.
- Runtime metrics exposed for Prometheus.

### Machine Learning Pipeline

- AI4I 2020 dataset download and validation.
- Stratified training and test split.
- Project 06 stable baseline imported into the Project 09 registry.
- Separate Project 09 Random Forest candidate training.
- Training-only, five-fold out-of-fold threshold calibration.
- Held-out release evaluation and validation gates.
- Versioned model exports with SHA-256 manifests.

### Monitoring and Dashboard

- Prometheus API telemetry collection.
- Grafana operational dashboards.
- Streamlit overview, release, and drift views.
- Release controls and operational evidence.
- Locust load-testing script.

### CI and Testing

GitHub Actions workflow: `.github/workflows/ci.yml`.

Latest recorded local test result:

**116 passed**

Command:

```bash
python -m pytest backend/tests ml/tests frontend/streamlit_app/tests -q
```

The last recorded run included one SQLAlchemy/MLflow deprecation warning.

## Verified Local Release Exercise

The following lifecycle was exercised in the local Project 09 environment:

1. Project 06 model version 3 initialized as stable.
2. Project 09 model version 6 introduced as a 5% canary candidate.
3. 1,000 test records replayed through the API.
4. Candidate traffic and release metrics monitored.
5. Version 6 promoted.
6. Rollback executed successfully.
7. Version 3 restored as the serving stable model.

The final observed runtime state after rollback was version 3 serving traffic.

This records the local exercise, not a preloaded release state in a fresh clone. Runtime databases and release state are excluded from Git.

## Verified Local Infrastructure

| Component | Endpoint |
|---|---|
| API | localhost:8001 |
| Prometheus | localhost:9092 |
| Grafana | localhost:3002 |
| Streamlit | localhost:8502 |

The Project 09 API readiness endpoint and Prometheus scrape target were verified locally.

## Primary Data Sources

- AI4I 2020 Predictive Maintenance Dataset — model development and validation.
- Prometheus — live API and model-serving telemetry.

GitHub Actions is CI infrastructure, not a primary data source.

## Reproducibility and Publication Notes

- Local `.env` files and secrets must not be committed.
- Model binaries, MLflow databases, release exports, and prediction logs are excluded from version control.
- A fresh checkout must prepare the dataset and required model artifacts.
- The stable bootstrap script requires the Project 06 primary artifact at `ml/artifacts/random_forest.joblib`.
- The artifact is not included in the public repository.
- Local release state and runtime databases are not bundled.

## Remaining Publication Tasks

- Review README and Project Status accuracy.
- Verify Git ignore rules and publishing file list.
- Run the full test suite.
- Review the GitHub Actions workflow.
- Review staged changes before committing.
- Push only after explicit review and approval.

No commit or push is recorded as part of this status document.
