
# Project 09 — Model Release Monitoring Infrastructure

An MLOps infrastructure project for controlled machine-learning model releases, candidate validation, canary deployment, operational monitoring, promotion, rollback, and audit traceability.

## 1. Problem Statement

Deploying a new model directly into production can introduce prediction errors, latency regressions, and operational instability.

This project provides a controlled release lifecycle that enables teams to validate candidate models, gradually route traffic, monitor performance, promote approved versions, and roll back when necessary.

## 2. Primary Data Sources

### AI4I 2020 Predictive Maintenance Dataset

Used for model training, evaluation, and release validation.

Six model input features:
- Type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

Target: `Machine failure`.

### Prometheus

Collects live API and model-serving telemetry from the FastAPI `/metrics` endpoint. It supports monitoring prediction traffic, latency, errors, model availability, and release traffic.

Prometheus is an operational telemetry source, not a second ML training dataset.

GitHub Actions provides CI automation and is not a primary data source.

## 3. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| API | FastAPI |
| Machine Learning | scikit-learn, Random Forest, XGBoost |
| Experiment Tracking | MLflow |
| Runtime Persistence | SQLite |
| Metrics | Prometheus |
| Monitoring Dashboard | Grafana |
| User Interface | Streamlit |
| Containerization | Docker, Docker Compose |
| CI | GitHub Actions |
| Testing | Pytest, Locust |

## 4. Core Capabilities

- Version-aware model serving.
- Stable and candidate model management.
- Model evaluation and validation gates.
- Configurable canary traffic allocation.
- Candidate prediction and latency monitoring.
- Controlled model promotion and rollback.
- API health and readiness checks.
- Prediction and release audit records.
- Prometheus telemetry and Grafana dashboards.
- Streamlit operational dashboard.

## 5. Repository Structure

```text
backend/                  FastAPI service and release management
frontend/streamlit_app/   Streamlit dashboard
infrastructure/
  grafana/                Grafana dashboards and data sources
  prometheus/             Prometheus configuration and alerts
ml/
  data/                   Dataset download and processing
  preprocessing/          Data validation and train/test split
  training/               Model training
  evaluation/             Model evaluation and validation
  registry/               Model registration and export
  drift/                  Feature drift analysis
  tracking/               MLflow configuration
.github/workflows/        CI workflow
Dockerfile
docker-compose.yml
requirements.txt
requirements-dev.txt
locustfile.py
```

## 6. Local Setup

Requirements:
- Python 3.11
- Docker Desktop for containerized services

Create the environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

Create a local environment file:

```bash
cp .env.example .env
```

Configure strong values for `RELEASE_CONTROL_TOKEN` and `GRAFANA_ADMIN_PASSWORD`. The Streamlit release-control token must match the API token.

## 7. Dataset Preparation

Run from the repository root:

```bash
python -m ml.data.download_dataset
python -m ml.preprocessing.validate_data
python -m ml.preprocessing.split_data
```

The preprocessing pipeline creates an 80/20 stratified training and test split.

## 8. Model Preparation

Model binaries, MLflow databases, release exports, and runtime prediction databases are intentionally excluded from Git.

A fresh checkout therefore requires model artifacts and MLflow state to be prepared before serving can become ready.

The initial stable baseline is based on the Project 06 primary model. The bootstrap script expects:

`ml/artifacts/random_forest.joblib`

Restore that artifact before running:

```bash
python -m ml.registry.bootstrap_project06_stable
```

Project 09 candidate training is performed separately:

```bash
python -m ml.training.train_release_candidate
```

Candidate threshold calibration uses five-fold stratified out-of-fold predictions from the training split. The held-out test split is reserved for formal release evaluation.

A candidate must pass formal evaluation and validation gates before it can be exported.

Example export command:

```bash
python -m ml.registry.export_model_version \
  --version <registered-version> \
  --role <stable-or-candidate>
```

Versioned exports are treated as immutable.

## 9. Run the Infrastructure

After preparing the required model artifacts and environment configuration:

```bash
docker compose up -d --build
docker compose ps
```

Project 09 service endpoints:

| Service | URL |
|---|---|
| FastAPI | http://localhost:8001 |
| API documentation | http://localhost:8001/docs |
| Readiness | http://localhost:8001/ready |
| Prometheus | http://localhost:9092 |
| Grafana | http://localhost:3002 |

Start the Streamlit dashboard separately:

```bash
streamlit run frontend/streamlit_app/app.py \
  --server.address 127.0.0.1 \
  --server.port 8502
```

Dashboard: http://localhost:8502

## 10. Testing

Run the complete test suite:

```bash
python -m pytest backend/tests ml/tests frontend/streamlit_app/tests -q
```

The latest recorded local verification was 116 passing tests. Test results may change as the codebase evolves.

## 11. Release Lifecycle

1. Register and validate a candidate model.
2. Initialize the stable release.
3. Route a controlled percentage of traffic to the candidate.
4. Monitor prediction traffic, latency, errors, and release health.
5. Review release evidence and promote the candidate.
6. Roll back to the previous stable version when required.
7. Preserve release and prediction audit records.

## 12. Important Notes

- Project 06 supplies the initial stable model baseline.
- Project 09 trains a separate candidate model.
- Prometheus monitors live serving telemetry; it does not provide training data.
- Drift results from replayed test data do not establish live factory sensor performance.
- Runtime databases, release state, local secrets, and model binaries are not bundled in this repository.
- A fresh clone requires model artifact preparation before the complete serving workflow is operational.
