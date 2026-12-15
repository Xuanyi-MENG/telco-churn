# TP06 Summary Report: Model Serving with FastAPI and Docker

## 1. Frozen Model Provenance & Reference Prediction
* **Selected TP03 Run ID**: `999e968962a841a58f6cc0b8d909cf79` (`random-forest-n100-depth8`, registered model `telco-churn` version `1`).
* **Export Script**: `scripts/export_serving_bundle.py` freezes the exact scikit-learn Pipeline into `artifacts/serving/pipeline.joblib` (excluded from Git via `.gitignore`) and writes provenance metadata (model name, version, source run ID, SHA-256 digest, `classes_`, and positive-class column index) to `artifacts/serving/model_info.json`.
* **Positive Class Index & Reference Output**: `pipeline.classes_` is `[0, 1]`, so positive churn class `1` is at column index `1`. On `examples/customer.json`, the frozen pipeline outputs a reference churn probability of `0.5400000000`.

## 2. FastAPI Service Contract (`src/telco_churn/api.py`)
* **Startup Lifecycle (`lifespan`)**: Loads `artifacts/serving/pipeline.joblib` and `artifacts/serving/model_info.json` once at startup using project-root-relative paths (independent of working directory) and fails fast if either file is missing or unreadable.
* **Strict Input Validation (`CustomerRequest`)**: Uses Pydantic v2 with `extra="forbid"`, non-negative numeric bounds (`tenure >= 0`, `MonthlyCharges >= 0`, `TotalCharges >= 0` or explicit `null` handled by the pipeline's median imputer), and non-empty strings for `Contract`, `InternetService`, and `PaymentMethod`.
* **Endpoints**:
  * `GET /health` -> `{"status": "ok", "model_name": "telco-churn", "model_version": 1}`
  * `POST /predict` -> validates features via `telco_churn.inference.validate_features` and returns `{"churn_probability": <float>, "model_version": 1}`.

## 3. Local & Containerized Verification
* **Automated Contract Tests (`tests/test_api.py`)**: Verified `/health` returns HTTP `200`, `/predict` on `examples/customer.json` returns `0.54` within `1e-6` of the reference probability, and omitting required field `Contract` returns HTTP `422`. All 7 tests in `pytest -q` pass alongside `ruff check .` and `ruff format --check .`.
* **Containerization (`Dockerfile` & `.dockerignore`)**: Built on `python:3.12-slim` with pinned `ghcr.io/astral-sh/uv:0.6.6`, locked production dependencies (`uv sync --locked --no-dev`), non-root `appuser`, and `.dockerignore` excluding `.venv`, `data`, `mlartifacts`, `mlflow.db`, and test files. Verified in CI (`Docker Build & Smoke Test` job) on port `127.0.0.1:8001` with identical `/health`, `/predict`, and `422` validation results.

## 4. Reflection: Training vs. Serving Concerns & Improvements
* **Separation of Training and Serving**: Training environments prioritize experimentation, hyperparameter search, dataset access, and MLflow logging (`mlflow`, `pytest`, `ruff`), whereas serving containers minimize attack surface and startup latency by shipping only the frozen pipeline artifact, strict runtime dependencies, and non-root execution without training data or tracking server dependencies.
* **Next Production Improvements**: Add structured request/latency logging and prediction drift monitoring, expose readiness/liveness probes with batch prediction support, and publish versioned container images tagged with the Git SHA and `model_version` to a container registry.