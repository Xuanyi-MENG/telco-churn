# telco-churn
## TP03 闂?Experiment Tracking & Model Registry (MLflow)

1. **Start the local MLflow Tracking Server** (Terminal 1):
   ```bash
   uv run python -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///C:/mlflow_tp03/mlflow.db --artifacts-destination C:/mlflow_tp03/mlartifacts
   ```

2. **Run tracked multi-candidate training** (Terminal 2):
   ```bash
   uv run python -m telco_churn.train
   ```

3. **Run fresh-process inference using the registered alias (`@candidate`)**:
   ```bash
   uv run python -m telco_churn.predict
   ```
   
   ## Testing and Code Quality (TP04)

### Install development dependencies
```bash
uv add --dev pytest pytest-cov ruff pre-commit
```

### Run unit tests and coverage
```bash
uv run python -m pytest -v
uv run python -m pytest --cov=telco_churn --cov-report=term-missing --cov-report=xml:coverage.xml
```

### Run linter and formatter (Ruff)
```bash
uv run python -m ruff check --fix src/telco_churn tests
uv run python -m ruff format src/telco_churn tests
```

### Install pre-commit hooks
```bash
uv run python -m pre_commit install
```

## Model Serving API & Docker (TP06)

### 1. Export the Frozen Serving Bundle
Generate `artifacts/serving/pipeline.joblib` and `artifacts/serving/model_info.json` from the selected TP03 model:

```bash
uv run --locked python scripts/export_serving_bundle.py
```

### 2. Run the FastAPI Service Locally
Start the API server on `http://localhost:8001:8000`:

```bash
uv run --locked uvicorn telco_churn.api:app --host 127.0.0.1 --port 8000
```

### 3. Build and Run the Docker Container
Build the container image and map port `8001` on the host to `8000` in the container:

```bash
docker build -t telco-churn-api:tp06 .
docker run -d --name telco-api -p 127.0.0.1:8001:8000 telco-churn-api:tp06
```

### 4. Example Requests and Responses
* **Health check (`GET /health`)**:
  ```bash
  curl http://127.0.0
  ```
  Response:
  ```json
  {"status":"ok","model_name":"telco-churn","model_version":1}
  ```

* **Prediction (`POST /predict`)**:
  ```bash
  curl -X POST http://127.0.0 \
    -H "Content-Type: application/json" \
    --data-binary @examples/customer.json
  ```
  Response:
  ```json
  {"churn_probability":0.54,"model_version":1}
  ```
