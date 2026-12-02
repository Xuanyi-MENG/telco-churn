# telco-churn
## TP03 — Experiment Tracking & Model Registry (MLflow)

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
