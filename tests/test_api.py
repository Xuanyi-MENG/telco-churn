"""Contract and regression tests for the FastAPI serving application."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from telco_churn.api import PIPELINE_PATH, app


@pytest.fixture(scope="module")
def client():
    if not PIPELINE_PATH.is_file():
        subprocess.run(
            [sys.executable, "scripts/export_serving_bundle.py"],
            check=True,
        )
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_name"] == "telco-churn"
    assert payload["model_version"] == 1


def test_predict_matches_reference_probability(client: TestClient) -> None:
    sample = json.loads(Path("examples/customer.json").read_text(encoding="utf-8"))
    response = client.post("/predict", json=sample)
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_version"] == 1
    assert payload["churn_probability"] == pytest.approx(0.54, abs=1e-6)


def test_predict_rejects_missing_required_field(client: TestClient) -> None:
    invalid_payload = {
        "tenure": 12,
        "MonthlyCharges": 69.9,
        "TotalCharges": 820.0,
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
