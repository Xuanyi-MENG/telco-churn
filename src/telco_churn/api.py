"""FastAPI application serving the frozen Telco Churn Pipeline."""

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from telco_churn.inference import REQUIRED_FEATURES, validate_features

logger = logging.getLogger(__name__)


def _resolve_serving_dir() -> Path:
    if env_dir := os.getenv("TELCO_SERVING_DIR"):
        return Path(env_dir)
    repo_candidate = Path(__file__).resolve().parents[2] / "artifacts" / "serving"
    if repo_candidate.is_dir():
        return repo_candidate
    return Path.cwd() / "artifacts" / "serving"


SERVING_DIR = _resolve_serving_dir()
PIPELINE_PATH = SERVING_DIR / "pipeline.joblib"
MODEL_INFO_PATH = SERVING_DIR / "model_info.json"


class CustomerRequest(BaseModel):
    """Input schema matching the TP02 raw feature contract for one customer."""

    model_config = ConfigDict(extra="forbid")

    tenure: int = Field(ge=0, description="Months the customer has stayed with the company")
    MonthlyCharges: float = Field(ge=0, description="Amount charged to the customer monthly")
    TotalCharges: float | None = Field(
        default=...,
        ge=0,
        description="Total amount charged; explicit null is handled by the pipeline imputer",
    )
    Contract: str = Field(min_length=1, description="Contract term type")
    InternetService: str = Field(min_length=1, description="Customer internet service provider")
    PaymentMethod: str = Field(min_length=1, description="Customer payment method")


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_version: int


class PredictionResponse(BaseModel):
    churn_probability: float
    model_version: int


def _load_serving_bundle() -> tuple[Any, dict[str, Any], int]:
    if not PIPELINE_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen model artifact at {PIPELINE_PATH}")
    if not MODEL_INFO_PATH.is_file():
        raise FileNotFoundError(f"Missing model metadata file at {MODEL_INFO_PATH}")

    try:
        pipeline = joblib.load(PIPELINE_PATH)
        model_info = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.exception("Failed to load serving bundle from %s", SERVING_DIR)
        raise RuntimeError(f"Unreadable serving artifact in {SERVING_DIR}") from exc

    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError(f"Expected positive class 1 in pipeline.classes_, got {classes}")
    pos_index = classes.index(1)

    return pipeline, model_info, pos_index


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the frozen pipeline and manifest once on startup."""
    pipeline, model_info, pos_index = _load_serving_bundle()
    app.state.pipeline = pipeline
    app.state.model_info = model_info
    app.state.pos_index = pos_index
    logger.info(
        "Loaded model %s version %s (run_id=%s)",
        model_info.get("model_name"),
        model_info.get("model_version"),
        model_info.get("source_run_id"),
    )
    yield


app = FastAPI(
    title="Telco Churn Prediction API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and loaded model version."""
    info = app.state.model_info
    return HealthResponse(
        status="ok",
        model_name=str(info["model_name"]),
        model_version=int(info["model_version"]),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerRequest) -> PredictionResponse:
    """Predict churn probability for a single customer record."""
    row = {col: getattr(customer, col) for col in REQUIRED_FEATURES}
    raw_df = pd.DataFrame([row], columns=REQUIRED_FEATURES)
    validated_df = validate_features(raw_df)

    proba_matrix = app.state.pipeline.predict_proba(validated_df)
    churn_prob = float(proba_matrix[0, app.state.pos_index])

    return PredictionResponse(
        churn_probability=churn_prob,
        model_version=int(app.state.model_info["model_version"]),
    )
