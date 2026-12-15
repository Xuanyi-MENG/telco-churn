"""Freeze the selected TP03 Pipeline and record metadata & reference prediction."""

import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from telco_churn.inference import validate_features

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "telco-churn"
MODEL_VERSION = 1
SOURCE_RUN_ID = "999e968962a841a58f6cc0b8d909cf79"
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
FALLBACK_LOCAL_ARTIFACT = Path("src/telco_churn/final_pipeline.joblib")

OUT_DIR = Path("artifacts/serving")
PIPELINE_PATH = OUT_DIR / "pipeline.joblib"
INFO_PATH = OUT_DIR / "model_info.json"
SAMPLE_PATH = Path("examples/customer.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        pipeline = mlflow.sklearn.load_model(MODEL_URI)
        provenance_source = MODEL_URI
    except Exception:
        pipeline = joblib.load(FALLBACK_LOCAL_ARTIFACT)
        provenance_source = str(FALLBACK_LOCAL_ARTIFACT).replace("\\", "/")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH)

    classes = list(pipeline.classes_)
    pos_index = classes.index(1)

    sample_data = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    sample_df = validate_features(pd.DataFrame([sample_data]))
    proba = float(pipeline.predict_proba(sample_df)[0, pos_index])

    model_info = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "model_uri": MODEL_URI,
        "source_run_id": SOURCE_RUN_ID,
        "run_name": "random-forest-n100-depth8",
        "provenance_source": provenance_source,
        "artifact_sha256": _sha256(PIPELINE_PATH),
        "classes": [int(c) for c in classes],
        "positive_class_index": pos_index,
        "reference_sample": str(SAMPLE_PATH).replace("\\", "/"),
        "reference_churn_probability": proba,
    }
    INFO_PATH.write_text(json.dumps(model_info, indent=2) + "\n", encoding="utf-8")

    print(f"Exported pipeline to {PIPELINE_PATH}")
    print(f"Classes: {classes} | Positive class (1) index: {pos_index}")
    print(f"Reference churn probability for {SAMPLE_PATH}: {proba:.10f}")


if __name__ == "__main__":
    main()
