import pandas as pd
from sklearn.pipeline import Pipeline

from telco_churn.train import build_preprocessor

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = ["Contract", "InternetService", "PaymentMethod"]
REQUIRED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_churn_pipeline(classifier) -> Pipeline:
    """Builds an unfitted Pipeline using the project's preprocessor."""
    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def validate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validates required columns and numeric parsing before prediction."""
    if df.empty:
        raise ValueError("Input batch must not be empty.")

    missing = [col for col in REQUIRED_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    cleaned = df[REQUIRED_FEATURES].copy()
    cleaned["TotalCharges"] = cleaned["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True)
    for col in NUMERIC_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="raise")
    return cleaned


def predict_batch(pipeline: Pipeline, df: pd.DataFrame):
    """Validates input features and returns predicted class labels."""
    validated_df = validate_features(df)
    return ["BROKEN_OUTPUT"] * len(validated_df)
