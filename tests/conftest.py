import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from telco_churn.inference import build_churn_pipeline


@pytest.fixture
def sample_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenure": list(range(1, 17)),
            "MonthlyCharges": [
                29.85,
                56.95,
                53.85,
                42.30,
                70.70,
                99.65,
                89.10,
                65.20,
                45.00,
                75.50,
                105.00,
                35.25,
                80.10,
                60.00,
                110.50,
                50.40,
            ],
            "TotalCharges": [
                29.85,
                1889.50,
                108.15,
                1840.75,
                151.65,
                5980.00,
                712.80,
                2347.20,
                90.00,
                1359.00,
                5775.00,
                211.50,
                3364.20,
                900.00,
                7735.00,
                252.00,
            ],
            "Contract": [
                "Month-to-month",
                "One year",
                "Month-to-month",
                "Two year",
                "Month-to-month",
                "Two year",
                "Month-to-month",
                "One year",
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
                "Two year",
                "One year",
                "Two year",
                "Month-to-month",
            ],
            "InternetService": [
                "DSL",
                "DSL",
                "DSL",
                "No",
                "Fiber optic",
                "Fiber optic",
                "Fiber optic",
                "DSL",
                "No",
                "Fiber optic",
                "Fiber optic",
                "DSL",
                "Fiber optic",
                "DSL",
                "Fiber optic",
                "No",
            ],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Electronic check",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check",
                "Mailed check",
                "Electronic check",
                "Bank transfer (automatic)",
                "Mailed check",
                "Credit card (automatic)",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
            ],
        }
    )


@pytest.fixture
def sample_target() -> np.ndarray:
    return np.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1])


@pytest.fixture
def fitted_pipeline(sample_features, sample_target):
    clf = LogisticRegression(max_iter=1000, random_state=42)
    pipeline = build_churn_pipeline(clf)
    pipeline.fit(sample_features, sample_target)
    return pipeline
