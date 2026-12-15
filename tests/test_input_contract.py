import numpy as np
import pytest

from telco_churn.inference import predict_batch


def test_missing_required_feature_is_rejected(fitted_pipeline, sample_features):
    broken = sample_features.drop(columns=["Contract"])
    with pytest.raises(ValueError, match="Missing required features"):
        predict_batch(fitted_pipeline, broken)


def test_supported_input_variation_succeeds(fitted_pipeline, sample_features):
    modified = sample_features.copy()
    modified.loc[0, "TotalCharges"] = np.nan
    modified.loc[1, "InternetService"] = "Satellite-Quantum-Plan"
    preds = predict_batch(fitted_pipeline, modified)
    assert len(preds) == len(modified)
    assert set(preds).issubset({0, 1})
