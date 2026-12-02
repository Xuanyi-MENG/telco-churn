import joblib
import numpy as np


def test_reload_preserves_predictions(tmp_path, fitted_pipeline, sample_features):
    artifact = tmp_path / "pipeline.joblib"
    before_preds = fitted_pipeline.predict(sample_features)
    before_probs = fitted_pipeline.predict_proba(sample_features)
    joblib.dump(fitted_pipeline, artifact)
    reloaded = joblib.load(artifact)
    assert np.array_equal(before_preds, reloaded.predict(sample_features))
    assert np.allclose(before_probs, reloaded.predict_proba(sample_features), atol=1e-9)
