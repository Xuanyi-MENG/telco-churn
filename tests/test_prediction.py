import numpy as np


def test_probability_contract(fitted_pipeline, sample_features):
    probabilities = fitted_pipeline.predict_proba(sample_features)
    assert probabilities.shape == (len(sample_features), 2)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0.0).all()
    assert (probabilities <= 1.0).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    pos_idx = list(fitted_pipeline.classes_).index(1)
    assert probabilities[:, pos_idx].shape == (len(sample_features),)
