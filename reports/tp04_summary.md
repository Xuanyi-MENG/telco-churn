# TP04 Summary — Testing and Code Quality for Telco Churn

## 1. Automated Test Suite Mapping

All tests execute in under 0.5 seconds on a synthetic 16-row dataset without reading the full CSV, accessing a network, or starting MLflow.

| Test File & Function | What It Verifies | Real Bug It Prevents |
| :--- | :--- | :--- |
| `tests/test_input_contract.py::test_missing_required_feature_is_rejected` | Dropping a required column (`Contract`) raises a clear `ValueError` | Silent schema drift or cryptic `KeyError` deep inside scikit-learn transformers |
| `tests/test_input_contract.py::test_supported_input_variation_succeeds` | Numeric `NaN` (`TotalCharges`) and unseen categories (`Satellite-Quantum-Plan`) are handled cleanly | Production inference crashes when encountering missing billing values or newly introduced plans |
| `tests/test_prediction.py::test_probability_contract` | `predict_proba` returns shape `(N, 2)`, finite values in `[0, 1]`, rows summing to `1.0`, and positive class (`1`) lookup via `classes_` | Inverted class probabilities, NaN outputs, or non-normalized scores |
| `tests/test_persistence.py::test_reload_preserves_predictions` | Serializing the fitted `Pipeline` with `joblib.dump` and reloading via `joblib.load` preserves identical predictions and probabilities | Saving only the classifier without preprocessing steps or broken artifact serialization |

### Reflection on Test B (Unseen Categories)
Passing `test_supported_input_variation_succeeds` proves **software robustness** (the pipeline does not crash because `OneHotEncoder(handle_unknown="ignore")` encodes unseen categories as all-zero vectors), **not statistical accuracy**. Because the model never saw `"Satellite-Quantum-Plan"` during training, predictions rely solely on the remaining features rather than learned patterns for that category.

---

## 2. Regression Test Demonstration

1. **Injected Bug**: Temporarily changed `OneHotEncoder(handle_unknown="ignore", ...)` to `OneHotEncoder(handle_unknown="error", ...)` in `src/telco_churn/train.py`.
2. **Observed Failure (`uv run python -m pytest -v`)**:
   ```text
   FAILED tests/test_input_contract.py::test_supported_input_variation_succeeds
   E   ValueError: Found unknown categories ['Satellite-Quantum-Plan'] in column 1 during transform
   .venv\Lib\site-packages\sklearn\preprocessing\_encoders.py:221: ValueError
   ```
3. **Fix & Verification**: Restored `handle_unknown="ignore"` and re-ran `uv run python -m pytest -v`, confirming `4 passed in 0.34s`.

---

## 3. Linting (Ruff) & Test Coverage Analysis

### Coverage Output (`uv run python -m pytest --cov=telco_churn --cov-report=term-missing`)
```text
Name                                  Stmts   Miss  Cover   Missing
-------------------------------------------------------------------
src\telco_churn\__init__.py               2      1    50%   2
src\telco_churn\data_inspection.py       30     30     0%   1-48
src\telco_churn\inference.py             23      1    96%   25
src\telco_churn\predict.py               42     42     0%   1-64
src\telco_churn\train.py                114     85    25%   36-49, 76-267, 282
-------------------------------------------------------------------
TOTAL                                   211    159    25%
```

### Reflection on Coverage
* **What coverage proves and misses**: Line coverage confirms that code statements were executed during tests, but it **does not prove correctness** (e.g., weak assertions or untested boundary values). Third-party libraries (`.venv/`), caches, and standalone CLI entry points are excluded from unit test coverage.
* **Actionable gap identified**: In `src/telco_churn/inference.py` line 25 (`if df.empty: raise ValueError(...)`), the empty-batch guard is currently uncovered. Adding a unit test passing an empty `DataFrame` would verify this boundary condition.

---

## 4. Pre-commit Hook Verification

Configured `.pre-commit-config.yaml` with `ruff-check --fix` and `ruff-format` (Ruff `0.17.6`). After formatting `tests/test_prediction.py` and committing:

```text
ruff-check...............................................................Passed
ruff-format..............................................................Passed
[main a39c980] test: demonstrate pre-commit
 1 file changed, 12 insertions(+)
 create mode 100644 tests/test_prediction.py
```

---

## 5. Quality Gates Reflection

Even when all unit tests, Ruff rules, coverage thresholds, and pre-commit hooks pass:
* **Tests** verify code contracts on synthetic inputs, not generalization on real production data distributions.
* **Linting/Formatting** enforces consistent code style, not valid ML modeling decisions.
* **Coverage** measures executed lines, not missing business logic or edge cases.
* **Limitations**: Passing automated quality gates does **not** guarantee business usefulness (e.g., degradation under data drift), algorithmic fairness across customer subgroups, or security against data poisoning.
