# TP05 Summary Report: Automated CI and DevSecOps for Telco Churn

## 1. Reproducible CI
* **Workflow path**: `.github/workflows/ci.yml`
* **Trigger events**: `pull_request` and `push` targeting the `main` branch.
* **Environment & Pinning**: Runs on `ubuntu-latest` with Python `3.12` via `astral-sh/setup-uv` and `actions/checkout` pinned to immutable full commit SHAs, enforcing least-privilege `contents: read` permissions and `uv --locked` installs.
* **Automated Checks**: Executes `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, and `uv run --locked pytest -q` (4 passed) automatically on every PR.
* **Why local pre-commit alone is insufficient**: Local git hooks can be bypassed with `--no-verify`, may fail due to OS-specific permission differences (as observed locally on Windows), and cannot enforce repository-wide merge gates. GitHub Actions provides a clean, uniform, and mandatory verification environment.
* **Why CI uses `ruff format --check` instead of `ruff format`**: CI pipelines act as read-only verifiers rather than mutating source files mid-build; `--check` exits with a non-zero code on formatting drift so developers fix formatting cleanly in their PR branch.

## 2. Regression Detection and Recovery
* **Failed CI Run URL**: `<REPLACE_WITH_FAILED_RUN_URL_FOR_COMMIT_7837944>`
* **Recovered CI Run URL**: `<REPLACE_WITH_RECOVERED_RUN_URL_FOR_COMMIT_6ffca33>`
* **Contract Broken & Fix**: In commit `7837944`, `predict_batch()` in `src/telco_churn/inference.py` was altered to return placeholder strings (`["BROKEN_OUTPUT"]`) instead of actual model predictions while keeping syntax and Ruff formatting valid. This broke the inference output contract and caused `tests/test_input_contract.py::test_supported_input_variation_succeeds` to fail with an `AssertionError`. Restoring `return pipeline.predict(validated_df)` in commit `6ffca33` resolved the failure and returned CI to green.

## 3. Dependency Vulnerability Audit (`pip-audit`)
* **Integration**: Added `pip-audit` as a dev dependency locked in `uv.lock` and executed `uv run --locked pip-audit` inside the `quality` job in `.github/workflows/ci.yml`.
* **Findings & Disposition**: `pip-audit` completed cleanly (`No known vulnerabilities found`) across all locked dependencies in `uv.lock`. If a future CVE is detected without an immediate compatible upgrade, the finding and mitigation plan should be documented rather than silently suppressing the audit failure.

## 4. Secret Scanning (`Gitleaks`)
* **CI Integration**: Configured a dedicated `secret-scan` job in `.github/workflows/ci.yml` running on a clean checkout (`ubuntu-latest`) before any virtual environment creation. It installs Gitleaks `v8.21.2` verified against its official SHA-256 checksums file and executes `gitleaks dir --redact --exit-code 1 .`.
* **Local Synthetic Marker Demonstration**: Using an external temporary directory outside the repository (`$env:TEMP`) and a custom rule matching `TP05_DEMO_[A-Z0-9]{12}`:
  * Scanning a temporary file containing the synthetic marker detected 1 leak (redacted in output) and exited with code `1`.
  * Removing the file and re-running `gitleaks dir --config ... --redact --exit-code 1` reported 0 leaks and exited with code `0`.
* **Why deleting a leaked secret from the working tree is not enough**: `gitleaks dir` only inspects the current directory snapshot. Once a secret has been committed to Git, it remains accessible in the commit history and any cloned copies; therefore, the compromised credential must be immediately revoked/rotated and Git history purged if necessary.

## 5. Automated Dependency Updates (`Dependabot`)
* **Configuration path**: `.github/dependabot.yml`
* **Monitored Ecosystems**: Configured weekly automated version update checks for both `uv` (Python packages in `/`) and `github-actions` (workflow actions in `/`).
* **Review Process for a Dependabot PR (e.g., `scikit-learn`)**:
  1. Inspect the version bump (patch/minor vs. major breaking changes) and review the upstream `scikit-learn` release notes.
  2. Verify the updated `pyproject.toml` and `uv.lock` diff to ensure transitive dependencies remain consistent.
  3. Confirm all CI gates (`ruff check`, `ruff format --check`, `pytest` model serialization/reload tests, `pip-audit`, and `gitleaks`) pass before merging.
