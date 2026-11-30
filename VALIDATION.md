# Saved artifact validation

Validated on 1 December 2026 using Python 3.11 on macOS ARM64. The deployed inference code was used with the existing models and dataset files; models were not retrained.

## Reproduced RUL results

| Dataset | Official test engines | MAE in cycles | RMSE in cycles |
| --- | --- | --- | --- |
| FD001 | 100 | 12.86213700935729 | 17.86300706308452 |
| FD002 | 259 | 19.13836119369076 | 27.90374803891422 |

Predictions use the last observed cycle of each engine and the matching official RUL target file. The validation command checks finite predictions, compares these metrics with the committed result exports to an absolute tolerance of 0.000001, and runs the first and last engine of each dataset through the recommendation function.

Both datasets loaded. FD001 includes the saved classifiers and anomaly models; FD002 uses RUL only. Local browser inspection also displayed the FD001 multi-signal view and the FD002 view with unavailable signals explicitly labeled.

## Environment and integrity

- The saved scikit-learn estimators record version **1.9.0**. The previous 1.4.2 pin produced version warnings; the current requirement matches the artifacts. The final validation rejects estimator-version warnings.
- Other direct versions: numpy 1.26.4, pandas 2.2.3, joblib 1.4.2, matplotlib 3.9.2, and Streamlit 1.39.0. Transitive versions are recorded in requirements-lock.txt.
- Twenty-nine materialized Git LFS artifact files were checked against their recorded SHA-256 object IDs, excluding the unrelated OS metadata file removed by the cleanup.
- The original training environment is not reconstructed by this inference check. Package builds and numerical behavior on other platforms require their own validation.

## Repeat

After following the README setup and downloading LFS objects, run:

```bash
python scripts/validate_artifacts.py
```

Only load model artifacts from a trusted source. Scikit-learn's [model persistence documentation](https://scikit-learn.org/stable/model_persistence.html) explains version compatibility and the executable nature of pickle-based formats.

The R² values, interval coverage, classification scores, tuning procedure and training results remain the recorded notebook results. This check does not re-estimate those results or establish guarantees for maintenance decisions.
