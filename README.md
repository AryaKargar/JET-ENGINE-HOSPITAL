# Jet Engine Hospital

An educational predictive-maintenance project using NASA's C-MAPSS turbofan simulation data. It combines a machine-learning notebook with a Streamlit dashboard for exploring remaining useful life (RUL), failure-horizon probabilities, and anomaly signals.

[Notebook](Jet_Engine_Hospital.ipynb) · [Technical report](Jet_Engine_Hospital_Technical_Report.pdf) · [Hosted demo](https://jet-engine-hospital-aryakargar.streamlit.app/)

## What is implemented

| Dataset | Notebook | Dashboard with the current exported artifacts |
| --- | --- | --- |
| FD001 — one operating condition | RUL regression, engine-grouped cross-validation and hyperparameter search, failure-horizon classification, anomaly detection, interval calibration, and early-warning analysis | RUL, available classifiers and anomaly detectors, interval estimates, and a rule-based recommendation |
| FD002 — six operating conditions | Operating-regime clustering and per-regime sensor normalization, RUL regression, and validation of failure-horizon classifiers | RUL-only with the current exports; classifiers, anomaly detectors, and calibrated intervals are not exported for this dataset |

The dashboard loads saved models; it does not train them. It adapts its controls to the artifacts available for each dataset.

## Recorded evaluation

These numbers are the **saved outputs in the committed notebook**, evaluated at the last observed cycle of each official test engine. A clean Python 3.11 artifact check reproduced MAE and RMSE for all 359 official test engines; [validation details](VALIDATION.md) distinguish this inference check from retraining.

| Dataset | Test engines | RUL MAE (cycles) | RUL RMSE (cycles) | R² |
| --- | --- | --- | --- | --- |
| FD001 | 100 | 12.86 | 17.86 | 0.8152 |
| FD002 | 259 | 19.14 | 27.90 | 0.7308 |

FD001's recorded interval coverage is **87.0% against a nominal 90% target**. Coverage is empirical, not a guarantee. The notebook and report contain the wider model comparisons and evaluation details.

## Normalization comparison

![Recorded FD002 validation MAE for global and condition-aware normalization](artifacts_fd002/global_vs_regime_mae.png)

This saved notebook figure compares validation MAE under different normalization choices. Official test results are listed separately above.

## Run the dashboard locally

Prerequisites: Python **3.11**, Git, and Git LFS. The deployment configuration requests Python 3.11; the notebook records a different original kernel version.

```bash
git clone https://github.com/AryaKargar/JET-ENGINE-HOSPITAL.git
cd JET-ENGINE-HOSPITAL
git lfs install
git lfs pull
python3.11 -m venv .venv-local
source .venv-local/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate the environment with `.venv-local\Scripts\activate`.

Run from the repository root so the relative data and model paths resolve. Download the LFS objects before launching: `artifacts_v2/` and `artifacts_fd002/` use Git LFS, including their JSON and CSV files. A file beginning with `version https://git-lfs.github.com/spec/v1` is a pointer, not the actual artifact.

Optional environment variables:

| Variable | Default |
| --- | --- |
| `DATA_DIR` | `./cmapss_data` |
| `FD001_ARTIFACT_DIR` | `./artifacts_v2` |
| `FD002_ARTIFACT_DIR` | `./artifacts_fd002` |

If a dataset cannot load, the app displays the load error. Check LFS downloads, paths, and the pinned dependency versions first. The hosted demo may need to wake up; availability is separate from the local setup.

## Validate the saved artifacts

From the repository root, after installing the dependencies and downloading LFS objects:

```bash
python scripts/validate_artifacts.py
```

This loads the real exported models, compares MAE/RMSE with the recorded results, and checks representative inference cases for both datasets. It rejects estimator-version mismatches and does not retrain models. `requirements-lock.txt` records the macOS ARM64 Python 3.11 environment used for validation; other platforms need compatible package builds. The saved estimators record scikit-learn 1.9.0, now matched in `requirements.txt`.

## Repository guide

- `app.py` — dataset loading, causal rolling features, saved-model inference, and dashboard.
- `Jet_Engine_Hospital.ipynb` — training, model selection, plots, and saved evaluation outputs.
- `artifacts_v2/` — FD001 models, metadata, figures, and evaluation exports.
- `artifacts_fd002/` — FD002 regime normalization, RUL model, and result exports.
- `cmapss_data/` — dataset files and the supplied data documentation.
- `requirements.txt` — pinned dashboard dependencies.

To explore training, open the notebook in a separately configured Jupyter environment. The dashboard requirements do not install Jupyter. The notebook reads the included data and writes artifacts to the same directories; model search can take substantial time. Retraining has not been validated by these documentation changes.

## Scope and limitations

- This is a simulation-based learning project, not an aircraft maintenance system.
- FD003 and FD004 data are present, but the notebook and dashboard focus on FD001 and FD002.
- FD002's notebook classification results do not imply those classifiers are deployed in the dashboard.
- The notebook derives the interval width from a separate calibration model and applies it to the final point model. The observed coverage should not be described as a formal coverage guarantee for the deployed model.
- Dashboard anomaly percentiles are relative to the selected engine's history through the selected cycle. They should not be assumed identical to every notebook evaluation reference.
- The original notebook kernel differs from the validated inference environment. Full training, interval calibration, and classification evaluation have not been independently rerun.

## Data and license

C-MAPSS data provenance and format are described in [the supplied dataset README](cmapss_data/readme.txt). The repository includes an [MIT license](LICENSE); that file does not establish licensing terms for externally sourced data.
