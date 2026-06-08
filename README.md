# Respiratory Hospitalization Forecasting

Open-source utilities for rolling-origin respiratory hospitalization
forecasting with public CDC RESP-NET data and Google Trends signals.

Evaluation outputs use RMSE, MAE, and R2 for the AME rolling-origin task. The
residual-correction bootstrap reports MAE reduction relative to the raw
SARIMAX+exog anchor.

## Repository Layout

```text
data/raw/        Raw public-data CSV caches
docs/            Data-source notes
scripts/         Data processing, forecasting, calibration, and validation code
requirements.txt Python dependencies
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts\06_reproduce_all.py --use-cache
```

`--use-cache` reads the raw CSV files in `data/raw/`. Omit the flag to refresh
CDC RESP-NET and Google Trends data from their public interfaces.

## Pipeline

| Step | Script | Purpose |
|---|---|---|
| 0 | `scripts/00_download_public_data.py` | Download or load raw CDC RESP-NET and Google Trends data. |
| 1 | `scripts/01_build_rolling_splits.py` | Build lagged features and rolling-origin split manifest. |
| 2 | `scripts/02_train_sarimax_exog.py` | Train/evaluate SARIMAX+exog and companion baselines. |
| 3 | `scripts/component_selector_sensitivity.py` | Generate diagnostic candidate forecasts and selector sensitivity tables. |
| 4 | `scripts/selector_robustness.py` | Stress-test warm-up, trailing-window, cadence, and candidate-set choices. |
| 5 | `scripts/03_apply_residual_correction.py` | Apply past-only residual correction to the SARIMAX+exog anchor. |
| 6 | `scripts/04_bootstrap_ci.py` | Compute paired moving-block bootstrap confidence intervals for MAE reduction. |
| 7 | `scripts/05_conformal_recalibration.py` | Run past-only interval recalibration experiments. |
| 8 | `scripts/07_validate_outputs.py` | Check key generated outputs and prediction-trace columns. |

## Generated Outputs

Running the pipeline creates:

- `results/data/`: processed feature panels;
- `results/splits/`: rolling-origin manifests;
- `results/predictions/`: per-week prediction traces;
- `results/tables/`: metric, sensitivity, bootstrap, and calibration tables;
- `results/*.json`: run metadata.
