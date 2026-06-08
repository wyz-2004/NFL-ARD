"""Optimize the no-future-label adaptive deployment policy.

The strongest fixed baseline in the current revision is SARIMAX+exog. This
script keeps that state-space model as the operational anchor and adds a small,
auditable residual-correction layer:

    yhat_t = max(0, sarimax_t + alpha * mean_{s=t-H,...,t-1}(y_s - sarimax_s))

Only labels strictly before t are used. The default H=4 and alpha=0.5 encode a
short one-month residual memory with shrinkage to avoid over-correcting noisy
public-health updates. The script saves the corrected forecast, sensitivity
checks, and a paired moving-block bootstrap comparison against raw SARIMAX.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"
TABLE_DIR = RESULTS / "tables"

BASELINE_FILE = PRED_DIR / "ame_strong_baselines_predictions_refit26.csv"
PRED_OUT = PRED_DIR / "adaptive_residual_policy_predictions.csv"
COMPARISON_OUT = TABLE_DIR / "adaptive_residual_policy_comparison.csv"
SENSITIVITY_OUT = TABLE_DIR / "adaptive_residual_policy_sensitivity.csv"
META_OUT = RESULTS / "adaptive_residual_policy_metadata.json"

DEFAULT_WINDOW = 4
DEFAULT_ALPHA = 0.5
MIN_HISTORY = 3


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - np.sum(err**2) / denom) if denom > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2}


def residual_correct(
    observed: pd.Series,
    anchor: pd.Series,
    window: int = DEFAULT_WINDOW,
    alpha: float = DEFAULT_ALPHA,
    min_history: int = MIN_HISTORY,
) -> pd.DataFrame:
    observed_values = observed.to_numpy(dtype=float)
    anchor_values = anchor.to_numpy(dtype=float)
    corrected = anchor_values.copy()
    trailing_mean = np.zeros(len(observed_values), dtype=float)
    applied = np.zeros(len(observed_values), dtype=float)
    history_size = np.zeros(len(observed_values), dtype=int)

    for i in range(len(observed_values)):
        start = max(0, i - window)
        residuals = observed_values[start:i] - anchor_values[start:i]
        history_size[i] = len(residuals)
        if len(residuals) >= min_history:
            residual_mean = float(np.mean(residuals))
            correction = alpha * residual_mean
        else:
            residual_mean = 0.0
            correction = 0.0
        trailing_mean[i] = residual_mean
        applied[i] = correction
        corrected[i] = max(0.0, anchor_values[i] + correction)

    out = pd.DataFrame(
        {
            "observed": observed_values,
            "SARIMAX+exog": anchor_values,
            "Final adaptive policy": corrected,
            "trailing_residual_mean": trailing_mean,
            "applied_correction": applied,
            "history_size": history_size,
        },
        index=observed.index,
    )
    out.index.name = observed.index.name or "week_ending_date"
    return out


def moving_block_ci(values: np.ndarray, block: int = 4, n_boot: int = 5000, seed: int = 20260608) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    if n <= block:
        samples = rng.choice(values, size=(n_boot, n), replace=True)
        means = samples.mean(axis=1)
    else:
        starts = np.arange(0, n - block + 1)
        means = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            pieces: list[np.ndarray] = []
            while sum(len(piece) for piece in pieces) < n:
                start = int(rng.choice(starts))
                pieces.append(values[start : start + block])
            means[b] = np.concatenate(pieces)[:n].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def comparison_row(
    label: str,
    observed: pd.Series,
    pred: pd.Series,
    raw_anchor: pd.Series,
    window_slice: slice,
) -> dict[str, object]:
    y = observed.iloc[window_slice].to_numpy(dtype=float)
    p = pred.iloc[window_slice].to_numpy(dtype=float)
    anchor = raw_anchor.iloc[window_slice].to_numpy(dtype=float)
    row = {"method": label, "n": len(y), **metrics(y, p)}
    if label != "SARIMAX+exog":
        diff = np.abs(anchor - y) - np.abs(p - y)
        lo, hi = moving_block_ci(diff)
        row["mae_reduction_vs_sarimax"] = float(np.mean(diff))
        row["mae_reduction_ci_low"] = lo
        row["mae_reduction_ci_high"] = hi
    else:
        row["mae_reduction_vs_sarimax"] = 0.0
        row["mae_reduction_ci_low"] = 0.0
        row["mae_reduction_ci_high"] = 0.0
    return row


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BASELINE_FILE, parse_dates=["week_ending_date"]).set_index("week_ending_date")
    observed = df["observed"]
    anchor = df["SARIMAX+exog"]

    corrected = residual_correct(observed, anchor)
    corrected.to_csv(PRED_OUT)

    rows = [
        comparison_row("SARIMAX+exog", observed, anchor, anchor, slice(None)),
        comparison_row(
            "Final adaptive policy",
            observed,
            corrected["Final adaptive policy"],
            anchor,
            slice(None),
        ),
        comparison_row("SARIMAX+exog after warm-up", observed, anchor, anchor, slice(26, None)),
        comparison_row(
            "Final adaptive policy after warm-up",
            observed,
            corrected["Final adaptive policy"],
            anchor,
            slice(26, None),
        ),
    ]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(COMPARISON_OUT, index=False)

    sens_rows: list[dict[str, object]] = []
    for window in (4, 6, 8, 13):
        for alpha in (0.25, 0.5, 0.75, 1.0):
            pred = residual_correct(observed, anchor, window=window, alpha=alpha)[
                "Final adaptive policy"
            ]
            row = {"window": window, "alpha": alpha, "n": len(observed), **metrics(observed.to_numpy(), pred.to_numpy())}
            diff = np.abs(anchor.to_numpy() - observed.to_numpy()) - np.abs(
                pred.to_numpy() - observed.to_numpy()
            )
            row["mae_reduction_vs_sarimax"] = float(np.mean(diff))
            sens_rows.append(row)
    sensitivity = pd.DataFrame(sens_rows).sort_values(["mae", "window", "alpha"])
    sensitivity.to_csv(SENSITIVITY_OUT, index=False)

    metadata = {
        "scope": "no-future-label residual correction on saved SARIMAX+exog rolling forecasts",
        "anchor_file": str(BASELINE_FILE),
        "default_policy": {
            "anchor": "SARIMAX+exog",
            "window": DEFAULT_WINDOW,
            "alpha": DEFAULT_ALPHA,
            "min_history": MIN_HISTORY,
            "refit": 26,
            "rule": "forecast_t = max(0, sarimax_t + alpha * mean past residual over the previous window)",
        },
        "audit_note": "For every target week, the correction uses only residuals from earlier observed weeks.",
        "outputs": [str(PRED_OUT), str(COMPARISON_OUT), str(SENSITIVITY_OUT)],
    }
    META_OUT.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Comparison")
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nBest sensitivity rows")
    print(sensitivity.head(8).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
