"""Validate key generated outputs and prediction-trace columns."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def require_close(label: str, actual: float, expected: float, tol: float = 0.02) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: expected {expected:.3f}, found {actual:.3f}")


def main() -> None:
    tables = ROOT / "results" / "tables"
    preds = ROOT / "results" / "predictions"

    strong = pd.read_csv(tables / "ame_strong_baselines_rolling_origin_refit26.csv")
    sarimax = strong.loc[strong["method"] == "SARIMAX+exog"].iloc[0]
    require_close("SARIMAX+exog MAE", float(sarimax["mae"]), 0.812)
    require_close("SARIMAX+exog R2", float(sarimax["r2"]), 0.931)

    policy = pd.read_csv(tables / "adaptive_residual_policy_comparison.csv")
    final = policy.loc[policy["method"] == "Final adaptive policy"].iloc[0]
    require_close("Final adaptive policy MAE", float(final["mae"]), 0.687)
    require_close("Final adaptive policy R2", float(final["r2"]), 0.942)
    require_close("Final adaptive policy MAE reduction", float(final["mae_reduction_vs_sarimax"]), 0.125)

    pred = pd.read_csv(preds / "adaptive_residual_policy_predictions.csv")
    required_cols = {
        "week_ending_date",
        "observed",
        "SARIMAX+exog",
        "Final adaptive policy",
        "trailing_residual_mean",
        "applied_correction",
        "history_size",
    }
    missing = required_cols.difference(pred.columns)
    if missing:
        raise AssertionError(f"Missing prediction columns: {sorted(missing)}")
    if pred[["observed", "SARIMAX+exog", "Final adaptive policy"]].isna().any().any():
        raise AssertionError("Prediction trace contains missing values.")

    print("Validation passed.")
    print(f"Rows in final per-week prediction trace: {len(pred)}")


if __name__ == "__main__":
    main()
