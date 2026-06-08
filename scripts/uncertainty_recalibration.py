"""Run past-only uncertainty recalibration experiments.

This script uses the public-data rolling prediction traces available in
results/predictions to test deployable recalibration mechanics:

- standard rolling absolute-residual conformal;
- normalized conformal residuals with a past-only residual scale;
- rolling residual stratification by predicted burden;
- a quantile residual head trained only on past residual features.

All outputs are saved under results/.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "predictions"
TABLE_DIR = ROOT / "results" / "tables"

WARMUP = 24
SCALE_WINDOW = 13
STRAT_MIN = 18
LEVELS = (0.80, 0.95)


def finite_sample_quantile(values: np.ndarray, level: float) -> float:
    """Conformal quantile using ceil((n+1) * level) order statistic."""
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) == 0:
        return float("nan")
    clean.sort()
    k = int(math.ceil((len(clean) + 1) * level))
    k = min(max(k, 1), len(clean))
    return float(clean[k - 1])


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, level: float) -> np.ndarray:
    alpha = 1.0 - level
    width = hi - lo
    lower_penalty = (2.0 / alpha) * (lo - y) * (y < lo)
    upper_penalty = (2.0 / alpha) * (y - hi) * (y > hi)
    return width + lower_penalty + upper_penalty


def past_scale(abs_err: np.ndarray, i: int, window: int = SCALE_WINDOW) -> float:
    start = max(0, i - window)
    hist = abs_err[start:i]
    if len(hist) == 0:
        return 1.0
    return float(max(np.median(hist), 0.05))


def feature_row(dates: pd.Series, observed: np.ndarray, pred: np.ndarray, i: int) -> np.ndarray:
    date = pd.Timestamp(dates.iloc[i])
    week = int(date.isocalendar().week)
    lag_y = observed[i - 1] if i > 0 else observed[i]
    lag_pred = pred[i - 1] if i > 0 else pred[i]
    pred_delta = pred[i] - lag_pred
    return np.array(
        [
            pred[i],
            lag_y,
            abs(pred_delta),
            np.sin(2 * np.pi * week / 52.0),
            np.cos(2 * np.pi * week / 52.0),
        ],
        dtype=float,
    )


def evaluate_intervals(df: pd.DataFrame, model_name: str, pred_col: str) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    dates = pd.to_datetime(df["week_ending_date"])
    y = df["observed"].to_numpy(dtype=float)
    pred = df[pred_col].to_numpy(dtype=float)
    abs_err = np.abs(y - pred)
    rows: list[dict[str, object]] = []
    interval_rows: list[dict[str, object]] = []

    for level in LEVELS:
        for i in range(WARMUP, len(df)):
            hist = np.arange(0, i)
            current_scale = past_scale(abs_err, i)

            # Standard rolling absolute-residual conformal.
            q_standard = finite_sample_quantile(abs_err[hist], level)

            # Normalized residual score: |e_i| / past residual scale_i.
            score_values = []
            for j in hist:
                s_j = past_scale(abs_err, j)
                score_values.append(abs_err[j] / s_j)
            q_norm = finite_sample_quantile(np.asarray(score_values), level) * current_scale

            # Stratify by current predicted burden using only past predictions.
            past_pred = pred[hist]
            tertiles = np.quantile(past_pred, [1 / 3, 2 / 3])
            bins = np.digitize(past_pred, tertiles, right=False)
            current_bin = int(np.digitize([pred[i]], tertiles, right=False)[0])
            same_bin = hist[bins == current_bin]
            if len(same_bin) < STRAT_MIN:
                same_bin = hist
            q_strat = finite_sample_quantile(abs_err[same_bin], level)

            # Quantile residual head trained only on past residual features.
            if len(hist) >= WARMUP:
                x_train = np.vstack([feature_row(dates, y, pred, j) for j in hist[1:]])
                y_train = abs_err[hist[1:]]
                x_test = feature_row(dates, y, pred, i).reshape(1, -1)
                qrh = GradientBoostingRegressor(
                    loss="quantile",
                    alpha=level,
                    n_estimators=120,
                    max_depth=2,
                    min_samples_leaf=8,
                    random_state=13,
                )
                qrh.fit(x_train, y_train)
                q_head = float(max(qrh.predict(x_test)[0], 0.05))
            else:
                q_head = q_standard

            half_widths = {
                "standard": q_standard,
                "normalized": q_norm,
                "stratified": q_strat,
                "quantile_head": q_head,
            }
            for method, half_width in half_widths.items():
                lo = max(0.0, pred[i] - half_width)
                hi = pred[i] + half_width
                interval_rows.append(
                    {
                        "model": model_name,
                        "method": method,
                        "level": int(round(level * 100)),
                        "week_ending_date": dates.iloc[i].date().isoformat(),
                        "observed": y[i],
                        "prediction": pred[i],
                        "lower": lo,
                        "upper": hi,
                        "width": hi - lo,
                        "covered": int(lo <= y[i] <= hi),
                        "interval_score": interval_score(
                            np.asarray([y[i]]),
                            np.asarray([lo]),
                            np.asarray([hi]),
                            level,
                        )[0],
                    }
                )

        method_frame = pd.DataFrame([r for r in interval_rows if r["model"] == model_name and r["level"] == int(round(level * 100))])
        for method, g in method_frame.groupby("method", sort=False):
            rows.append(
                {
                    "model": model_name,
                    "method": method,
                    "nominal": int(round(level * 100)),
                    "n": int(len(g)),
                    "empirical_coverage": 100.0 * float(g["covered"].mean()),
                    "mean_width": float(g["width"].mean()),
                    "interval_score": float(g["interval_score"].mean()),
                }
            )

    return rows, interval_rows


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    component = pd.read_csv(PRED_DIR / "component_proxy_candidate_predictions.csv")
    strong = pd.read_csv(PRED_DIR / "ame_strong_baselines_predictions.csv")

    summary: list[dict[str, object]] = []
    intervals: list[dict[str, object]] = []

    for frame, model_name, pred_col in [
        (component, "Full two-stage proxy", "Full"),
        (strong, "SARIMAX+exog", "SARIMAX+exog"),
    ]:
        rows, interval_rows = evaluate_intervals(frame, model_name, pred_col)
        summary.extend(rows)
        intervals.extend(interval_rows)

    summary_df = pd.DataFrame(summary)
    interval_df = pd.DataFrame(intervals)

    summary_df.to_csv(TABLE_DIR / "uncertainty_recalibration.csv", index=False)
    interval_df.to_csv(PRED_DIR / "recalibrated_intervals.csv", index=False)

    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Saved: {TABLE_DIR / 'uncertainty_recalibration.csv'}")
    print(f"Saved: {PRED_DIR / 'recalibrated_intervals.csv'}")


if __name__ == "__main__":
    main()
