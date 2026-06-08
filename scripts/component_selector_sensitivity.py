"""Public-data component-candidate sensitivity checks for adaptive selection.

This script builds a reproducible diagnostic candidate family (full,
no-trends, baseline-only, stage-free, concat, and simplified candidates) and
stress-tests selector hyperparameters using the same no-future-label rolling
logic used by the reproducibility pipeline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA_DIR = RESULTS / "data"
PRED_DIR = RESULTS / "predictions"
TABLE_DIR = RESULTS / "tables"

TEST_START = pd.Timestamp("2022-02-05")
TEST_END = pd.Timestamp("2025-11-29")
REFIT = int(os.environ.get("REFIT_CADENCE", "13"))


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    x = pd.DataFrame(index=df.index)
    for lag in (1, 2, 3, 4, 6, 13, 26, 52):
        x[f"y_lag{lag}"] = df["y"].shift(lag)
    for col in ("rsv_rate", "flu_rate", "covid_rate", "trend_fever", "trend_flu", "trend_covid"):
        for lag in (1, 2, 4):
            x[f"{col}_lag{lag}"] = df[col].shift(lag)
    week = df.index.isocalendar().week.astype(int)
    x["week_sin"] = np.sin(2 * np.pi * week / 52.1775)
    x["week_cos"] = np.cos(2 * np.pi * week / 52.1775)
    x["time_index"] = np.arange(len(df), dtype=float)
    y = df["y"].copy()
    valid = x.notna().all(axis=1) & y.notna()
    return x.loc[valid], y.loc[valid]


def rolling_predict(x: pd.DataFrame, y: pd.Series, test_index: pd.DatetimeIndex, factory) -> pd.Series:
    preds: dict[pd.Timestamp, float] = {}
    model = None
    for i, date in enumerate(test_index):
        if i % REFIT == 0 or model is None:
            train_mask = x.index < date
            model = factory()
            model.fit(x.loc[train_mask], y.loc[train_mask])
        preds[date] = float(model.predict(x.loc[[date]])[0])
    return pd.Series(preds)


def metric(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - np.sum(err**2) / denom) if denom > 0 else float("nan")
    return rmse, mae, r2


def adaptive_select(
    frame: pd.DataFrame,
    candidates: list[str],
    warmup: int,
    trailing_window: int,
) -> tuple[pd.Series, pd.Series]:
    preds: dict[pd.Timestamp, float] = {}
    choices: dict[pd.Timestamp, str] = {}
    start = max(warmup, trailing_window)
    for i, date in enumerate(frame.index):
        if i < start:
            continue
        hist = frame.iloc[i - trailing_window : i]
        losses = {c: np.mean(np.abs(hist[c].to_numpy() - hist["observed"].to_numpy())) for c in candidates}
        choice = min(losses, key=losses.get)
        preds[date] = float(frame.loc[date, choice])
        choices[date] = choice
    return pd.Series(preds), pd.Series(choices)


def selected_mix(choices: pd.Series) -> str:
    return "; ".join(f"{k}={v*100:.1f}%" for k, v in choices.value_counts(normalize=True).items())


def run_selector(frame: pd.DataFrame, candidates: list[str], warmup: int, window: int, setting: str, extra: dict[str, object]) -> dict[str, object]:
    pred, choices = adaptive_select(frame, candidates, warmup, window)
    y_true = frame.loc[pred.index, "observed"].to_numpy()
    rmse, mae, r2 = metric(y_true, pred.to_numpy())
    return {
        "setting": setting,
        **extra,
        "n": len(pred),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "selected_mix": selected_mix(choices),
    }


def main() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(DATA_DIR / "ame_baseline_feature_panel.csv", parse_dates=["week_ending_date"]).set_index("week_ending_date")
    x, y = make_features(panel)
    test_index = x.loc[(x.index >= TEST_START) & (x.index <= TEST_END)].index

    all_cols = list(x.columns)
    no_trend_cols = [c for c in all_cols if not c.startswith("trend_")]
    baseline_cols = [c for c in all_cols if c.startswith("y_lag") or c in {"week_sin", "week_cos", "time_index"}]
    simplified_cols = [
        "y_lag1",
        "y_lag2",
        "y_lag4",
        "y_lag13",
        "y_lag52",
        "rsv_rate_lag1",
        "flu_rate_lag1",
        "covid_rate_lag1",
        "trend_fever_lag1",
        "trend_flu_lag1",
        "trend_covid_lag1",
        "week_sin",
        "week_cos",
    ]

    ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 4, 25)))
    candidates = pd.DataFrame(index=test_index)
    candidates["observed"] = y.loc[test_index]
    candidates["Full"] = rolling_predict(x[all_cols], y, test_index, ridge)
    candidates["No trends"] = rolling_predict(x[no_trend_cols], y, test_index, ridge)
    candidates["Baseline only"] = rolling_predict(x[baseline_cols], y, test_index, ridge)
    candidates["Stage-free"] = rolling_predict(
        x[all_cols],
        y,
        test_index,
        lambda: HistGradientBoostingRegressor(max_iter=120, learning_rate=0.04, max_leaf_nodes=15, random_state=7),
    )
    candidates["Concat proxy"] = rolling_predict(
        x[simplified_cols],
        y,
        test_index,
        lambda: make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False, interaction_only=True),
            RidgeCV(alphas=np.logspace(-3, 3, 17)),
        ),
    )
    candidates["Simplified"] = rolling_predict(
        x[simplified_cols],
        y,
        test_index,
        lambda: ExtraTreesRegressor(n_estimators=250, min_samples_leaf=4, random_state=11, n_jobs=-1),
    )
    suffix = "" if REFIT == 13 else f"_refit{REFIT}"
    candidates.index.name = "week_ending_date"
    candidates.to_csv(PRED_DIR / f"component_proxy_candidate_predictions{suffix}.csv")

    rows = []
    cand_names = [c for c in candidates.columns if c != "observed"]
    for warmup in (13, 26, 39):
        rows.append(run_selector(candidates, cand_names, warmup, 26, f"warmup={warmup}", {"axis": "warmup", "warmup": warmup, "window": 26, "refit": REFIT}))
    for window in (13, 26, 39):
        rows.append(run_selector(candidates, cand_names, 26, window, f"window={window}", {"axis": "trailing_window", "warmup": 26, "window": window, "refit": REFIT}))
    sens = pd.DataFrame(rows)
    sens.to_csv(TABLE_DIR / f"component_selector_sensitivity{suffix}.csv", index=False)

    removal_rows = []
    removal_sets = {"All candidates": cand_names}
    for c in cand_names:
        removal_sets[f"without {c}"] = [k for k in cand_names if k != c]
    for label, subset in removal_sets.items():
        removal_rows.append(run_selector(candidates, subset, 26, 26, label, {"removed": "none" if label == "All candidates" else label.replace("without ", ""), "num_candidates": len(subset), "refit": REFIT}))
    removal = pd.DataFrame(removal_rows)
    removal.to_csv(TABLE_DIR / f"component_selector_candidate_removal{suffix}.csv", index=False)

    meta = {
        "scope": "public-data diagnostic candidate family for component-candidate selector sensitivity",
        "audit_note": "All selector choices are based on past rolling errors only.",
        "refit": REFIT,
    }
    (RESULTS / f"component_selector_sensitivity_metadata{suffix}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Sensitivity")
    print(sens[["setting", "n", "mae", "r2", "selected_mix"]].to_string(index=False))
    print("\nCandidate removal")
    print(removal[["setting", "n", "mae", "r2", "selected_mix"]].to_string(index=False))


if __name__ == "__main__":
    main()
