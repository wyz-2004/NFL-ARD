"""Run additional strong rolling-origin baselines for the AME target.

The script downloads public CDC RESP-NET data and Google Trends keyword
signals, reconstructs lagged one-step features, and evaluates stronger
time-series / machine-learning baselines under the same deployment-style
rolling calendar used by the reproducibility pipeline.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pytrends.request import TrendReq
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DATA_DIR = OUT / "data"
TABLE_DIR = OUT / "tables"
PRED_DIR = OUT / "predictions"

CDC_ENDPOINT = "https://data.cdc.gov/resource/kvib-3txy.json"
TEST_START = pd.Timestamp("2022-02-05")
TEST_END = pd.Timestamp("2025-11-29")
REFIT = int(os.environ.get("REFIT_CADENCE", "13"))
USE_CACHED_DATA = os.environ.get("USE_CACHED_DATA", "0") == "1"


@dataclass
class BaselineResult:
    method: str
    refit: int
    rmse: float
    mae: float
    r2: float
    n: int


def ensure_dirs() -> None:
    for path in (DATA_DIR, TABLE_DIR, PRED_DIR):
        path.mkdir(parents=True, exist_ok=True)


def download_respnet() -> pd.DataFrame:
    wide_cache = DATA_DIR / "ame_respnet_weekly_wide.csv"
    if USE_CACHED_DATA and wide_cache.exists():
        wide = pd.read_csv(wide_cache, parse_dates=["week_ending_date"]).set_index("week_ending_date")
        wide = wide.sort_index().asfreq("W-SAT")
        return wide.loc[:TEST_END]

    params = {
        "$select": "week_ending_date,surveillance_network,weekly_rate",
        "$where": (
            "age_group='Overall' AND sex='Overall' AND race_ethnicity='Overall' "
            "AND site='Overall' AND rate_type='Observed' "
            "AND surveillance_network in('Combined','RSV-NET','FluSurv-NET','COVID-NET')"
        ),
        "$limit": 50000,
        "$order": "week_ending_date",
    }
    resp = requests.get(CDC_ENDPOINT, params=params, timeout=60)
    resp.raise_for_status()
    rows = resp.json()
    raw = pd.DataFrame(rows)
    if raw.empty:
        raise RuntimeError("CDC RESP-NET query returned no rows.")
    raw["week_ending_date"] = pd.to_datetime(raw["week_ending_date"])
    raw["weekly_rate"] = pd.to_numeric(raw["weekly_rate"], errors="coerce")
    raw.to_csv(DATA_DIR / "cdc_respnet_overall_observed.csv", index=False)
    wide = raw.pivot_table(
        index="week_ending_date",
        columns="surveillance_network",
        values="weekly_rate",
        aggfunc="mean",
    ).sort_index()
    wide = wide.rename(
        columns={
            "Combined": "y",
            "RSV-NET": "rsv_rate",
            "FluSurv-NET": "flu_rate",
            "COVID-NET": "covid_rate",
        }
    )
    wide = wide.asfreq("W-SAT")
    wide[["rsv_rate", "flu_rate", "covid_rate"]] = wide[
        ["rsv_rate", "flu_rate", "covid_rate"]
    ].interpolate(limit_direction="both")
    wide = wide.loc[:TEST_END]
    wide.to_csv(DATA_DIR / "ame_respnet_weekly_wide.csv")
    return wide


def download_trends(index: pd.DatetimeIndex) -> pd.DataFrame:
    weekly_cache = DATA_DIR / "google_trends_us_weekly_interpolated.csv"
    if USE_CACHED_DATA and weekly_cache.exists():
        weekly = pd.read_csv(weekly_cache, parse_dates=["week_ending_date"]).set_index("week_ending_date")
        return weekly.reindex(index).ffill().bfill()

    cache = DATA_DIR / "google_trends_us_monthly.csv"
    if cache.exists():
        monthly = pd.read_csv(cache, parse_dates=["date"]).set_index("date")
    else:
        pytrends = TrendReq(hl="en-US", tz=360, timeout=(10, 25), retries=1, backoff_factor=0.5)
        pytrends.build_payload(
            ["fever", "flu", "COVID-19"],
            cat=0,
            timeframe="2018-10-01 2025-11-30",
            geo="US",
            gprop="",
        )
        monthly = pytrends.interest_over_time()
        if "isPartial" in monthly.columns:
            monthly = monthly.drop(columns=["isPartial"])
        monthly.index.name = "date"
        monthly.to_csv(cache)

    weekly = monthly.reindex(monthly.index.union(index)).sort_index().interpolate("time")
    weekly = weekly.reindex(index).ffill().bfill()
    weekly = weekly.rename(columns={"fever": "trend_fever", "flu": "trend_flu", "COVID-19": "trend_covid"})
    weekly.to_csv(DATA_DIR / "google_trends_us_weekly_interpolated.csv")
    return weekly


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


def metrics(y_true: np.ndarray, y_pred: np.ndarray, method: str) -> BaselineResult:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - np.sum(err**2) / denom) if denom > 0 else float("nan")
    return BaselineResult(method, REFIT, rmse, mae, r2, len(y_true))


def rolling_sklearn(
    x: pd.DataFrame,
    y: pd.Series,
    test_index: pd.DatetimeIndex,
    name: str,
    model_factory,
) -> pd.Series:
    preds: dict[pd.Timestamp, float] = {}
    model = None
    for i, date in enumerate(test_index):
        if i % REFIT == 0 or model is None:
            train_mask = x.index < date
            model = model_factory()
            model.fit(x.loc[train_mask], y.loc[train_mask])
        preds[date] = float(model.predict(x.loc[[date]])[0])
    return pd.Series(preds, name=name)


def rolling_sarimax(
    x: pd.DataFrame,
    y: pd.Series,
    test_index: pd.DatetimeIndex,
    exog_cols: list[str],
) -> pd.Series:
    preds: dict[pd.Timestamp, float] = {}
    state = None
    for i, date in enumerate(test_index):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if i % REFIT == 0 or state is None:
                    train_mask = x.index < date
                    y_train = y.loc[train_mask]
                    exog_train = x.loc[train_mask, exog_cols]
                    model = SARIMAX(
                        y_train,
                        exog=exog_train,
                        order=(1, 0, 1),
                        seasonal_order=(0, 0, 0, 0),
                        trend="c",
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    state = model.fit(disp=False, maxiter=60)
                exog_next = x.loc[[date], exog_cols]
                pred = state.forecast(steps=1, exog=exog_next)
                preds[date] = float(pred.iloc[0])
                state = state.append(y.loc[[date]], exog=exog_next, refit=False)
            except Exception:
                fallback = float(y.loc[y.index < date].iloc[-1])
                preds[date] = fallback
    return pd.Series(preds, name="SARIMAX+exog")


def main() -> None:
    ensure_dirs()
    respnet = download_respnet()
    trends = download_trends(respnet.index)
    df = respnet.join(trends, how="left")
    df.to_csv(DATA_DIR / "ame_baseline_feature_panel.csv")
    x, y = make_features(df)
    test_index = x.loc[(x.index >= TEST_START) & (x.index <= TEST_END)].index
    if len(test_index) == 0:
        raise RuntimeError("No test rows after feature construction.")

    ridge_cols = [c for c in x.columns if c.startswith(("y_lag", "trend_", "rsv_", "flu_", "covid_", "week_"))]
    sarimax_cols = [
        "rsv_rate_lag1",
        "flu_rate_lag1",
        "covid_rate_lag1",
        "trend_fever_lag1",
        "trend_flu_lag1",
        "trend_covid_lag1",
        "week_sin",
        "week_cos",
    ]

    predictions = pd.DataFrame(index=test_index)
    predictions["observed"] = y.loc[test_index]
    predictions["ARGO-style Ridge"] = rolling_sklearn(
        x[ridge_cols],
        y,
        test_index,
        "ARGO-style Ridge",
        lambda: make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-4, 4, 25)),
        ),
    )
    predictions["HistGradientBoosting"] = rolling_sklearn(
        x,
        y,
        test_index,
        "HistGradientBoosting",
        lambda: HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.035,
            max_leaf_nodes=15,
            l2_regularization=0.05,
            random_state=42,
        ),
    )
    predictions["Random Forest"] = rolling_sklearn(
        x,
        y,
        test_index,
        "Random Forest",
        lambda: RandomForestRegressor(
            n_estimators=350,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        ),
    )
    predictions["SARIMAX+exog"] = rolling_sarimax(x, y, test_index, sarimax_cols)
    predictions["Simple ensemble"] = predictions[
        ["ARGO-style Ridge", "HistGradientBoosting", "SARIMAX+exog"]
    ].mean(axis=1)
    predictions.index.name = "week_ending_date"
    suffix = "" if REFIT == 13 else f"_refit{REFIT}"
    predictions.to_csv(PRED_DIR / f"ame_strong_baselines_predictions{suffix}.csv")

    results = []
    y_true = predictions["observed"].to_numpy()
    for method in [
        "ARGO-style Ridge",
        "HistGradientBoosting",
        "Random Forest",
        "SARIMAX+exog",
        "Simple ensemble",
    ]:
        result = metrics(y_true, predictions[method].to_numpy(), method)
        results.append(result.__dict__)
    table = pd.DataFrame(results).sort_values("mae")
    table.to_csv(TABLE_DIR / f"ame_strong_baselines_rolling_origin{suffix}.csv", index=False)

    metadata = {
        "cdc_endpoint": CDC_ENDPOINT,
        "google_trends_keywords": ["fever", "flu", "COVID-19"],
        "test_start": str(TEST_START.date()),
        "test_end": str(TEST_END.date()),
        "refit": REFIT,
        "n_test": int(len(test_index)),
        "feature_rows": int(len(x)),
    }
    (OUT / f"strong_baseline_metadata{suffix}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}" if math.isfinite(v) else "nan"))


if __name__ == "__main__":
    main()
