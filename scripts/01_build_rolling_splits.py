"""Build the rolling-origin split manifest used by the experiments.

The manifest records the test origin, past-only training boundary, and refit
groups for both 13-week and 26-week cadences. It also saves the lagged feature
matrix used by the SARIMAX+exog and machine-learning baselines.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))


def load_baseline_module(use_cache: bool):
    if use_cache:
        os.environ["USE_CACHED_DATA"] = "1"
    import strengthen_baselines as sb

    sb.USE_CACHED_DATA = use_cache or sb.USE_CACHED_DATA
    return sb


def load_panel(sb, use_cache: bool) -> pd.DataFrame:
    panel_path = sb.DATA_DIR / "ame_baseline_feature_panel.csv"
    if use_cache and panel_path.exists():
        return pd.read_csv(panel_path, parse_dates=["week_ending_date"]).set_index("week_ending_date")
    respnet = sb.download_respnet()
    trends = sb.download_trends(respnet.index)
    panel = respnet.join(trends, how="left")
    panel.to_csv(panel_path)
    return panel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-cache", action="store_true", help="Use bundled data files when available.")
    args = parser.parse_args()

    sb = load_baseline_module(args.use_cache)
    sb.ensure_dirs()
    splits_dir = ROOT / "results" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel(sb, args.use_cache)
    x, y = sb.make_features(panel)
    feature_matrix = x.copy()
    feature_matrix.insert(0, "observed", y)
    feature_matrix.to_csv(sb.DATA_DIR / "ame_feature_matrix_lagged.csv")

    test_index = x.loc[(x.index >= sb.TEST_START) & (x.index <= sb.TEST_END)].index
    rows = []
    for origin_number, date in enumerate(test_index):
        eligible_train_dates = x.index[x.index < date]
        rows.append(
            {
                "origin_number": origin_number,
                "week_ending_date": date.date().isoformat(),
                "train_start": eligible_train_dates[0].date().isoformat(),
                "train_end": eligible_train_dates[-1].date().isoformat(),
                "eligible_train_rows": int(len(eligible_train_dates)),
                "refit_group_13": int(origin_number // 13),
                "refit_group_26": int(origin_number // 26),
                "uses_future_labels": 0,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(splits_dir / "rolling_origin_split_manifest.csv", index=False)
    print(f"Saved split manifest: {splits_dir / 'rolling_origin_split_manifest.csv'}")
    print(f"Saved lagged feature matrix: {sb.DATA_DIR / 'ame_feature_matrix_lagged.csv'}")


if __name__ == "__main__":
    main()
