"""Download or refresh public input data for local forecasting experiments.

Raw cache:
    data/raw/cdc_respnet_overall_observed.csv
    data/raw/google_trends_us_monthly.csv

Generated outputs:
    results/data/ame_respnet_weekly_wide.csv
    results/data/google_trends_us_weekly_interpolated.csv
    results/data/ame_baseline_feature_panel.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def load_baseline_module(use_cache: bool):
    if use_cache:
        os.environ["USE_CACHED_DATA"] = "1"
    import strengthen_baselines as sb

    sb.USE_CACHED_DATA = use_cache or sb.USE_CACHED_DATA
    return sb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Use bundled CSV files when present instead of contacting CDC/Google Trends.",
    )
    args = parser.parse_args()

    sb = load_baseline_module(args.use_cache)
    sb.ensure_dirs()
    respnet = sb.download_respnet()
    trends = sb.download_trends(respnet.index)
    panel = respnet.join(trends, how="left")
    panel.to_csv(sb.DATA_DIR / "ame_baseline_feature_panel.csv")

    print(f"Raw data directory: {sb.RAW_DATA_DIR}")
    print(f"Generated RESP-NET wide data: {sb.DATA_DIR / 'ame_respnet_weekly_wide.csv'}")
    print(f"Generated Google Trends weekly data: {sb.DATA_DIR / 'google_trends_us_weekly_interpolated.csv'}")
    print(f"Saved merged feature panel: {sb.DATA_DIR / 'ame_baseline_feature_panel.csv'}")


if __name__ == "__main__":
    main()
