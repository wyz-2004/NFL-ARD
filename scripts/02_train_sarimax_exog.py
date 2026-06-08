"""Train/evaluate SARIMAX+exog and companion strong baselines.

The underlying experiment is rolling-origin and no-future-label: each forecast
origin is fit only on weeks strictly before the target week. By default this
script uses the 26-week refit cadence reported for the final SARIMAX anchor.
"""

from __future__ import annotations

import argparse
import os
import runpy
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", type=int, default=26, choices=[13, 26], help="Candidate refit cadence in weeks.")
    parser.add_argument("--use-cache", action="store_true", help="Use bundled CSV data instead of downloading.")
    args = parser.parse_args()

    os.environ["REFIT_CADENCE"] = str(args.refit)
    if args.use_cache:
        os.environ["USE_CACHED_DATA"] = "1"

    runpy.run_path(str(SCRIPT_DIR / "strengthen_baselines.py"), run_name="__main__")


if __name__ == "__main__":
    main()
