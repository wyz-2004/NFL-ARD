"""Run the full forecasting reproducibility pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]


def run_step(args: list[str], env_update: dict[str, str] | None = None) -> None:
    print("\n$", " ".join(args))
    if env_update is None:
        subprocess.run(args, cwd=ROOT, check=True)
    else:
        import os

        env = os.environ.copy()
        env.update(env_update)
        subprocess.run(args, cwd=ROOT, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Use bundled public-data CSVs. Omit this flag to refresh CDC/Google Trends data.",
    )
    parser.add_argument("--skip-conformal", action="store_true", help="Skip interval recalibration.")
    args = parser.parse_args()

    cache_arg = ["--use-cache"] if args.use_cache else []
    py = sys.executable
    run_step([py, str(SCRIPT_DIR / "00_download_public_data.py"), *cache_arg])
    run_step([py, str(SCRIPT_DIR / "01_build_rolling_splits.py"), *cache_arg])
    run_step([py, str(SCRIPT_DIR / "02_train_sarimax_exog.py"), "--refit", "13", *cache_arg])
    run_step([py, str(SCRIPT_DIR / "02_train_sarimax_exog.py"), "--refit", "26", *cache_arg])
    run_step([py, str(SCRIPT_DIR / "component_selector_sensitivity.py")], {"REFIT_CADENCE": "13"})
    run_step([py, str(SCRIPT_DIR / "component_selector_sensitivity.py")], {"REFIT_CADENCE": "26"})
    run_step([py, str(SCRIPT_DIR / "selector_robustness.py")])
    run_step([py, str(SCRIPT_DIR / "03_apply_residual_correction.py")])
    run_step([py, str(SCRIPT_DIR / "04_bootstrap_ci.py")])
    if not args.skip_conformal:
        run_step([py, str(SCRIPT_DIR / "05_conformal_recalibration.py")])
    run_step([py, str(SCRIPT_DIR / "07_validate_outputs.py")])


if __name__ == "__main__":
    main()
