"""Compute paired moving-block bootstrap confidence intervals for MAE gains."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[0]
sys.path.insert(0, str(SCRIPT_DIR))

from optimize_adaptive_policy import moving_block_ci  # noqa: E402


def row_for_slice(label: str, df: pd.DataFrame, start: int, block: int, n_boot: int, seed: int) -> dict[str, object]:
    sliced = df.iloc[start:].copy()
    y = sliced["observed"].to_numpy(dtype=float)
    anchor = sliced["SARIMAX+exog"].to_numpy(dtype=float)
    policy = sliced["Final adaptive policy"].to_numpy(dtype=float)
    diff = np.abs(anchor - y) - np.abs(policy - y)
    lo, hi = moving_block_ci(diff, block=block, n_boot=n_boot, seed=seed)
    return {
        "comparison": label,
        "n": int(len(diff)),
        "block": int(block),
        "n_boot": int(n_boot),
        "mae_reduction_vs_sarimax": float(np.mean(diff)),
        "ci_low": lo,
        "ci_high": hi,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", type=int, default=4, help="Moving-block length in weeks.")
    parser.add_argument("--n-boot", type=int, default=5000, help="Number of bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=20260608)
    args = parser.parse_args()

    pred_path = ROOT / "results" / "predictions" / "adaptive_residual_policy_predictions.csv"
    out_path = ROOT / "results" / "tables" / "bootstrap_ci_mae_reduction.csv"
    df = pd.read_csv(pred_path, parse_dates=["week_ending_date"])
    rows = [
        row_for_slice("all rolling origins", df, 0, args.block, args.n_boot, args.seed),
        row_for_slice("after 26-week warm-up", df, 26, args.block, args.n_boot, args.seed),
    ]
    out = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
