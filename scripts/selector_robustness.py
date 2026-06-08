"""Sensitivity checks for the no-future-label adaptive selector.

This script uses saved public-data rolling candidate predictions to stress-test
selector mechanics under different warm-up lengths, trailing validation
windows, candidate refit cadences, and candidate-removal settings.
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


def metric_row(name: str, y_true: np.ndarray, y_pred: np.ndarray, extra: dict[str, object]) -> dict[str, object]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - np.sum(err**2) / denom) if denom > 0 else float("nan")
    return {"setting": name, **extra, "n": len(y_true), "rmse": rmse, "mae": mae, "r2": r2}


def load_predictions(refit: int) -> pd.DataFrame:
    suffix = "" if refit == 13 else f"_refit{refit}"
    path = PRED_DIR / f"ame_strong_baselines_predictions{suffix}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, parse_dates=["week_ending_date"]).set_index("week_ending_date")
    return df


def adaptive_select(
    df: pd.DataFrame,
    candidates: list[str],
    warmup: int,
    trailing_window: int,
    selector_cadence: int = 1,
) -> tuple[pd.Series, pd.Series]:
    preds: dict[pd.Timestamp, float] = {}
    choices: dict[pd.Timestamp, str] = {}
    current_choice: str | None = None
    for i, date in enumerate(df.index):
        if i < max(warmup, trailing_window):
            continue
        if current_choice is None or (i - max(warmup, trailing_window)) % selector_cadence == 0:
            hist = df.iloc[i - trailing_window : i]
            losses = {}
            for c in candidates:
                losses[c] = np.mean(np.abs(hist[c].to_numpy() - hist["observed"].to_numpy()))
            current_choice = min(losses, key=losses.get)
        preds[date] = float(df.loc[date, current_choice])
        choices[date] = current_choice
    return pd.Series(preds, name="adaptive_prediction"), pd.Series(choices, name="selected_candidate")


def summarize_selection(choices: pd.Series) -> str:
    counts = choices.value_counts(normalize=True).sort_values(ascending=False)
    return "; ".join(f"{k}={v*100:.1f}%" for k, v in counts.items())


def run_setting(
    label: str,
    df: pd.DataFrame,
    candidates: list[str],
    warmup: int,
    trailing_window: int,
    selector_cadence: int,
    extra: dict[str, object],
) -> dict[str, object]:
    pred, choices = adaptive_select(df, candidates, warmup, trailing_window, selector_cadence)
    aligned = df.loc[pred.index]
    row = metric_row(label, aligned["observed"].to_numpy(), pred.to_numpy(), extra)
    row["selected_mix"] = summarize_selection(choices)
    return row


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df13 = load_predictions(13)
    df26 = load_predictions(26)
    candidates = [c for c in df13.columns if c != "observed"]

    rows: list[dict[str, object]] = []

    for warmup in (13, 26, 39):
        rows.append(
            run_setting(
                f"warmup={warmup}",
                df13,
                candidates,
                warmup=warmup,
                trailing_window=26,
                selector_cadence=1,
                extra={"axis": "warmup", "warmup": warmup, "trailing_window": 26, "candidate_refit": 13, "selector_cadence": 1},
            )
        )

    for window in (13, 26, 39):
        rows.append(
            run_setting(
                f"window={window}",
                df13,
                candidates,
                warmup=26,
                trailing_window=window,
                selector_cadence=1,
                extra={"axis": "trailing_window", "warmup": 26, "trailing_window": window, "candidate_refit": 13, "selector_cadence": 1},
            )
        )

    for refit, frame in ((13, df13), (26, df26)):
        rows.append(
            run_setting(
                f"candidate_refit={refit}",
                frame,
                [c for c in frame.columns if c != "observed"],
                warmup=26,
                trailing_window=26,
                selector_cadence=1,
                extra={"axis": "candidate_refit", "warmup": 26, "trailing_window": 26, "candidate_refit": refit, "selector_cadence": 1},
            )
        )

    for cadence in (1, 13, 26):
        rows.append(
            run_setting(
                f"selector_cadence={cadence}",
                df13,
                candidates,
                warmup=26,
                trailing_window=26,
                selector_cadence=cadence,
                extra={"axis": "selector_cadence", "warmup": 26, "trailing_window": 26, "candidate_refit": 13, "selector_cadence": cadence},
            )
        )

    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(TABLE_DIR / "selector_robustness_sensitivity.csv", index=False)

    removal_rows = []
    removal_sets = {"all candidates": candidates}
    for candidate in candidates:
        removal_sets[f"without {candidate}"] = [c for c in candidates if c != candidate]
    for label, cand_set in removal_sets.items():
        removal_rows.append(
            run_setting(
                label,
                df13,
                cand_set,
                warmup=26,
                trailing_window=26,
                selector_cadence=1,
                extra={"removed": "none" if label == "all candidates" else label.replace("without ", ""), "num_candidates": len(cand_set)},
            )
        )
    removal = pd.DataFrame(removal_rows)
    removal.to_csv(TABLE_DIR / "selector_candidate_set_sensitivity.csv", index=False)

    metadata = {
        "scope": "selector mechanics over saved public-data candidate forecast traces",
        "audit_note": "Candidate selection is evaluated with past-only rolling errors.",
        "prediction_files": [
            str(PRED_DIR / "ame_strong_baselines_predictions.csv"),
            str(PRED_DIR / "ame_strong_baselines_predictions_refit26.csv"),
        ],
    }
    (RESULTS / "selector_robustness_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Sensitivity")
    print(sensitivity[["setting", "n", "mae", "r2", "selected_mix"]].to_string(index=False))
    print("\nCandidate removal")
    print(removal[["setting", "n", "mae", "r2", "selected_mix"]].to_string(index=False))


if __name__ == "__main__":
    main()
