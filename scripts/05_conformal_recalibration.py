"""Run past-only conformal recalibration experiments."""

from __future__ import annotations

import runpy
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    runpy.run_path(str(SCRIPT_DIR / "uncertainty_recalibration.py"), run_name="__main__")


if __name__ == "__main__":
    main()
