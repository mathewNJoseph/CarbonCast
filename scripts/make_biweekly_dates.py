"""The 26 evaluation dates (decided 2026-12-17): one seeded day in every other week of 2023, the same in every
region, forecast from 00:00 UTC. The weeks start 2023-01-01, 01-15, ..., 12-17.

    python scripts/make_biweekly_dates.py      writes scripts/retrain_dates_biweekly.txt

The committed file is what the runs read; this script records how it was drawn.
"""
import os

import numpy as np
import pandas as pd

FIRST_WEEK = pd.Timestamp("2023-01-01")
NUM_WEEKS = 26
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "retrain_dates_biweekly.txt")


def biweekly_dates(seed: int = 2023) -> list[pd.Timestamp]:
    """One day per week, drawn in week order with numpy.random.default_rng(seed).integers(0, 7)."""
    rng = np.random.default_rng(seed)
    return [FIRST_WEEK + pd.Timedelta(days=14 * i + int(rng.integers(0, 7))) for i in range(NUM_WEEKS)]


if __name__ == "__main__":
    with open(OUT, "w") as f:
        f.writelines(f"{d:%Y-%m-%d}\n" for d in biweekly_dates())
    print(f"wrote {OUT}")
