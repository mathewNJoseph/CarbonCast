"""The evaluation dates, the same in every region and forecast from 00:00 UTC.

- The 26 biweekly dates (decided 2026-12-17): one seeded day in every other week of 2023. The weeks start
  2023-01-01, 01-15, ..., 12-17.
- The 26 other-week dates (added 2026-12-28): one day in each of the weeks in between (starting 01-08, 01-22, ...,
  12-24). They continue the same seeded stream (draws 27-52), so the biweekly dates are unchanged and the two lists
  together give one date in every week of 2023. A draw past LAST_DATE is moved back to it (the last week's draw,
  2023-12-30, becomes 2023-12-27).

    python scripts/make_biweekly_dates.py      writes scripts/retrain_dates_biweekly.txt,
                                               scripts/retrain_dates_otherweeks.txt and
                                               scripts/retrain_dates_52.txt (both, sorted)

The committed files are what the runs read; this script records how they were drawn.
"""
import os

import numpy as np
import pandas as pd

from retrain_common import LAST_DATE

FIRST_WEEK = pd.Timestamp("2023-01-01")
NUM_WEEKS = 26
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "retrain_dates_biweekly.txt")
OUT_OTHER = os.path.join(HERE, "retrain_dates_otherweeks.txt")
OUT_ALL = os.path.join(HERE, "retrain_dates_52.txt")


def _draws(seed: int, n: int) -> list[int]:
    """The first n day offsets (0-6) of numpy.random.default_rng(seed).integers(0, 7), drawn one at a time."""
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, 7)) for _ in range(n)]


def biweekly_dates(seed: int = 2023) -> list[pd.Timestamp]:
    """One day per even week, drawn in week order."""
    return [FIRST_WEEK + pd.Timedelta(days=14 * i + d) for i, d in enumerate(_draws(seed, NUM_WEEKS))]


def other_week_dates(seed: int = 2023) -> list[pd.Timestamp]:
    """One day per odd week, from the draws after the biweekly ones; capped at LAST_DATE."""
    offsets = _draws(seed, 2 * NUM_WEEKS)[NUM_WEEKS:]
    return [min(FIRST_WEEK + pd.Timedelta(days=7 * (2 * i + 1) + d), LAST_DATE) for i, d in enumerate(offsets)]


if __name__ == "__main__":
    biweekly, other = biweekly_dates(), other_week_dates()
    for path, dates in [(OUT, biweekly), (OUT_OTHER, other), (OUT_ALL, sorted(biweekly + other))]:
        with open(path, "w") as f:
            f.writelines(f"{d:%Y-%m-%d}\n" for d in dates)
        print(f"wrote {path}")
