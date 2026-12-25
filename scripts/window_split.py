"""The training window for the training-length experiment: CarbonCast limited to the L days before D.

The original CarbonCast's structure (BuildSys '22, section 4.1) scaled to the window, as in the fork's
docs/superpowers/specs/2026-12-25-training-length-experiment-design.md. Days 1..L are the L days before D (day L is
D - 1):

- tier 2 validates on the last V = max(round(0.2 L), 8) days;
- the rest is halved: tier 1 alone gets the first A days, tier 2 trains on the next T;
- tier 2's training and validation each need at least 8 days: its concordance tuning scores "practice windows" of
  7 day-ahead predictions (concordance_tier2.practice_windows), each predicting a day from the one before, so n
  days give n - 7 windows. Hence L >= 24 (8 days each for tier 1 alone, tier 2's training and its validation);
- tier 1 refits on a growing window (the paper's "retrain with new data", scaled): fit 1 trains on days 1..A and
  forecasts the first half of T, fit 2 trains on 1..A + T//2 and forecasts the rest of T, fit 3 trains on 1..A + T
  and forecasts the V validation days, fit 4 trains on 1..L and forecasts D. Every tier 1 forecast tier 2 learns or
  validates on is out of sample;
- each fit's own validation (early stopping) is the last 15% of its training days, at least 3 (tier 1's samples
  are 48 hours long, so 2 days give one sample and 3 give 25).
"""
import math
from dataclasses import dataclass

import pandas as pd

from retrain_common import TIER1_TRAIN_START, check_date

MIN_WINDOW_DAYS = 24
TIER2_VAL_SHARE, TIER2_MIN_DAYS = 0.2, 8
TIER1_VAL_SHARE, TIER1_MIN_VAL_DAYS = 0.15, 3
DAY = pd.Timedelta(days=1)


def round_half_up(x: float) -> int:
    """x rounded to the nearest whole number, halves up (Python's round sends 4.5 to 4)."""
    return int(math.floor(x + 0.5))


@dataclass(frozen=True)
class Fit:
    """One tier 1 fit: trains on train_start up to the day before forecast_first (its last val_days validating)
    and forecasts every day from forecast_first to forecast_last."""
    train_start: pd.Timestamp
    forecast_first: pd.Timestamp
    forecast_last: pd.Timestamp
    val_days: int


@dataclass(frozen=True)
class WindowSplit:
    d: pd.Timestamp
    start: pd.Timestamp
    window_days: int
    tier1_alone: int
    tier2_train: int
    tier2_val: int
    fits: tuple

    @property
    def tier2_train_start(self) -> pd.Timestamp:
        return self.start + self.tier1_alone * DAY


def _fit(start, train_days, forecast_days):
    first = start + train_days * DAY
    val = max(round_half_up(TIER1_VAL_SHARE * train_days), TIER1_MIN_VAL_DAYS)
    return Fit(start, first, first + (forecast_days - 1) * DAY, val)


def window_split(d, window_days: int) -> WindowSplit:
    """The split of the window_days days before the forecast date d."""
    d = pd.Timestamp(d)
    check_date(d)
    window_days = int(window_days)
    if window_days < MIN_WINDOW_DAYS:
        raise ValueError(f"a window of {window_days} days is too short: the minimum is {MIN_WINDOW_DAYS} (8 days "
                         f"each for tier 1, tier 2's training and tier 2's validation)")
    start = d - window_days * DAY
    if start < TIER1_TRAIN_START:
        raise ValueError(f"a {window_days}-day window before {d.date()} starts {start.date()}, before tier 1's "
                         f"inputs begin on {TIER1_TRAIN_START.date()}")
    val = max(round_half_up(TIER2_VAL_SHARE * window_days), TIER2_MIN_DAYS)
    alone = (window_days - val) // 2
    train = window_days - val - alone
    half = train // 2
    fits = (_fit(start, alone, half),
            _fit(start, alone + half, train - half),
            _fit(start, alone + train, val),
            _fit(start, window_days, 1))
    return WindowSplit(d, start, window_days, alone, train, val, fits)
