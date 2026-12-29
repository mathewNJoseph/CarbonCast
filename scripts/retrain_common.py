"""Shared settings for retraining CarbonCast at each LiteCast forecast date.

See docs/superpowers/specs/2026-12-12-litecast-matched-retraining-design.md. The hourly data (LiteCast's
<R>_recalculated_2022_2023.csv, which despite its name runs 2019-01-01 to 2024-01-03 23:00) is indexed by row, so
tier 1's training periods are row ranges counted from DATA_START.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

DATA_START = pd.Timestamp("2019-01-01")
TIER1_TRAIN_START = pd.Timestamp("2021-01-01")
TIER2_TRAIN_START = pd.Timestamp("2022-01-01")
TIER2_VAL_DAYS = 90
# The concordance version of tier 2: SLSQP on the output layer only, at these eps (decided 2026-12-13): training MSE
# may rise to (1 + eps) x the baseline's, up to double. The forecast compared with LiteCast is the variant chosen on
# validation.
CONCORDANCE_SOLVERS = ["slsqp_output"]
CONCORDANCE_EPS = [0, 0.01, 0.1, 0.25, 0.5, 0.75, 1]
HORIZON_HOURS = 168
# The data ends 2024-01-03 23:00, so the last forecast whose 168 hours all have actuals starts on 2023-12-27.
LAST_DATE = pd.Timestamp("2023-12-27")

# The 5 midnight starts among LiteCast's 120 evaluation starts (concordance_impl/dates/eval_dates_120.txt).
FIVE_DATES = ["2023-05-12", "2023-06-27", "2023-07-14", "2023-07-17", "2023-08-01"]
# The days of LiteCast's every-hour run, batch 1 (eval_2023/data/hourly_days.txt), copied so the image needs no
# second repo.
THIRTY_DATES_FILE = os.path.join(HERE, "retrain_dates_thirty.txt")
# The 26 evaluation dates (2026-12-17), written by make_biweekly_dates.py.
BIWEEKLY_DATES_FILE = os.path.join(HERE, "retrain_dates_biweekly.txt")
# The 26 dates of the weeks in between (2026-12-28), also written by make_biweekly_dates.py.
OTHER_WEEKS_DATES_FILE = os.path.join(HERE, "retrain_dates_otherweeks.txt")
# Both lists together, sorted: one date in every week of 2023 (52), also written by make_biweekly_dates.py.
ALL_52_DATES_FILE = os.path.join(HERE, "retrain_dates_52.txt")
REGIONS_FILE = os.path.join(HERE, "retrain_regions.txt")


def row_of(ts) -> int:
    """The row of hour ts in hourly data starting at DATA_START."""
    hours = (pd.Timestamp(ts) - DATA_START) / pd.Timedelta(hours=1)
    if hours != int(hours) or hours < 0:
        raise ValueError(f"{ts} is not a whole hour from {DATA_START}")
    return int(hours)


def check_date(d: pd.Timestamp) -> None:
    """A forecast date must be a midnight with seven days of actuals after it."""
    d = pd.Timestamp(d)
    if d != d.normalize():
        raise ValueError(f"forecast date {d} does not start at midnight")
    if d > LAST_DATE:
        raise ValueError(f"forecast date {d.date()} is after {LAST_DATE.date()}: its 168 hours run past the data")


def _read_lines(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def dates_for(step: str) -> list[pd.Timestamp]:
    """The forecast dates of a step: "pilot" (1), "five" (5), "thirty" (30, not run) or "biweekly" (26, the
    evaluation dates) "otherweeks" (26, one in each week between the biweekly ones) or "all52" (both, sorted)."""
    if step == "pilot":
        days = FIVE_DATES[:1]
    elif step == "five":
        days = FIVE_DATES
    elif step == "thirty":
        days = _read_lines(THIRTY_DATES_FILE)
    elif step == "biweekly":
        days = _read_lines(BIWEEKLY_DATES_FILE)
    elif step == "otherweeks":
        days = _read_lines(OTHER_WEEKS_DATES_FILE)
    elif step == "all52":
        days = _read_lines(ALL_52_DATES_FILE)
    else:
        raise ValueError(f"unknown step {step!r}: pilot, five, thirty, biweekly, otherweeks or all52")
    dates = [pd.Timestamp(d) for d in days]
    for d in dates:
        check_date(d)
    return dates


def regions() -> list[str]:
    """The 49 regions of LiteCast's daily run (sarimax_concordance/src_clean/daily_2023/days.py): its 44 evaluation
    regions and the five rebuilt from published data (ERCO, FI, HR, RS, SE)."""
    return _read_lines(REGIONS_FILE)
