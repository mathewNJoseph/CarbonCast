"""The training-window split (docs: carboncast_fork specs/2026-12-25-training-length-experiment-design.md)."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from window_split import round_half_up, window_split

# L: (tier 1 alone, tier 2 training, tier 2 validation, tier 1 validation in the first fit), the spec's table.
TABLE = {24: (8, 8, 8, 3), 42: (17, 17, 8, 3), 91: (36, 37, 18, 5),
         182: (73, 73, 36, 11), 365: (146, 146, 73, 22), 730: (292, 292, 146, 44)}


@pytest.mark.parametrize("L", TABLE)
def test_the_split_matches_the_spec_table(L):
    s = window_split("2023-12-18", L)
    assert (s.tier1_alone, s.tier2_train, s.tier2_val, s.fits[0].val_days) == TABLE[L]
    assert s.tier1_alone + s.tier2_train + s.tier2_val == L


def test_the_two_year_example_dates():
    s = window_split("2023-12-18", 730)
    assert s.start == pd.Timestamp("2021-12-18")
    assert s.tier2_train_start == pd.Timestamp("2022-10-06")
    assert s.fits[2].forecast_first == pd.Timestamp("2023-07-25")


def test_fits_forecast_each_day_from_tier2s_start_to_D_once_and_out_of_sample():
    s = window_split("2023-06-07", 91)
    days = [x for f in s.fits[:3] for x in pd.date_range(f.forecast_first, f.forecast_last)]
    assert days == list(pd.date_range(s.tier2_train_start, s.d - pd.Timedelta(days=1)))
    assert all(f.train_start == s.start for f in s.fits)
    assert s.fits[3].forecast_first == s.fits[3].forecast_last == s.d


def test_tier1_validation_grows_with_each_fit():
    s = window_split("2023-12-18", 730)
    assert [f.val_days for f in s.fits] == [44, 66, 88, 110]   # 15% of 292, 438, 584, 730


def test_round_half_up():
    assert round_half_up(4.5) == 5 and round_half_up(4.4) == 4


def test_the_earliest_window_is_accepted_and_one_day_earlier_refused():
    assert window_split("2023-01-04", 730).start == pd.Timestamp("2021-01-04")
    with pytest.raises(ValueError, match="2021-01-01"):
        window_split("2023-01-04", 1100)


def test_windows_shorter_than_24_days_are_refused():
    with pytest.raises(ValueError, match="24"):
        window_split("2023-06-07", 23)


def test_tier2_gets_at_least_8_days_for_training_and_validation():
    # Tier 2's concordance practice windows are 7 day-ahead predictions: n days give n - 7 of them.
    for L in range(24, 60):
        s = window_split("2023-06-07", L)
        assert s.tier2_train >= 8 and s.tier2_val >= 8, L
