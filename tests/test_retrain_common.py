import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_biweekly_dates import biweekly_dates
from retrain_common import check_date, dates_for, regions, row_of


def test_row_of():
    assert row_of("2021-01-01") == 17544
    assert row_of("2022-07-01") == 30648      # PR #15's PERIOD_0 limiter
    assert row_of("2023-05-12") == 38208


def test_date_steps():
    assert dates_for("pilot") == [pd.Timestamp("2023-05-12")]
    assert [d.strftime("%m-%d") for d in dates_for("five")] == ["05-12", "06-27", "07-14", "07-17", "08-01"]
    thirty = dates_for("thirty")
    assert len(thirty) == 30 and thirty[0] == pd.Timestamp("2023-01-11") and thirty[-1] == pd.Timestamp("2023-12-10")


def test_dates_need_seven_days_of_actuals():
    with pytest.raises(ValueError, match="2023-12-28"):
        check_date(pd.Timestamp("2023-12-28"))
    check_date(pd.Timestamp("2023-12-27"))


def test_dates_start_at_midnight():
    with pytest.raises(ValueError, match="midnight"):
        check_date(pd.Timestamp("2023-05-12 05:00"))


def test_unknown_step():
    with pytest.raises(ValueError, match="ten"):
        dates_for("ten")


def test_regions():
    r = regions()
    assert len(r) == 49 and r == sorted(r)
    assert {"PACW", "MISO", "ERCO", "FI", "HR", "RS", "SE"} <= set(r)


BIWEEKLY = ["01-04", "01-15", "01-30", "02-13", "02-28", "03-12", "03-30", "04-12", "04-24", "05-11", "05-21",
            "06-07", "06-19", "07-07", "07-17", "08-03", "08-15", "09-02", "09-10", "09-25", "10-09", "10-25",
            "11-07", "11-24", "12-04", "12-18"]


def test_biweekly_dates():
    dates = dates_for("biweekly")
    assert [d.strftime("%m-%d") for d in dates] == BIWEEKLY
    for i, d in enumerate(dates):
        week_start = pd.Timestamp("2023-01-01") + pd.Timedelta(days=14 * i)
        assert week_start <= d < week_start + pd.Timedelta(days=7)


def test_biweekly_draw_matches_file():
    assert biweekly_dates() == dates_for("biweekly")
