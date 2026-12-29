import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_biweekly_dates import biweekly_dates, other_week_dates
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


OTHER_WEEKS = ["01-11", "01-26", "02-05", "02-20", "03-06", "03-25", "04-04", "04-19", "05-04", "05-17", "05-31",
               "06-13", "06-30", "07-15", "07-28", "08-11", "08-24", "09-06", "09-18", "10-07", "10-19", "11-01",
               "11-17", "11-27", "12-14", "12-27"]


def test_other_week_dates():
    dates = dates_for("otherweeks")
    assert [d.strftime("%m-%d") for d in dates] == OTHER_WEEKS
    for i, d in enumerate(dates):
        week_start = pd.Timestamp("2023-01-01") + pd.Timedelta(days=7 * (2 * i + 1))
        assert week_start <= d < week_start + pd.Timedelta(days=7)


def test_other_week_draw_matches_file():
    assert other_week_dates() == dates_for("otherweeks")


def test_other_weeks_continue_the_biweekly_draw():
    # The same seeded stream: draws 27-52 go to the odd weeks, so the 26 biweekly dates are unchanged. The last
    # draw (2023-12-30) is past the last usable date and is moved back to it.
    assert biweekly_dates() == dates_for("biweekly")
    all_dates = sorted(dates_for("biweekly") + dates_for("otherweeks"))
    assert len(set(all_dates)) == 52
    weeks = [(d - pd.Timestamp("2023-01-01")).days // 7 for d in all_dates]
    assert weeks == list(range(52))


def test_all_52_dates_file():
    # scripts/retrain_dates_52.txt: the biweekly and other-week dates together, sorted, one date per week.
    assert dates_for("all52") == sorted(dates_for("biweekly") + dates_for("otherweeks"))
    assert len(dates_for("all52")) == 52
