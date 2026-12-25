import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_6month_forecasting as r6
from build_tier2_input import tier2_inputs

BLOCK = 168
D = pd.Timestamp("2023-05-12")


def forecast_blocks(first, last, value=0.0):
    """One 168-row block per issue day first..last, indexed by datetime, valued with the issue day's ordinal."""
    frames = []
    for day in pd.date_range(first, last, freq="D"):
        idx = pd.date_range(day, periods=BLOCK, freq="h", name="datetime")
        frames.append(pd.DataFrame({"w1": value or day.toordinal(), "avg_coal_production_forecast": 1.0}, index=idx))
    return pd.concat(frames)


def emissions(first="2022-01-01", last="2024-01-03 23:00"):
    idx = pd.date_range(first, last, freq="h", name="UTC time")
    return pd.DataFrame({"carbon_intensity": np.arange(len(idx), dtype=float), "coal": 1.0}, index=idx)


def test_cut_chunk_matches_modify_data_for_chunk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "X").mkdir(parents=True)
    em, fc = emissions(), forecast_blocks("2022-01-01", "2023-12-31")
    em.reset_index().to_csv(tmp_path / "data" / "X" / "X_direct_emissions.csv", index=False)
    fc.reset_index().to_csv(tmp_path / "data" / "X" / "X_168hr_forecasts_DA.csv", index=False)
    config = {"MAX_PREDICTION_WINDOW_HOURS": BLOCK, "PREDICTION_WINDOW_HOURS": BLOCK}
    em_path, fc_path, val, test = r6.modify_data_for_chunk("H1", "X", config, "direct")
    dates = {k: pd.Timestamp(v) for k, v in r6.CHUNKS["H1"].items()}
    em_cut, fc_cut, val2, test2 = r6.cut_chunk(em, fc, dates, BLOCK, BLOCK)
    assert (val, test) == (val2, test2) == (184, 181)
    pd.testing.assert_frame_equal(pd.read_csv(em_path, parse_dates=["UTC time"], index_col="UTC time"), em_cut,
                                  check_freq=False)
    pd.testing.assert_frame_equal(pd.read_csv(fc_path, parse_dates=["datetime"], index_col="datetime"), fc_cut,
                                  check_freq=False)


def test_tier2_inputs():
    history = forecast_blocks("2022-01-01", "2023-12-31")
    fresh = forecast_blocks(D, D, value=-1.0)
    em_cut, fc_cut, val, test = tier2_inputs(emissions(), history, fresh, D)
    assert (val, test) == (90, 1)
    issue_days = pd.to_datetime(fc_cut.index[::BLOCK])
    assert list(issue_days) == list(pd.date_range("2022-01-01", D, freq="D"))
    assert (fc_cut.iloc[-BLOCK:]["w1"] == -1.0).all()            # D's block is the fresh one, not the history's
    assert em_cut.index[0] == pd.Timestamp("2022-01-01") and em_cut.index[-1] == pd.Timestamp("2023-05-18 23:00")


def test_tier2_inputs_rejects_a_missing_history_day():
    history = forecast_blocks("2022-01-01", "2023-12-31")
    history = history[~((history.index >= "2022-09-03") & (history.index < "2022-09-03 00:00") )]
    days = pd.Series(history.index[::BLOCK]).dt.normalize()
    keep = np.repeat(days.values != np.datetime64("2022-09-03"), BLOCK)
    with pytest.raises(ValueError, match="2022-09-03"):
        tier2_inputs(emissions(), history[keep], forecast_blocks(D, D), D)


def test_tier2_inputs_rejects_a_fresh_block_for_another_day():
    with pytest.raises(ValueError, match="2023-05-13"):
        tier2_inputs(emissions(), forecast_blocks("2022-01-01", "2023-12-31"),
                     forecast_blocks("2023-05-13", "2023-05-13"), D)


def test_a_window_sets_tier2s_start_and_validation():
    from window_split import window_split
    s = window_split(D, 91)
    history = forecast_blocks(s.tier2_train_start, D - pd.Timedelta(days=1))    # only what the fits forecast
    em_cut, fc_cut, val, test = tier2_inputs(emissions(), history, forecast_blocks(D, D, value=-1.0), D,
                                             train_start=s.tier2_train_start, val_days=s.tier2_val)
    assert em_cut.index[0] == s.tier2_train_start and (val, test) == (18, 1)
    assert len(fc_cut) == (37 + 18 + 1) * BLOCK
