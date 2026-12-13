"""Neither tier may fit, scale or validate on anything from the forecast date D onward.

Rows from D on are set to 1e9; if any of them reaches a training or validation array, or the min-max scaling, the
assertions fail. The splits are the real functions both tiers call.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import common
import firstTierForecasts as ft
from build_tier2_input import tier2_inputs
from make_date_config import date_period
from retrain_common import DATA_START

D = pd.Timestamp("2023-05-12")
POISON = 1e9
BLOCK = 168


def test_tier1_uses_nothing_from_D(tmp_path):
    hours = pd.date_range(DATA_START, "2024-01-03 23:00", freq="h")
    values = np.where(hours >= D, POISON, 1.0 + np.arange(len(hours)) % 24)
    src = tmp_path / "X_source_prod_clean.csv"
    pd.DataFrame({"UTC time": hours, "coal": values}).to_csv(src, index=False)
    weather = tmp_path / "X_weather_forecast.csv"
    pd.DataFrame({"datetime": hours[:BLOCK], "w": 0.0}).to_csv(weather, index=False)
    period = next(iter(date_period(D).values()))

    ft.BUFFER_HOURS = BLOCK - 24
    dataset, dateTime, _, _, _ = ft.initialize(str(src), str(weather), 0, period["DATASET_START"],
                                               period["DATASET_LIMITER"])
    train, val, test, _ = common.splitDataset(dataset.values, period["NUM_TEST_DAYS"], 30)
    assert train[:, 0].max() < POISON and val[:, 0].max() < POISON
    test_dates = dateTime[-(period["NUM_TEST_DAYS"] * 24):]
    assert pd.Timestamp(test_dates[0]) == D and pd.Timestamp(test_dates[-1]) == D + pd.Timedelta(hours=23)
    train_scaled, _, _, ftMin, ftMax = common.scaleDataset(train.copy(), val.copy(), test.copy())
    assert max(ftMax) < POISON


def test_tier2_uses_nothing_from_D():
    em_idx = pd.date_range("2022-01-01", "2024-01-03 23:00", freq="h", name="UTC time")
    em = pd.DataFrame({"carbon_intensity": np.where(em_idx >= D, POISON, 400.0)}, index=em_idx)
    frames = []
    for day in pd.date_range("2022-01-01", "2023-12-31", freq="D"):
        frames.append(pd.DataFrame({"w1": 1.0}, index=pd.date_range(day, periods=BLOCK, freq="h", name="datetime")))
    history = pd.concat(frames)
    fresh = pd.DataFrame({"w1": 2.0}, index=pd.date_range(D, periods=BLOCK, freq="h", name="datetime"))
    em_cut, _, num_val, num_test = tier2_inputs(em, history, fresh, D)

    buffer_days = (BLOCK - 24) // 24        # secondTierForecasts: BUFFER_HOURS // 24
    train, val, test, _ = common.splitDataset(em_cut.values, num_test + buffer_days, num_val)
    assert train.max() < POISON and val.max() < POISON
    assert test.min() == POISON                     # the test rows are D's week, scored only
    _, _, _, ftMin, ftMax = common.scaleDataset(train.copy(), val.copy(), test.copy())
    assert max(ftMax) < POISON
