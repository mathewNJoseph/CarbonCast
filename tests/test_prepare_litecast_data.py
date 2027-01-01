import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from prepare_litecast_data import join_weather, prepare_region, split_litecast

HOURS = pd.date_range("2019-01-01", "2024-01-03 23:00", freq="h")
WEATHER_COLS = ["forecast_avg_wind_speed_wMean", "forecast_avg_temperature_wMean", "forecast_avg_dewpoint_wMean",
                "forecast_avg_dswrf_wMean", "forecast_avg_precipitation_wMean"]
RESEARCH = os.path.join(os.path.dirname(__file__), "..", "..")


def litecast_file(path, sources=("coal", "nat_gas", "wind"), hours=HOURS):
    """A file in the layout of LiteCast's <R>_recalculated_2022_2023.csv."""
    df = pd.DataFrame({"UTC time": hours.strftime("%Y-%m-%d %H:%M:%S"), "Unnamed: 0": range(len(hours)),
                       "carbon_intensity": np.linspace(300, 500, len(hours))})
    for i, s in enumerate(sources):
        df[s] = float(i + 1)
    df.to_csv(path, index=False)   # "UTC time" then a leftover "Unnamed: 0" column, as LiteCast's files have
    return path


def weather(first_day, n_days):
    """n_days blocks of 168 hourly rows, block b issued at first_day + b days."""
    rows = []
    for b in range(n_days):
        start = pd.Timestamp(first_day) + pd.Timedelta(days=b)
        rows.append(pd.DataFrame({"datetime": pd.date_range(start, periods=168, freq="h")}))
    df = pd.concat(rows, ignore_index=True)
    for c in WEATHER_COLS:
        df[c] = 1.0
    return df


def test_split_keeps_every_hour_and_column_order(tmp_path):
    prod, emis, sources = split_litecast(litecast_file(tmp_path / "x.csv"))
    assert len(prod) == len(emis) == 43896
    assert sources == ["coal", "nat_gas", "wind"]
    assert list(prod.columns) == ["UTC time", "coal", "nat_gas", "wind"]
    assert list(emis.columns) == ["UTC time", "carbon_intensity", "coal", "nat_gas", "wind"]


def test_split_rejects_a_missing_hour(tmp_path):
    hours = HOURS.drop(pd.Timestamp("2021-03-14 02:00"))
    with pytest.raises(ValueError, match="2021-03-14 02:00"):
        split_litecast(litecast_file(tmp_path / "x.csv", hours=hours))


def test_split_fills_leading_hours_before_training(tmp_path):
    # ERCO's file starts at 2019-01-01 07:00 (a local-time start). Neither tier reads anything before 2021.
    prod, emis, _ = split_litecast(litecast_file(tmp_path / "x.csv", hours=HOURS[7:]))
    assert len(prod) == len(emis) == 43896
    assert pd.DatetimeIndex(emis["UTC time"]).equals(pd.DatetimeIndex(HOURS))
    first = emis.iloc[7]
    assert (emis.iloc[:7].drop(columns="UTC time") == first.drop("UTC time")).all().all()


def test_split_rejects_leading_hours_from_training(tmp_path):
    with pytest.raises(ValueError, match="2021-01-01 00:00"):
        split_litecast(litecast_file(tmp_path / "x.csv", hours=HOURS[HOURS >= "2021-01-01 01:00"]))


def test_split_rejects_nan_carbon_intensity(tmp_path):
    path = litecast_file(tmp_path / "x.csv")
    df = pd.read_csv(path)
    df.loc[20000, "carbon_intensity"] = np.nan
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match=str(HOURS[20000])):
        split_litecast(path)


def test_split_keeps_an_all_zero_source(tmp_path):
    path = litecast_file(tmp_path / "x.csv", sources=("coal", "oil"))
    df = pd.read_csv(path)
    df["oil"] = 0.0
    df.to_csv(path, index=False)
    prod, _, sources = split_litecast(path)
    assert sources == ["coal", "oil"] and (prod["oil"] == 0).all()


def test_join_weather():
    joined = join_weather(weather("2021-01-01", 365), weather("2022-01-01", 730))
    assert len(joined) == 183960
    starts = pd.to_datetime(joined["datetime"].iloc[::168]).reset_index(drop=True)
    assert (starts == pd.date_range("2021-01-01", periods=1095, freq="D")).all()


def test_join_rejects_a_block_not_starting_at_midnight():
    w = weather("2022-01-01", 730)
    w.loc[168 * 5:168 * 6 - 1, "datetime"] += pd.Timedelta(hours=6)
    with pytest.raises(ValueError, match="2022-01-06"):
        join_weather(weather("2021-01-01", 365), w)


def test_join_rejects_a_missing_day():
    w = weather("2021-01-01", 365).drop(index=range(168 * 33, 168 * 34)).reset_index(drop=True)
    with pytest.raises(ValueError, match="2021-02-03"):
        join_weather(w, weather("2022-01-01", 730))


def test_join_uses_a_file_that_already_covers_2021():
    # Since 2027-01-01 the repo's <R>_aggregated_weather_data.csv holds 2021-2023, so no separate 2021 file is needed.
    joined = join_weather(None, weather("2021-01-01", 1095))
    assert len(joined) == 183960
    starts = pd.to_datetime(joined["datetime"].iloc[::168]).reset_index(drop=True)
    assert (starts == pd.date_range("2021-01-01", periods=1095, freq="D")).all()


def test_join_checks_a_file_that_already_covers_2021():
    w = weather("2021-01-01", 1095).drop(index=range(168 * 400, 168 * 401)).reset_index(drop=True)
    with pytest.raises(ValueError, match="2022-02-05"):
        join_weather(None, w)


def test_join_needs_2021_when_the_file_starts_in_2022():
    with pytest.raises(ValueError, match="2021"):
        join_weather(None, weather("2022-01-01", 730))


def test_prepare_region_without_a_2021_root(tmp_path):
    lite, w23, out = (tmp_path / d for d in ("lite", "w23", "out"))
    (lite / "AECI" / "mathew_recalculated").mkdir(parents=True)
    litecast_file(lite / "AECI" / "mathew_recalculated" / "AECI_recalculated_2022_2023.csv")
    (w23 / "AECI" / "weather_data").mkdir(parents=True)
    weather("2021-01-01", 1095).to_csv(w23 / "AECI" / "weather_data" / "AECI_aggregated_weather_data.csv",
                                       index=False)
    folder = prepare_region("AECI", lite, None, w23, out)
    assert len(pd.read_csv(folder / "AECI_weather_forecast.csv")) == 183960


def test_prepare_region_writes_four_files(tmp_path):
    lite, w21, w23, out = (tmp_path / d for d in ("lite", "w21", "w23", "out"))
    (lite / "AECI" / "mathew_recalculated").mkdir(parents=True)
    litecast_file(lite / "AECI" / "mathew_recalculated" / "AECI_recalculated_2022_2023.csv")
    (w21 / "AECI" / "2021").mkdir(parents=True)
    weather("2021-01-01", 365).to_csv(w21 / "AECI" / "2021" / "AECI_aggregated_weather_data.csv", index=False)
    (w23 / "AECI" / "weather_data").mkdir(parents=True)
    weather("2022-01-01", 730).to_csv(w23 / "AECI" / "weather_data" / "AECI_aggregated_weather_data.csv", index=False)
    folder = prepare_region("AECI", lite, w21, w23, out)
    assert sorted(os.listdir(folder)) == ["AECI_direct_emissions.csv", "AECI_source_prod_clean.csv",
                                          "AECI_weather_forecast.csv", "sources.json"]
    assert json.load(open(folder / "sources.json")) == {"sources": ["coal", "nat_gas", "wind"]}


REAL = {"lite": os.path.join(RESEARCH, "CarbonCast-SARIMAX-mat", "data"),
        "w21": os.path.join(RESEARCH, "CarbonCast-SARIMAX-mat", "data", "AECI", "weather_data",
                            "AECI_aggregated_weather_data_2021.csv")}


@pytest.mark.skipif(not os.path.exists(REAL["w21"]), reason="local LiteCast and 2021 weather files absent")
def test_prepare_region_on_real_aeci(tmp_path):
    w21 = tmp_path / "w21" / "AECI" / "2021"
    w21.mkdir(parents=True)
    os.symlink(REAL["w21"], w21 / "AECI_aggregated_weather_data.csv")
    folder = prepare_region("AECI", REAL["lite"], tmp_path / "w21", REAL["lite"], tmp_path / "out")
    assert json.load(open(folder / "sources.json")) == {"sources": ["coal", "nat_gas", "wind"]}
    assert len(pd.read_csv(folder / "AECI_weather_forecast.csv")) == 183960
