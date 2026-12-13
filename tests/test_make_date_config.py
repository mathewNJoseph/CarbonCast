import os
import sys

import json5
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_date_config import date_period, history_periods, tier1_config, tier2_config

SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def base(name):
    with open(os.path.join(SRC, name)) as f:
        return json5.load(f)


def test_date_period():
    period = date_period(pd.Timestamp("2023-05-12"))
    assert period == {"PERIOD_20230512": {"DATASET_START": 17544, "DATASET_LIMITER": 38232,
                                          "NUM_TEST_DAYS": 1, "OUT_FILE_SUFFIX": "20230512"}}


def test_history_periods_are_pr15s():
    periods = history_periods(base("firstTierConfig.json"))
    assert [p["DATASET_LIMITER"] for p in periods.values()] == [30648, 35064, 39408, 43824]
    assert {p["DATASET_START"] for p in periods.values()} == {17544}


def test_tier1_config(tmp_path):
    sources = ["nat_gas", "nuclear", "oil", "solar", "other"]
    periods = date_period(pd.Timestamp("2023-05-12"))
    config = tier1_config(base("firstTierConfig.json"), "FPL", sources, "inputs", str(tmp_path), periods)
    region = config["FPL"]
    assert config["REGION"] == ["FPL"]
    assert config["TRAIN_TEST_PERIOD"] == periods
    assert region["SOURCES"] == ["NAT_GAS", "NUCLEAR", "OIL", "SOLAR", "OTHER"]
    assert region["SOURCE_COL"] == [0, 1, 2, 3, 4]
    assert region["PARTIAL_FORECAST_AVAILABILITY_LIST"] == [0] * 5
    assert region["IN_FILE_NAME_PREFIX"] + "source_prod" + config["IN_FILE_NAME_SUFFIX"] == \
        "inputs/FPL/FPL_source_prod_clean.csv"
    assert region["WEATHER_FORECAST_IN_FILE_NAME"] == "inputs/FPL/FPL_weather_forecast.csv"
    assert region["OUT_FILE_NAME_PREFIX"].startswith(str(tmp_path))
    assert region["AGGREGATED_FORECAST_OUT_FILE_NAME"] == f"{tmp_path}/FPL_168hr_forecasts_DA.csv"
    assert config["SAVED_MODEL_LOCATION"].startswith(str(tmp_path))


def test_tier1_config_turns_off_day_ahead_forecasts():
    """DE is configured to use ENTSO-E's day-ahead solar and wind forecasts, which we do not have yet."""
    b = base("firstTierConfig.json")
    assert any(b["DE"]["PARTIAL_FORECAST_AVAILABILITY_LIST"])
    config = tier1_config(b, "DE", ["coal", "solar", "wind"], "inputs", "out", date_period(pd.Timestamp("2023-05-12")))
    assert config["DE"]["PARTIAL_FORECAST_AVAILABILITY_LIST"] == [0, 0, 0]


def test_tier2_config(tmp_path):
    (tmp_path / "data" / "FPL").mkdir(parents=True)
    (tmp_path / "data" / "FPL" / "FPL_168hr_forecasts_DA.csv").write_text(
        "datetime,w1,w2,w3,w4,w5,avg_nat_gas_production_forecast,avg_solar_production_forecast\n")
    b = base("secondTierConfig.json")
    config = tier2_config(b, "FPL", str(tmp_path / "data"), str(tmp_path / "out"), num_val_days=90, num_test_days=1)
    # The concordance version of CarbonCast: SLSQP on the output layer only (decided 2026-12-13), over the base
    # config's full eps grid; every other CONCORDANCE setting unchanged.
    assert config["CONCORDANCE"]["SOLVERS"] == ["slsqp_output"]
    assert config["CONCORDANCE"]["EPS"] == b["CONCORDANCE"]["EPS"] == [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25]
    assert {k: v for k, v in config["CONCORDANCE"].items() if k != "SOLVERS"} == \
        {k: v for k, v in b["CONCORDANCE"].items() if k != "SOLVERS"}
    assert config["REGION_DIRECT"] == ["FPL"]
    assert config["FPL"]["FORECAST_IN_FILE_NAME"] == str(tmp_path / "data" / "FPL" / "FPL_168hr_forecasts_DA.csv")
    assert config["FPL"]["DIRECT_CEF_IN_FILE_NAME"] == str(tmp_path / "data" / "FPL" / "FPL_direct_emissions.csv")
    assert config["FPL"]["DIRECT_CEF_OUT_FILE_NAME_PREFIX"].startswith(str(tmp_path / "out"))
    assert config["DIRECT_SAVED_MODEL_LOCATION"].startswith(str(tmp_path / "out"))
    assert config["FPL"]["NUM_FORECAST_FEATURES"] == 5 + 2
    assert (config["NUM_VAL_DAYS"], config["NUM_TEST_DAYS"]) == (90, 1)
