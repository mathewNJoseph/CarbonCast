"""Tier 1 and tier 2 configs for one retraining run of one region.

Tier 1 reads rows [DATASET_START, DATASET_LIMITER) of the hourly data and forecasts from the last NUM_TEST_DAYS
of them (firstTierForecasts.initialize, common.splitDataset), so a single forecast at D has
DATASET_LIMITER = row_of(D) + 24 and NUM_TEST_DAYS = 1. Its training starts 2021-01-01 (row 17,544).

Every region runs with PARTIAL_FORECAST_AVAILABILITY_LIST at 0: the 20 European regions and CISO are configured
to take the grid operator's day-ahead solar and wind forecasts for the first 24 hours, which we do not have yet
(see the design doc's Decisions).
"""
import copy
import os

import pandas as pd

from make_region_config import region_config
from retrain_common import CONCORDANCE_EPS, CONCORDANCE_SOLVERS, TIER1_TRAIN_START, row_of


def history_periods(base1: dict) -> dict:
    """Tier 1's six-month schedule (PR #15), as in the base config: train from 2021 and forecast every day of H1
    2022, H2 2022, H1 2023 and H2 2023."""
    return copy.deepcopy(base1["TRAIN_TEST_PERIOD"])


def date_period(d) -> dict:
    """One period that trains on 2021-01-01 up to D and makes the single forecast issued at D."""
    d = pd.Timestamp(d)
    return {f"PERIOD_{d:%Y%m%d}": {"DATASET_START": row_of(TIER1_TRAIN_START),
                                   "DATASET_LIMITER": row_of(d) + 24,
                                   "NUM_TEST_DAYS": 1,
                                   "OUT_FILE_SUFFIX": f"{d:%Y%m%d}"}}


def fit_period(fit, name: str) -> dict:
    """One period for a training-window fit (window_split.Fit): trains from fit.train_start up to
    fit.forecast_first and forecasts every day from fit.forecast_first to fit.forecast_last."""
    days = (fit.forecast_last - fit.forecast_first).days + 1
    return {f"PERIOD_{name}": {"DATASET_START": row_of(fit.train_start),
                               "DATASET_LIMITER": row_of(fit.forecast_last) + 24,
                               "NUM_TEST_DAYS": days,
                               "OUT_FILE_SUFFIX": name}}


def tier1_config(base1: dict, region: str, sources: list, inputs_dir: str, out_dir: str, periods: dict,
                 num_val_days: int | None = None) -> dict:
    """The base tier 1 config set up to run region from inputs_dir/<R>/ (prepare_litecast_data's files) over
    periods, writing everything under out_dir. num_val_days, when given, replaces the base config's NUM_VAL_DAYS,
    which tier 1 applies to every period."""
    config = copy.deepcopy(base1)
    if num_val_days is not None:
        config["NUM_VAL_DAYS"] = int(num_val_days)
    config["REGION"] = [region]
    config["TRAIN_TEST_PERIOD"] = copy.deepcopy(periods)
    config["SAVED_MODEL_LOCATION"] = os.path.join(out_dir, "saved_first_tier_models") + "/"
    entry = dict(config.get(region, {}))
    entry.update({
        "IN_FILE_NAME_PREFIX": f"{inputs_dir}/{region}/{region}_",
        "WEATHER_FORECAST_IN_FILE_NAME": f"{inputs_dir}/{region}/{region}_weather_forecast.csv",
        "OUT_FILE_NAME_PREFIX": f"{out_dir}/{region}_ANN",
        "AGGREGATED_FORECAST_OUT_FILE_NAME": f"{out_dir}/{region}_168hr_forecasts_DA.csv",
        "SOURCES": [s.upper() for s in sources],
        "SOURCE_COL": list(range(len(sources))),
        "PARTIAL_FORECAST_AVAILABILITY_LIST": [0] * len(sources),
        "PARTIAL_FORECAST_HOURS": entry.get("PARTIAL_FORECAST_HOURS", 24),
    })
    entry.pop("AGGREGATED_FORECAST_OUT_FILE_NAME_ISSUANCE", None)
    config[region] = entry
    return config


def tier2_config(base2: dict, region: str, data_dir: str, out_dir: str, num_val_days: int,
                 num_test_days: int) -> dict:
    """The base tier 2 config as the concordance version of CarbonCast: the baseline plus SLSQP on the output layer
    at CONCORDANCE_EPS (the base config's other CONCORDANCE settings unchanged), reading
    data_dir/<R>/<R>_direct_emissions.csv and <R>_168hr_forecasts_DA.csv and writing forecasts and models under
    out_dir."""
    config = copy.deepcopy(region_config(base2, region, data_dir=data_dir, eps=CONCORDANCE_EPS,
                                         solvers=CONCORDANCE_SOLVERS))
    config[region]["DIRECT_CEF_OUT_FILE_NAME_PREFIX"] = os.path.join(
        out_dir, "CI_forecast_data", region, f"{region}_direct_168hr_CI_forecasts")
    config["DIRECT_SAVED_MODEL_LOCATION"] = os.path.join(out_dir, "saved_second_tier_models", "direct") + "/"
    config["NUM_VAL_DAYS"] = num_val_days
    config["NUM_TEST_DAYS"] = num_test_days
    return config
