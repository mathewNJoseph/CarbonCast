"""Prepare LiteCast's data for CarbonCast's per-date retraining, one folder per region.

    python scripts/prepare_litecast_data.py --litecast-root ../CarbonCast-SARIMAX-mat/data \
        --weather2223-root ../CarbonCast-SARIMAX-mat/data --out-root prepared [R ...]

Reads, per region R:
- <litecast-root>/<R>/mathew_recalculated/<R>_recalculated_2022_2023.csv: LiteCast's hourly carbon intensity and
  generation by source, 2019-01-01 to 2024-01-03 23:00 despite the name;
- <weather2223-root>/<R>/weather_data/<R>_aggregated_weather_data.csv: the weather. Since 2027-01-01 this file
  covers 2021-2023 and is used as it is;
- only if that file starts in 2022 (the older copies), <weather2021-root>/<R>/2021/<R>_aggregated_weather_data.csv:
  2021's weather (the weather-data PVC's layout), put in front of it.

Writes <out-root>/<R>/: <R>_source_prod_clean.csv (tier 1's input: UTC time and one column per source),
<R>_direct_emissions.csv (tier 2's target and the actuals: LiteCast's carbon_intensity and sources),
<R>_weather_forecast.csv (2021-2023 weather, one block of 168 hourly rows per day) and sources.json.
The sources are LiteCast's columns, not firstTierConfig.json's lists, which differ for some regions.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from retrain_common import DATA_START, HORIZON_HOURS, TIER1_TRAIN_START, regions

DATA_END = pd.Timestamp("2024-01-03 23:00")
WEATHER_FIRST_DAY = pd.Timestamp("2021-01-01")
WEATHER_LAST_DAY = pd.Timestamp("2023-12-31")


def split_litecast(path):
    """LiteCast's file as (source production, emissions, source names), after checking every hour is there once
    and nothing is missing."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])   # a saved index, not data
    df["UTC time"] = pd.to_datetime(df["UTC time"])
    first = df["UTC time"].iloc[0]
    if first > DATA_START:
        # Row numbers count from DATA_START, but neither tier reads anything before TIER1_TRAIN_START, so hours
        # missing only at the very start (ERCO's file starts at 2019-01-01 07:00) are filled from the first hour.
        if first > TIER1_TRAIN_START:
            raise ValueError(f"{path}: starts at {first}, after {TIER1_TRAIN_START}, the first hour tier 1 trains on")
        lead = pd.date_range(DATA_START, first - pd.Timedelta(hours=1), freq="h")
        filler = pd.DataFrame([df.iloc[0]] * len(lead)).assign(**{"UTC time": lead})
        df = pd.concat([filler, df], ignore_index=True)
        print(f"{path}: filled {len(lead)} hours before {first} from that hour (never read: before "
              f"{TIER1_TRAIN_START.date()})")
    expected = pd.date_range(DATA_START, DATA_END, freq="h")
    hours = pd.DatetimeIndex(df["UTC time"])
    if not hours.equals(expected):
        missing = expected.difference(hours)
        where = f"missing {missing[0]}" if len(missing) else "duplicated or out of order"
        raise ValueError(f"{path}: hours from {DATA_START} to {DATA_END} not each present once ({where})")
    nan = df.isna().any(axis=1)
    if nan.any():
        raise ValueError(f"{path}: missing values at {df.loc[nan, 'UTC time'].iloc[0]}")
    sources = [c for c in df.columns if c not in ("UTC time", "carbon_intensity")]
    emissions = df[["UTC time", "carbon_intensity"] + sources].reset_index(drop=True)
    production = df[["UTC time"] + sources].reset_index(drop=True)
    return production, emissions, sources


def _check_blocks(w, first_day, n_days, what):
    if len(w) != n_days * HORIZON_HOURS:
        days = pd.to_datetime(w["datetime"].iloc[::HORIZON_HOURS])
        expected = pd.date_range(first_day, periods=n_days, freq="D")
        gap = expected.difference(days.dt.normalize())
        raise ValueError(f"{what}: {len(w)} rows, not {n_days} blocks of {HORIZON_HOURS}"
                         + (f"; first missing day {gap[0].date()}" if len(gap) else ""))
    times = pd.to_datetime(w["datetime"]).to_numpy().reshape(n_days, HORIZON_HOURS)
    expected = (pd.date_range(first_day, periods=n_days, freq="D").to_numpy()[:, None]
                + pd.to_timedelta(range(HORIZON_HOURS), unit="h").to_numpy()[None, :])
    bad = (times != expected).any(axis=1)
    if bad.any():
        day = (first_day + pd.Timedelta(days=int(bad.argmax()))).date()
        raise ValueError(f"{what}: the block for {day} does not run hourly from {day} 00:00")


def join_weather(w2021, w2022_23):
    """2021's 365 daily blocks followed by 2022-2023's 730, checked block by block. If w2022_23 already starts on
    2021-01-01 it must hold all 1,095 blocks and is returned as it is; w2021 is then not needed (may be None)."""
    if pd.Timestamp(w2022_23["datetime"].iloc[0]) == WEATHER_FIRST_DAY:
        _check_blocks(w2022_23, WEATHER_FIRST_DAY, 1095, "2021-2023 weather")
        return w2022_23.reset_index(drop=True)
    if w2021 is None:
        raise ValueError("the weather file starts in 2022, so 2021's weather (--weather2021-root) is needed")
    _check_blocks(w2021, WEATHER_FIRST_DAY, 365, "2021 weather")
    _check_blocks(w2022_23, pd.Timestamp("2022-01-01"), 730, "2022-2023 weather")
    return pd.concat([w2021, w2022_23], ignore_index=True)


def prepare_region(region, litecast_root, weather2021_root, weather2223_root, out_root):
    """Write the region's four files under out_root/region and return that folder."""
    production, emissions, sources = split_litecast(
        Path(litecast_root) / region / "mathew_recalculated" / f"{region}_recalculated_2022_2023.csv")
    w23 = pd.read_csv(Path(weather2223_root) / region / "weather_data" / f"{region}_aggregated_weather_data.csv")
    w21 = None
    if weather2021_root is not None and pd.Timestamp(w23["datetime"].iloc[0]) != WEATHER_FIRST_DAY:
        w21 = pd.read_csv(Path(weather2021_root) / region / "2021" / f"{region}_aggregated_weather_data.csv")
    weather = join_weather(w21, w23)
    folder = Path(out_root) / region
    folder.mkdir(parents=True, exist_ok=True)
    production.to_csv(folder / f"{region}_source_prod_clean.csv", index=False)
    emissions.to_csv(folder / f"{region}_direct_emissions.csv")
    weather.to_csv(folder / f"{region}_weather_forecast.csv", index=False)
    (folder / "sources.json").write_text(json.dumps({"sources": sources}))
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--litecast-root", required=True)
    parser.add_argument("--weather2021-root", help="only needed when the weather files start in 2022")
    parser.add_argument("--weather2223-root", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("regions", nargs="*", help="default: all 49")
    args = parser.parse_args(argv)
    for region in args.regions or regions():
        folder = prepare_region(region, args.litecast_root, args.weather2021_root, args.weather2223_root,
                                args.out_root)
        print(f"{region}: {folder}")


if __name__ == "__main__":
    main()
