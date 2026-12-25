"""Step 2, per region and forecast date D: retrain both tiers on everything before D and forecast D's 168 hours.

    python scripts/run_date.py REGION YYYY-MM-DD --inputs DIR --history FILE --out DIR [--epochs N]

Tier 1 trains on 2021-01-01 up to D and forecasts D (make_date_config.date_period). Tier 2, the concordance
version, trains on the history's tier-1 forecasts for 2022-01-01 to D-1 and is tested on tier 1's fresh forecast
for D (build_tier2_input). Writes OUT/<R>/<YYYYMMDD>/: <R>_<YYYYMMDD>_ci_forecast.csv (datetime,
carbon_intensity_actual, avg_carbon_intensity_forecast: the variant chosen on validation, chosen_variant.txt),
every variant's forecast and the concordance summary, tier 1's forecasts, both configs and the models, and `done`
last. A date whose `done` exists is skipped; anything else there is redone.

    python scripts/run_date.py REGION YYYY-MM-DD --inputs DIR --out DIR --window-days L [--epochs N]

With --window-days, CarbonCast sees only the L days before D (the training-length experiment, window_split): four
tier 1 fits on a growing window, the first three forecasting tier 2's training and validation days out of sample
(they replace the history) and the fourth forecasting D; tier 2 trains and validates inside the window. The folder
also keeps each fit's config (tier1_fit<k>_config.json), fits 1-3's forecasts (<R>_168hr_forecasts_DA_fit<k>.csv,
not their models) and window.json. Pass a separate OUT per length.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import firstTierForecasts as ft
import secondTierForecasts as st

from build_tier2_input import tier2_inputs
from make_date_config import date_period, fit_period, tier1_config, tier2_config
from retrain_common import TIER2_TRAIN_START, TIER2_VAL_DAYS
from run_history import copy_into, load_base, make_model_folder, read_sources, set_epochs
from window_split import window_split


def _chosen_variant(prefix: Path) -> str:
    summary = Path(f"{prefix}_concordance_summary_0.csv")
    if not summary.exists():
        return "baseline"
    s = pd.read_csv(summary)
    chosen = s.loc[s["chosen_on_val"].astype(bool), "variant"]
    return chosen.iloc[0] if len(chosen) else "baseline"


def _run_tier1(region, inputs_dir, folder: Path, config_path: Path, periods, epochs, num_val_days=None) -> Path:
    """Run tier 1 over periods, writing into folder; returns its 168-hour forecasts file."""
    folder.mkdir()
    c1 = tier1_config(load_base("firstTierConfig.json"), region, read_sources(inputs_dir, region),
                      str(inputs_dir), str(folder), periods, num_val_days)
    set_epochs(c1, "FIRST_TIER_ANN_MODEL_HYPERPARAMS", epochs)
    make_model_folder(c1, region)
    config_path.write_text(json.dumps(c1, indent=2))
    ft.runFirstTier(str(config_path))
    return folder / f"{region}_168hr_forecasts_DA.csv"


def _read_blocks(path):
    return pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")


def _window_record(split) -> dict:
    day = lambda ts: str(ts.date())
    return {"window_days": split.window_days, "start": day(split.start), "tier1_alone": split.tier1_alone,
            "tier2_train": split.tier2_train, "tier2_val": split.tier2_val,
            "tier2_train_start": day(split.tier2_train_start),
            "fits": [{"train_start": day(f.train_start), "forecast_first": day(f.forecast_first),
                      "forecast_last": day(f.forecast_last), "val_days": f.val_days} for f in split.fits]}


def run_date(region, d, inputs_dir, history_path, out_dir, epochs=None, window_days=None) -> Path:
    d = pd.Timestamp(d)
    final = Path(out_dir) / region / f"{d:%Y%m%d}"
    forecast_file = final / f"{region}_{d:%Y%m%d}_ci_forecast.csv"
    if (final / "done").exists():
        window_file = final / "window.json"
        made_with = json.loads(window_file.read_text())["window_days"] if window_file.exists() else None
        if made_with != window_days:
            describe = lambda w: "the default training" if w is None else f"a {w}-day window"
            raise ValueError(f"{final} was finished with {describe(made_with)}, not {describe(window_days)}: "
                             f"give each window length its own --out")
        return forecast_file
    inputs_dir = Path(inputs_dir).resolve()
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        kept = []                      # extra files for the output folder: (source, name there)
        if window_days is None:
            tier1_config_path = work / "tier1_config.json"
            fresh_path = _run_tier1(region, inputs_dir, work / "tier1", tier1_config_path, date_period(d), epochs)
            history = _read_blocks(history_path)
            train_start, val_days = TIER2_TRAIN_START, TIER2_VAL_DAYS
        else:
            split = window_split(d, window_days)
            history = []
            for k, fit in enumerate(split.fits[:3], 1):
                config_path = work / f"tier1_fit{k}_config.json"
                produced = _run_tier1(region, inputs_dir, work / f"tier1_fit{k}", config_path,
                                      fit_period(fit, f"fit{k}"), epochs, fit.val_days)
                history.append(_read_blocks(produced))
                kept += [(config_path, config_path.name), (produced, f"{region}_168hr_forecasts_DA_fit{k}.csv")]
            history = pd.concat(history)
            fit = split.fits[3]
            tier1_config_path = work / "tier1_fit4_config.json"
            fresh_path = _run_tier1(region, inputs_dir, work / "tier1", tier1_config_path, fit_period(fit, "fit4"),
                                    epochs, fit.val_days)
            (work / "window.json").write_text(json.dumps(_window_record(split), indent=2))
            kept.append((work / "window.json", "window.json"))
            train_start, val_days = split.tier2_train_start, split.tier2_val
        fresh = _read_blocks(fresh_path)

        emissions = pd.read_csv(inputs_dir / region / f"{region}_direct_emissions.csv", parse_dates=["UTC time"],
                                index_col="UTC time")
        # Tier 2 takes its target by position (START_COL = 1), counting the leftover index column CarbonCast's
        # emissions files start with, so that column stays.
        start_col = load_base("secondTierConfig.json")["START_COL"]
        if emissions.columns[start_col] != "carbon_intensity":
            raise ValueError(f"{region}: column {start_col} of the emissions is {emissions.columns[start_col]!r}, "
                             f"not 'carbon_intensity', so tier 2 would forecast the wrong series")
        em_cut, fc_cut, num_val, num_test = tier2_inputs(emissions, history, fresh, d, train_start=train_start,
                                                         val_days=val_days)
        data = work / "data" / region
        data.mkdir(parents=True)
        em_cut.reset_index().to_csv(data / f"{region}_direct_emissions.csv", index=False)
        fc_cut.reset_index().to_csv(data / f"{region}_168hr_forecasts_DA.csv", index=False)

        c2 = tier2_config(load_base("secondTierConfig.json"), region, str(work / "data"), str(work / "tier2"),
                          num_val, num_test)
        set_epochs(c2, "SECOND_TIER_CNN_LSTM_MODEL_HYPERPARAMS", epochs)
        # Tier 2 creates neither the folder its forecasts go to nor its model folder.
        os.makedirs(os.path.dirname(c2[region]["DIRECT_CEF_OUT_FILE_NAME_PREFIX"]), exist_ok=True)
        os.makedirs(c2["DIRECT_SAVED_MODEL_LOCATION"] + region, exist_ok=True)
        (work / "tier2_config.json").write_text(json.dumps(c2, indent=2))
        cwd = os.getcwd()
        os.chdir(work)                 # tier 2 also writes data/<R>/<R>_MAPE_iter0.txt relative to its cwd
        try:
            st.runSecondTier(str(work / "tier2_config.json"), "-d", False)
        finally:
            os.chdir(cwd)

        prefix = Path(c2[region]["DIRECT_CEF_OUT_FILE_NAME_PREFIX"])
        variant = _chosen_variant(prefix)
        chosen = pd.read_csv(f"{prefix}_{variant}_0.csv", parse_dates=["datetime"])
        if len(chosen) != 168 or chosen["datetime"].iloc[0] != d:
            raise ValueError(f"{region} {d.date()}: tier 2's {variant} forecast has {len(chosen)} rows from "
                             f"{chosen['datetime'].iloc[0]}, not 168 from {d}")

        final.mkdir(parents=True, exist_ok=True)
        for item in sorted(prefix.parent.iterdir()):
            copy_into(item, final)
        for item in sorted((work / "tier1").iterdir()):
            if item != fresh_path:
                copy_into(item, final)
        fresh.to_csv(final / f"{region}_168hr_forecasts_DA_{d:%Y%m%d}.csv")
        copy_into(work / "tier2" / "saved_second_tier_models", final)
        copy_into(tier1_config_path, final)
        for src, name in kept:
            shutil.copy2(src, final / name)
        copy_into(work / "tier2_config.json", final)
        chosen[["datetime", "carbon_intensity_actual", "avg_carbon_intensity_forecast"]].to_csv(forecast_file,
                                                                                              index=False)
        (final / "chosen_variant.txt").write_text(variant + "\n")
        (final / "done").write_text("")
    return forecast_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("region")
    parser.add_argument("date")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--history", help="run_history's forecasts; required without --window-days, refused with it")
    parser.add_argument("--window-days", type=int, default=None,
                        help="limit CarbonCast to the L days before the date (training-length experiment)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=None, help="override training epochs (smoke runs only)")
    args = parser.parse_args(argv)
    if args.window_days is None and args.history is None:
        parser.error("--history is required without --window-days")
    if args.window_days is not None and args.history is not None:
        parser.error("--history is not used with --window-days: the window's own tier 1 fits make tier 2's input")
    print(run_date(args.region, args.date, args.inputs, args.history, args.out, args.epochs, args.window_days))


if __name__ == "__main__":
    main()
