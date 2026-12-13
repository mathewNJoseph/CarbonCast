"""Step 2, per region and forecast date D: retrain both tiers on everything before D and forecast D's 168 hours.

    python scripts/run_date.py REGION YYYY-MM-DD --inputs DIR --history FILE --out DIR [--epochs N]

Tier 1 trains on 2021-01-01 up to D and forecasts D (make_date_config.date_period). Tier 2, the concordance
version, trains on the history's tier-1 forecasts for 2022-01-01 to D-1 and is tested on tier 1's fresh forecast
for D (build_tier2_input). Writes OUT/<R>/<YYYYMMDD>/: <R>_<YYYYMMDD>_ci_forecast.csv (datetime,
carbon_intensity_actual, avg_carbon_intensity_forecast: the variant chosen on validation, chosen_variant.txt),
every variant's forecast and the concordance summary, tier 1's forecasts, both configs and the models, and `done`
last. A date whose `done` exists is skipped; anything else there is redone.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import firstTierForecasts as ft
import secondTierForecasts as st

from build_tier2_input import tier2_inputs
from make_date_config import date_period, tier1_config, tier2_config
from run_history import copy_into, load_base, make_model_folder, read_sources, set_epochs


def _chosen_variant(prefix: Path) -> str:
    summary = Path(f"{prefix}_concordance_summary_0.csv")
    if not summary.exists():
        return "baseline"
    s = pd.read_csv(summary)
    chosen = s.loc[s["chosen_on_val"].astype(bool), "variant"]
    return chosen.iloc[0] if len(chosen) else "baseline"


def run_date(region, d, inputs_dir, history_path, out_dir, epochs=None) -> Path:
    d = pd.Timestamp(d)
    final = Path(out_dir) / region / f"{d:%Y%m%d}"
    forecast_file = final / f"{region}_{d:%Y%m%d}_ci_forecast.csv"
    if (final / "done").exists():
        return forecast_file
    inputs_dir = Path(inputs_dir).resolve()
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "tier1").mkdir()
        c1 = tier1_config(load_base("firstTierConfig.json"), region, read_sources(inputs_dir, region),
                          str(inputs_dir), str(work / "tier1"), date_period(d))
        set_epochs(c1, "FIRST_TIER_ANN_MODEL_HYPERPARAMS", epochs)
        make_model_folder(c1, region)
        (work / "tier1_config.json").write_text(json.dumps(c1, indent=2))
        ft.runFirstTier(str(work / "tier1_config.json"))
        fresh_path = work / "tier1" / f"{region}_168hr_forecasts_DA.csv"
        fresh = pd.read_csv(fresh_path, parse_dates=["datetime"], index_col="datetime")

        history = pd.read_csv(history_path, parse_dates=["datetime"], index_col="datetime")
        emissions = pd.read_csv(inputs_dir / region / f"{region}_direct_emissions.csv", parse_dates=["UTC time"],
                                index_col="UTC time")
        # Tier 2 takes its target by position (START_COL = 1), counting the leftover index column CarbonCast's
        # emissions files start with, so that column stays.
        start_col = load_base("secondTierConfig.json")["START_COL"]
        if emissions.columns[start_col] != "carbon_intensity":
            raise ValueError(f"{region}: column {start_col} of the emissions is {emissions.columns[start_col]!r}, "
                             f"not 'carbon_intensity', so tier 2 would forecast the wrong series")
        em_cut, fc_cut, num_val, num_test = tier2_inputs(emissions, history, fresh, d)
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
        copy_into(work / "tier1_config.json", final)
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
    parser.add_argument("--history", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=None, help="override training epochs (smoke runs only)")
    args = parser.parse_args(argv)
    print(run_date(args.region, args.date, args.inputs, args.history, args.out, args.epochs))


if __name__ == "__main__":
    main()
