"""Step 1, once per region: tier 1's six-month schedule, whose forecasts are tier 2's input history.

    python scripts/run_history.py REGION --inputs DIR --out DIR [--epochs N]

Trains tier 1 on 2021 and forecasts every day of H1 2022, retrains and forecasts H2 2022, and so on through H2
2023 (PR #15's periods), from prepare_litecast_data's files in DIR/<R>/. Writes
OUT/<R>/history/<R>_168hr_forecasts_DA.csv (one 168-hour block per issue day, weather and source forecasts) last,
beside the per-source forecasts, the config and the models; a region whose history file exists is skipped.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import json5
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import common
import firstTierForecasts as ft

from make_date_config import history_periods, tier1_config

SRC = Path(__file__).resolve().parent.parent / "src"
BLOCK = 168
# run_date needs a block for every day from tier 2's start to the day before the last forecast date.
HISTORY_FIRST_DAY, HISTORY_LAST_DAY = pd.Timestamp("2022-01-01"), pd.Timestamp("2023-12-10")


def load_base(name):
    with open(SRC / name) as f:
        return json5.load(f)


def set_epochs(config, key, epochs):
    """Replace a config's training epochs (smoke runs only)."""
    if epochs is not None:
        config[key] = dict(config[key], EPOCH=int(epochs))
    return config


def make_model_folder(config, region):
    """Tier 1 writes its min-max file into SAVED_MODEL_LOCATION/<R>/ before saving any model, and does not create
    the folder; a multi-period run only gets away with it because earlier periods' models create it."""
    os.makedirs(config["SAVED_MODEL_LOCATION"] + region, exist_ok=True)


def read_sources(inputs_dir, region):
    return json.loads((Path(inputs_dir) / region / "sources.json").read_text())["sources"]


def copy_into(src: Path, dst: Path):
    """Copy a file or folder into dst."""
    dst.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst / src.name, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst / src.name)


def run_history(region, inputs_dir, out_dir, epochs=None) -> Path:
    out = Path(out_dir) / region / "history"
    history = out / f"{region}_168hr_forecasts_DA.csv"
    if history.exists():
        return history
    inputs_dir = Path(inputs_dir).resolve()
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        config = tier1_config(load_base("firstTierConfig.json"), region, read_sources(inputs_dir, region),
                              str(inputs_dir), str(work / "tier1"), history_periods(load_base("firstTierConfig.json")))
        set_epochs(config, "FIRST_TIER_ANN_MODEL_HYPERPARAMS", epochs)
        (work / "tier1").mkdir()
        make_model_folder(config, region)
        config_path = work / "tier1_config.json"
        config_path.write_text(json.dumps(config, indent=2))
        ft.runFirstTier(str(config_path))

        produced = work / "tier1" / f"{region}_168hr_forecasts_DA.csv"
        blocks = pd.read_csv(produced, parse_dates=["datetime"], index_col="datetime")
        try:
            common.selectDailyBlocks(blocks, HISTORY_FIRST_DAY, HISTORY_LAST_DAY, BLOCK)
        except ValueError as e:
            days = set(pd.DatetimeIndex(blocks.index[::BLOCK]).normalize())
            gap = [d for d in pd.date_range(HISTORY_FIRST_DAY, HISTORY_LAST_DAY) if d not in days]
            first = f" (first missing {gap[0].date()})" if gap else ""
            raise ValueError(f"{region}: tier 1's history is not one block per day "
                             f"{HISTORY_FIRST_DAY.date()}..{HISTORY_LAST_DAY.date()}{first}: {e}") from e

        for item in sorted((work / "tier1").iterdir()):
            if item != produced:
                copy_into(item, out)
        copy_into(config_path, out)
        shutil.copy2(produced, out / (history.name + ".part"))
        os.replace(out / (history.name + ".part"), history)       # written last: its presence means done
    return history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("region")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=None, help="override training epochs (smoke runs only)")
    args = parser.parse_args(argv)
    print(run_history(args.region, args.inputs, args.out, args.epochs))


if __name__ == "__main__":
    main()
