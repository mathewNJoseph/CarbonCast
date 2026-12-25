"""run_history and run_date with the two tiers replaced by fakes that read the generated configs and write files in
the real layouts, so these tests check the plumbing: configs, inputs, the chosen variant, what is kept and the
`done` marker. The real tiers run in the local smoke run and on Nautilus."""
import json
import os
import sys

import json5
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_date as rd
import run_history as rh
from retrain_common import row_of

BLOCK = 168
D = pd.Timestamp("2023-05-12")
HOURS = pd.date_range("2019-01-01", "2024-01-03 23:00", freq="h")


def make_inputs(root, region="X"):
    folder = root / region
    folder.mkdir(parents=True)
    pd.DataFrame({"UTC time": HOURS, "coal": 1.0, "wind": 2.0}).to_csv(folder / f"{region}_source_prod_clean.csv",
                                                                        index=False)
    pd.DataFrame({"UTC time": HOURS, "carbon_intensity": np.arange(len(HOURS), dtype=float), "coal": 1.0,
                  "wind": 2.0}).to_csv(folder / f"{region}_direct_emissions.csv")
    (folder / f"{region}_weather_forecast.csv").write_text("datetime,w\n")
    (folder / "sources.json").write_text(json.dumps({"sources": ["coal", "wind"]}))
    return root


def blocks(days):
    frames = [pd.DataFrame({"w1": 0.0, "avg_coal_production_forecast": 1.0, "avg_wind_production_forecast": 2.0},
                           index=pd.date_range(day, periods=BLOCK, freq="h", name="datetime")) for day in days]
    return pd.concat(frames)


def fake_tier1(calls, skip_day=None):
    def run(config_path):
        with open(config_path) as f:
            config = json5.load(f)
        calls.append(config)
        region = config["REGION"][0]
        entry = config[region]
        days = []
        for p in config["TRAIN_TEST_PERIOD"].values():
            end = HOURS[p["DATASET_LIMITER"]]
            days += list(pd.date_range(end - pd.Timedelta(days=p["NUM_TEST_DAYS"]), periods=p["NUM_TEST_DAYS"]))
        days = [d for d in days if d != skip_day]
        blocks(days).to_csv(entry["AGGREGATED_FORECAST_OUT_FILE_NAME"])
        for s in entry["SOURCES"]:
            pd.DataFrame({"datetime": days}).to_csv(f"{entry['OUT_FILE_NAME_PREFIX']}_{s.lower()}_iter0.csv",
                                                    index=False)
        # The real tier 1 writes <SAVED_MODEL_LOCATION><R>_<SOURCE>_min_max_values.txt before saving any model,
        # and does not create the folder.
        if not os.path.isdir(config["SAVED_MODEL_LOCATION"] + region):
            raise FileNotFoundError(config["SAVED_MODEL_LOCATION"] + region)
    return run


def fake_tier2(calls):
    def run(config_path, cef, load_saved):
        with open(config_path) as f:
            config = json5.load(f)
        region = config["REGION_DIRECT"][0]
        calls.append((config, os.path.isdir(os.path.join("data", region))))
        entry = config[region]
        em = pd.read_csv(entry["DIRECT_CEF_IN_FILE_NAME"], parse_dates=["UTC time"], index_col="UTC time")
        target = em.iloc[:, config["START_COL"]]      # the real tier 2 takes its target by position
        start = em.index[-(config["NUM_TEST_DAYS"] + 6) * 24]
        idx = pd.date_range(start, periods=BLOCK, freq="h")
        prefix = entry["DIRECT_CEF_OUT_FILE_NAME_PREFIX"]
        # The real tier 2 creates neither its forecast folder nor its model folder.
        for folder in (os.path.dirname(prefix), config["DIRECT_SAVED_MODEL_LOCATION"] + region):
            if not os.path.isdir(folder):
                raise FileNotFoundError(folder)
        for variant, value in (("baseline", 1.0), ("slsqp_output_eps0.05", 2.0)):
            pd.DataFrame({"datetime": idx, "carbon_intensity_actual": target.loc[idx].values,
                          "avg_carbon_intensity_forecast": value}).to_csv(f"{prefix}_{variant}_0.csv", index=False)
        pd.DataFrame({"variant": ["baseline", "slsqp_output_eps0.05"], "val_C": [0.6, 0.7],
                      "chosen_on_val": [False, True]}).to_csv(f"{prefix}_concordance_summary_0.csv", index=False)
    return run


@pytest.fixture
def setup(tmp_path, monkeypatch):
    t1, t2 = [], []
    monkeypatch.setattr(rd.ft, "runFirstTier", fake_tier1(t1))
    monkeypatch.setattr(rd.st, "runSecondTier", fake_tier2(t2))
    inputs = make_inputs(tmp_path / "inputs")
    history = tmp_path / "history.csv"
    blocks(pd.date_range("2022-01-01", "2023-12-31")).to_csv(history)
    return inputs, history, tmp_path / "out", t1, t2


def test_run_date_writes_one_168_hour_forecast(setup):
    inputs, history, out, _, _ = setup
    path = rd.run_date("X", D, inputs, history, out)
    fc = pd.read_csv(path, parse_dates=["datetime"])
    assert list(fc.columns) == ["datetime", "carbon_intensity_actual", "avg_carbon_intensity_forecast"]
    assert len(fc) == 168 and fc["datetime"].iloc[0] == D
    assert (fc["carbon_intensity_actual"] == np.arange(row_of(D), row_of(D) + 168)).all()   # LiteCast's CI
    assert (fc["avg_carbon_intensity_forecast"] == 2.0).all()        # the variant chosen on validation
    folder = path.parent
    assert (folder / "done").exists() and (folder / "chosen_variant.txt").read_text().strip() == "slsqp_output_eps0.05"
    for kept in ("X_direct_168hr_CI_forecasts_baseline_0.csv", "X_direct_168hr_CI_forecasts_concordance_summary_0.csv",
                 "X_168hr_forecasts_DA_20230512.csv", "tier1_config.json", "tier2_config.json",
                 "saved_first_tier_models", "saved_second_tier_models", "X_ANN_coal_iter0.csv"):
        assert (folder / kept).exists(), kept


def test_run_date_skips_only_when_done_exists(setup):
    inputs, history, out, t1, _ = setup
    folder = out / "X" / "20230512"
    (folder / "saved_first_tier_models").mkdir(parents=True)     # leftovers of a failed attempt
    rd.run_date("X", D, inputs, history, out)
    assert len(t1) == 1
    rd.run_date("X", D, inputs, history, out)
    assert len(t1) == 1                                          # done: nothing runs again


def test_run_date_passes_configs(setup):
    inputs, history, out, t1, t2 = setup
    rd.run_date("X", D, inputs, history, out, epochs=2)
    assert list(t1[0]["TRAIN_TEST_PERIOD"]) == ["PERIOD_20230512"]
    assert t1[0]["FIRST_TIER_ANN_MODEL_HYPERPARAMS"]["EPOCH"] == 2
    config, data_dir_in_cwd = t2[0]
    assert (config["NUM_VAL_DAYS"], config["NUM_TEST_DAYS"]) == (90, 1)
    assert config["SECOND_TIER_CNN_LSTM_MODEL_HYPERPARAMS"]["EPOCH"] == 2
    assert config["CONCORDANCE"]["SOLVERS"] == ["slsqp_output"]    # the concordance version
    assert data_dir_in_cwd                                         # tier 2 writes data/<R>/ relative to its cwd


def test_run_history_checks_its_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(rh.ft, "runFirstTier", fake_tier1([], skip_day=pd.Timestamp("2022-09-03")))
    with pytest.raises(ValueError, match="2022-09-03"):
        rh.run_history("X", make_inputs(tmp_path / "inputs"), tmp_path / "out")


def test_run_history_writes_the_history(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(rh.ft, "runFirstTier", fake_tier1(calls))
    path = rh.run_history("X", make_inputs(tmp_path / "inputs"), tmp_path / "out")
    assert path == tmp_path / "out" / "X" / "history" / "X_168hr_forecasts_DA.csv"
    assert len(calls[0]["TRAIN_TEST_PERIOD"]) == 4
    rh.run_history("X", tmp_path / "inputs", tmp_path / "out")
    assert len(calls) == 1                                        # already there: not rerun


from make_date_config import fit_period
from window_split import window_split


def test_a_window_runs_four_tier1_fits_then_tier2(setup, monkeypatch):
    inputs, _, out, t1, t2 = setup
    s = window_split(D, 91)
    first_rows, fake = [], rd.st.runSecondTier

    def recording(config_path, *args):     # tier 2's input lives in run_date's temporary folder
        with open(config_path) as f:
            name = json5.load(f)["X"]["DIRECT_CEF_IN_FILE_NAME"]
        first_rows.append(pd.read_csv(name, parse_dates=["UTC time"])["UTC time"].iloc[0])
        fake(config_path, *args)
    monkeypatch.setattr(rd.st, "runSecondTier", recording)
    path = rd.run_date("X", D, inputs, None, out, window_days=91)
    assert [c["TRAIN_TEST_PERIOD"] for c in t1] == [fit_period(f, f"fit{k}") for k, f in enumerate(s.fits, 1)]
    assert [c["NUM_VAL_DAYS"] for c in t1] == [5, 8, 11, 14]       # 15% of 36, 54, 73 and 91 days
    config, _ = t2[0]
    assert (config["NUM_VAL_DAYS"], config["NUM_TEST_DAYS"]) == (18, 1)
    assert first_rows == [s.tier2_train_start]
    folder = path.parent
    assert (folder / "done").exists() and len(pd.read_csv(path)) == 168
    window = json.loads((folder / "window.json").read_text())
    assert (window["window_days"], window["tier1_alone"], window["tier2_train"], window["tier2_val"]) == (91, 36, 37, 18)
    for k in range(1, 5):
        assert (folder / f"tier1_fit{k}_config.json").exists()
    for k in range(1, 4):
        assert (folder / f"X_168hr_forecasts_DA_fit{k}.csv").exists()
    assert not (folder / "tier1_config.json").exists()


def test_a_gap_in_a_fits_forecasts_fails_naming_the_day(tmp_path, monkeypatch):
    s = window_split(D, 91)
    gap = s.fits[1].forecast_first + pd.Timedelta(days=2)
    monkeypatch.setattr(rd.ft, "runFirstTier", fake_tier1([], skip_day=gap))
    monkeypatch.setattr(rd.st, "runSecondTier", fake_tier2([]))
    with pytest.raises(ValueError, match=str(gap.date())):
        rd.run_date("X", D, make_inputs(tmp_path / "inputs"), None, tmp_path / "out", window_days=91)
    assert not (tmp_path / "out" / "X" / "20230512" / "done").exists()


def test_two_lengths_write_separate_folders(setup):
    inputs, _, out, _, _ = setup
    a = rd.run_date("X", D, inputs, None, out / "w24", window_days=24)
    b = rd.run_date("X", D, inputs, None, out / "w42", window_days=42)
    assert (a.parent / "done").exists() and (b.parent / "done").exists() and a.parent != b.parent
    assert json.loads((a.parent / "window.json").read_text())["window_days"] == 24
    assert json.loads((b.parent / "window.json").read_text())["window_days"] == 42


def test_the_command_line_needs_a_history_only_without_a_window(setup):
    inputs, _, out, _, _ = setup
    with pytest.raises(SystemExit):
        rd.main(["X", "2023-05-12", "--inputs", str(inputs), "--out", str(out)])
    rd.main(["X", "2023-05-12", "--inputs", str(inputs), "--out", str(out), "--window-days", "24"])
    assert (out / "X" / "20230512" / "done").exists()


def test_a_finished_folder_from_another_length_or_mode_is_refused(setup):
    inputs, history, out, t1, _ = setup
    rd.run_date("X", D, inputs, None, out, window_days=24)
    with pytest.raises(ValueError, match="24"):
        rd.run_date("X", D, inputs, None, out, window_days=42)        # same OUT, another length
    with pytest.raises(ValueError, match="24"):
        rd.run_date("X", D, inputs, history, out)                     # same OUT, default mode
    assert rd.run_date("X", D, inputs, None, out, window_days=24).exists()   # the same length: skipped
    assert len(t1) == 4


def test_the_command_line_refuses_a_history_with_a_window(setup, capsys):
    inputs, history, out, t1, _ = setup
    with pytest.raises(SystemExit):
        rd.main(["X", "2023-05-12", "--inputs", str(inputs), "--out", str(out), "--history", str(history),
                 "--window-days", "24"])
    assert "--history is not used with --window-days" in capsys.readouterr().err
    assert t1 == []                                                # nothing ran
