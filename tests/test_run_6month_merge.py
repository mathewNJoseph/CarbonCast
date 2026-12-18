"""merge_forecast_results joins H1's and H2's forecasts into 2023 files: the default output, every concordance
variant, and `chosen` (each chunk's variant chosen on its own validation half)."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from run_6month_forecasting import merge_forecast_results

PREFIX = "CI_forecast_data/X/X_direct_168hr_CI_forecasts"


def write_chunk(chunk, first_day, n_days, values, chosen):
    """One 168-hour block per day from first_day for each variant in values ({variant: forecast}), the default
    output (the baseline's values) and the concordance summary choosing `chosen`."""
    idx = [t for k in range(n_days) for t in pd.date_range(pd.Timestamp(first_day) + pd.Timedelta(days=k),
                                                           periods=168, freq="h")]
    for variant, value in {**values, "": values["baseline"]}.items():
        name = f"{PREFIX}_{chunk}_{variant}_0.csv" if variant else f"{PREFIX}_{chunk}_0.csv"
        pd.DataFrame({"datetime": idx, "carbon_intensity_actual": 100.0,
                      "avg_carbon_intensity_forecast": value}).to_csv(name, index=False)
    pd.DataFrame({"variant": list(values), "chosen_on_val": [v == chosen for v in values]}).to_csv(
        f"{PREFIX}_{chunk}_concordance_summary_0.csv", index=False)


@pytest.fixture
def chunks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("CI_forecast_data/X")
    write_chunk("H1", "2023-01-01", 2, {"baseline": 1.0, "slsqp_output_eps0.1": 2.0}, chosen="slsqp_output_eps0.1")
    write_chunk("H2", "2023-07-01", 3, {"baseline": 3.0, "slsqp_output_eps0.1": 4.0}, chosen="baseline")


def forecast(name):
    return list(pd.read_csv(f"{PREFIX}_merged_2023{name}.csv")["avg_carbon_intensity_forecast"])


def test_merge_every_variant(chunks):
    assert merge_forecast_results("X", "direct", 0) == f"{PREFIX}_merged_2023.csv"
    assert forecast("") == [1.0] * 336 + [3.0] * 504                     # the default output, as before
    assert forecast("_baseline") == [1.0] * 336 + [3.0] * 504
    assert forecast("_slsqp_output_eps0.1") == [2.0] * 336 + [4.0] * 504
    merged = pd.read_csv(f"{PREFIX}_merged_2023_baseline.csv", parse_dates=["datetime"])
    starts = list(merged["datetime"].iloc[::168])
    assert starts == list(pd.date_range("2023-01-01", periods=2)) + list(pd.date_range("2023-07-01", periods=3))


def test_merge_chosen_per_chunk(chunks):
    merge_forecast_results("X", "direct", 0)
    assert forecast("_chosen") == [2.0] * 336 + [3.0] * 504              # H1 chose eps 0.1, H2 the baseline


def test_merge_without_concordance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("CI_forecast_data/X")
    for chunk in ("H1", "H2"):
        pd.DataFrame({"datetime": pd.date_range("2023-01-01", periods=168, freq="h"),
                      "carbon_intensity_actual": 1.0, "avg_carbon_intensity_forecast": 1.0}).to_csv(
            f"{PREFIX}_{chunk}_0.csv", index=False)
    merge_forecast_results("X", "direct", 0)
    assert sorted(os.listdir("CI_forecast_data/X")) == ["X_direct_168hr_CI_forecasts_H1_0.csv",
                                                        "X_direct_168hr_CI_forecasts_H2_0.csv",
                                                        "X_direct_168hr_CI_forecasts_merged_2023.csv"]


def test_merge_variant_missing_from_h2(chunks):
    os.remove(f"{PREFIX}_H2_slsqp_output_eps0.1_0.csv")
    with pytest.raises(FileNotFoundError, match="slsqp_output_eps0.1"):
        merge_forecast_results("X", "direct", 0)
