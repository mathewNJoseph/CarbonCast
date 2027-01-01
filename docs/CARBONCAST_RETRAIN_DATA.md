# CarbonCast retrained at each LiteCast date: where the forecasts are

CarbonCast forecasts for comparison with LiteCast forecast for forecast: both tiers retrained on everything before
each forecast date D, at D 00:00 UTC, for 49 regions (42 until 2026-12-17), and a six-month H1/H2 2023 run of
tier 2. Design:
`docs/superpowers/specs/2026-12-12-litecast-matched-retraining-design.md`.

## Forecasts

On the `spatial-rook` PVC under `/spatial-rook/carboncast_retrain/`, copied to
`nautilus_runs/carboncast_retrain/` here:

```
dates/<REGION>/<YYYYMMDD>/<REGION>_<YYYYMMDD>_ci_forecast.csv
```

- **Columns:** `datetime`, `carbon_intensity_actual`, `avg_carbon_intensity_forecast`. 168 hourly rows from D
  00:00 UTC. gCO2/kWh, direct emissions.
- **Actuals:** LiteCast's own `carbon_intensity` (`CarbonCast-SARIMAX-mat/data/<R>/mathew_recalculated/`), so both
  models are scored against the same values.
- **Which forecast:** tier 2 is the concordance version, SLSQP on the output layer at eps 0, 0.01, 0.1, 0.25, 0.5,
  0.75 and 1. The
  file holds the variant chosen on the 90 validation days before D, named in `chosen_variant.txt`. Every variant's
  forecast (`<R>_direct_168hr_CI_forecasts_<variant>_0.csv`, the baseline included) and the concordance summary
  (`..._concordance_summary_0.csv`) are in the same folder.
- **Also kept:** tier 1's per-source forecasts (`<R>_ANN_<source>_iter0.csv`), its forecast block for D
  (`<R>_168hr_forecasts_DA_<YYYYMMDD>.csv`), both configs, both tiers' saved models, and `done` (written last).

## Six-month H1/H2 2023 forecasts

`halfyear/<REGION>/`, made by `scripts/run_6month_forecasting.py` in a working folder whose
`data/<R>/<R>_168hr_forecasts_DA.csv` is the region's tier-1 history and whose `data/<R>/<R>_direct_emissions.csv`
is the prepared emissions:

| Chunk | Train | Validate | Forecast start days |
| --- | --- | --- | --- |
| H1 | Jan-Jun 2022 | Jul-Dec 2022 | 2023-01-01 to 2023-06-30 |
| H2 | Jul-Dec 2022 | Jan-Jun 2023 | 2023-07-01 to the last day the history and actuals support (2023-12-28) |

- **`CI_forecast_data/`:** per chunk, every variant's forecast
  (`<R>_direct_168hr_CI_forecasts_H1_<variant>_0.csv`: the baseline plus SLSQP output at the 7 eps), the default
  output (`..._H1_0.csv`, the baseline) and the concordance summary (which variant that chunk chose on
  validation).
- **Merged:** `..._merged_2023_<variant>.csv`, H1's blocks then H2's, one 168-hour block per start day, with the
  columns `datetime`, `carbon_intensity_actual` and `avg_carbon_intensity_forecast`. There is one file per
  variant, plus `..._merged_2023_chosen.csv` (each chunk's chosen variant) and `..._merged_2023.csv` (the default
  output).
- **Also kept:** `saved_second_tier_models/`, and `done`, written by the Job only when the run succeeded.

## Tier 2's input history

`history/<REGION>/history/<REGION>_168hr_forecasts_DA.csv`: tier 1's six-month schedule (train on 2021, forecast
H1 2022, retrain, ..., H2 2023), one 168-hour block per issue day. Tier 2 at D learns from its blocks for
2022-01-01 to D-1.

## Dates

| Step | Dates | Source |
| --- | --- | --- |
| pilot | 2023-05-12 | the first of the five |
| five | 2023-05-12, 2023-06-27, 2023-07-14, 2023-07-17, 2023-08-01 | the midnight starts among LiteCast's 120 evaluation starts (`eval_dates_120.txt`) |
| thirty | 30 days, 2023-01-11 to 2023-12-10 (`scripts/retrain_dates_thirty.txt`) | LiteCast's every-hour run, batch 1 (`hourly_days.txt`). Not run: replaced by biweekly |
| biweekly | 26 days, 2023-01-04 to 2023-12-18 (`scripts/retrain_dates_biweekly.txt`) | **The evaluation dates** from 2026-12-17: one seeded day in every other week of 2023 (`scripts/make_biweekly_dates.py`), the same in every region |

## Regions

`scripts/retrain_regions.txt`: the 49 regions of LiteCast's daily run
(`sarimax_concordance/src_clean/daily_2023/days.py`). These are its 44 evaluation regions plus ERCO, FI, HR, RS and
SE. The five-date run used the 42 without PACW and MISO. The data for the 7 added regions is in
`sarimax_concordance/data`.

Each region's sources are its LiteCast file's columns. For example, MISO has nuclear and no oil, unlike its
CarbonCast config. No region uses the grid operator's day-ahead solar and wind forecasts yet.

**Weather in the repos (2027-01-01):** `data/<R>/weather_data/<R>_aggregated_weather_data.csv` in
CarbonCast-SARIMAX-mat and sarimax_concordance now covers 2021-2023 (1,095 daily 168-hour blocks), copied from
`inputs/<R>/<R>_weather_forecast.csv`. Its 2022-2023 rows are the earlier 2022-2023 file's (equal to within
6e-14). `prepare_litecast_data.py` uses it as it is; `--weather2021-root` is needed only for older copies that
start in 2022.

Notes on the 7 regions added on 2026-12-17:
- **Weather:** their 2021 weather is from the `weather-data` PVC (`retraining_archive/<R>/2021/`), where ERCO's
  folder is named `ERCOT`. It passed the structure, New-Year and wind checks against the 2022-2023 files (plan Task
  11). It is in `s3://mathew_ucsc/carboncast_retrain/weather_2021_new7.tar.gz`, with ERCO under `ERCOT/`.
- **ERCO's start:** its LiteCast file starts at 2019-01-01 07:00. `prepare_litecast_data.py` fills the 7 missing
  hours from 07:00's values. Neither tier reads anything before 2021.
- **Sources that start late:** these are zero in LiteCast's file until partway through:
  - RS wind (until 2022, about 1.6% of generation);
  - SE solar (until 2022, about 0.5%);
  - FI solar (until 2023, about 0.4%).

  Tier 1's models for them forecast about zero until they retrain on data with generation. LiteCast's carbon
  intensity comes from the same files.

## Running

```
python scripts/prepare_litecast_data.py --litecast-root ... --weather2223-root ... --out-root inputs
python scripts/run_history.py REGION --inputs inputs --out out
python scripts/run_date.py REGION 2023-05-12 --inputs inputs --history out/REGION/history/REGION_168hr_forecasts_DA.csv --out out
# H1/H2 2023, in a folder with data/REGION/ staged from inputs/REGION/REGION_direct_emissions.csv and the history:
python scripts/make_region_config.py src/secondTierConfig.json REGION src/secondTierConfig_REGION.json --solvers slsqp_output --eps 0 0.01 0.1 0.25 0.5 0.75 1
python scripts/run_6month_forecasting.py src/secondTierConfig_REGION.json --direct --region REGION
```
On Nautilus these run as Indexed Jobs (`sarimax_concordance/k8s/carboncast_history_job.yaml`,
`carboncast_retrain_date_job.yaml`).
