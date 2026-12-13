# CarbonCast retrained at each LiteCast date: where the forecasts are

CarbonCast forecasts for comparison with LiteCast forecast for forecast: both tiers retrained on everything before
each forecast date D, at D 00:00 UTC, for 42 regions. Design:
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
- **Which forecast:** tier 2 is the concordance version, SLSQP on the output layer at eps 0, 0.005, 0.01, 0.02,
  0.05, 0.1 and 0.25. The
  file holds the variant chosen on the 90 validation days before D, named in `chosen_variant.txt`. Every variant's
  forecast (`<R>_direct_168hr_CI_forecasts_<variant>_0.csv`, the baseline included) and the concordance summary
  (`..._concordance_summary_0.csv`) are in the same folder.
- **Also kept:** tier 1's per-source forecasts (`<R>_ANN_<source>_iter0.csv`), its forecast block for D
  (`<R>_168hr_forecasts_DA_<YYYYMMDD>.csv`), both configs, both tiers' saved models, and `done` (written last).

## Tier 2's input history

`history/<REGION>/history/<REGION>_168hr_forecasts_DA.csv`: tier 1's six-month schedule (train on 2021, forecast
H1 2022, retrain, ..., H2 2023), one 168-hour block per issue day. Tier 2 at D learns from its blocks for
2022-01-01 to D-1.

## Dates

| Step | Dates | Source |
| --- | --- | --- |
| pilot | 2023-05-12 | the first of the five |
| five | 2023-05-12, 2023-06-27, 2023-07-14, 2023-07-17, 2023-08-01 | the midnight starts among LiteCast's 120 evaluation starts (`eval_dates_120.txt`) |
| thirty | 30 days, 2023-01-11 to 2023-12-10 (`scripts/retrain_dates_thirty.txt`) | LiteCast's every-hour run, batch 1 (`hourly_days.txt`) |

## Regions

`scripts/retrain_regions.txt`: LiteCast's 44 evaluation regions without PACW (no 2021 generation data) and MISO
(its CarbonCast source list lacks nuclear). Each region's sources are LiteCast's file's columns. No region uses the
grid operator's day-ahead solar and wind forecasts yet.

## Running

```
python scripts/prepare_litecast_data.py --litecast-root ... --weather2021-root ... --weather2223-root ... --out-root inputs
python scripts/run_history.py REGION --inputs inputs --out out
python scripts/run_date.py REGION 2023-05-12 --inputs inputs --history out/REGION/history/REGION_168hr_forecasts_DA.csv --out out
```
On Nautilus these run as Indexed Jobs (`sarimax_concordance/k8s/carboncast_history_job.yaml`,
`carboncast_retrain_date_job.yaml`).
