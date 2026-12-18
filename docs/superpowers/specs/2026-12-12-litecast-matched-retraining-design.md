# CarbonCast retrained at each LiteCast forecast date

> **2026-12-17:** extended to 49 regions, a six-month H1/H2 2023 run, and 26 evaluation dates that replace the
> thirty-date step. See "Extension (2026-12-17)" at the end.

## Why

CarbonCast and LiteCast are to be compared forecast for forecast. LiteCast fits a new model at every forecast
start, using only the data available before it. CarbonCast is normally retrained every six months. For a fair
comparison, CarbonCast is retrained at each forecast date too, on everything before that date, and then forecasts
the same 168 hours LiteCast does.

## Goals

- For each chosen date D and each of 42 of LiteCast's 44 evaluation regions (all but PACW and MISO), a CarbonCast
  carbon-intensity forecast for D 00:00 UTC to D+7d, made only from data before D. Both tiers are retrained at D.
- Scored against the same actual carbon intensity LiteCast is scored against.
- Built up in three steps: 1 date, then 5, then 30 (Dates).

## Non-goals

- Forecast starts other than 00:00 UTC. LiteCast's every-hour run also forecasts from 01:00 to 23:00; those
  starts are a possible later step (below), not part of this work.
- Changing CarbonCast's models, features or hyperparameters. This retrains CarbonCast as it is.
- LiteCast's runs. Its forecasts for these starts come from its every-hour run (see Dependencies).

## Anti-goals

- **Leakage.** Nothing that produces the forecast for D may have seen data from D onward: not tier 1's training,
  not tier 2's training, not the data scaling, not validation-based early stopping. A leak would make CarbonCast
  look better than it is and invalidate the comparison.
- **Different actuals.** Both models must be scored against the same carbon intensity, LiteCast's.

## Decisions made with the user

- **History:** at each D, CarbonCast trains on all data from 2021-01-01 up to D, its usual expanding window. It
  does not get LiteCast's 3-week window.
- **Start times:** midnight only (00:00 UTC), one forecast per date.
- **Regions:** LiteCast's 44 evaluation regions (`CarbonCast-SARIMAX-mat/src_clean/eval_2023/data/regions.txt`)
  except PACW and MISO (decided 2026-12-12, both dropped for now). 42 regions.
  - PACW: its generation data starts 2021-12-01, so tier 1 has no 2021 to train on.
  - MISO: CarbonCast's config lists oil and not nuclear, while LiteCast's data has nuclear at 14.7% of 2021-2023
    generation and no oil. Left out until its source list is sorted out.
- **Sources:** each region's tier-1 sources come from the columns of LiteCast's file, not from
  `firstTierConfig.json`. They differ for four regions (shares of 2021-2023 generation in LiteCast's data):
  BE (config lists coal; LiteCast has none, Belgium's last coal plant closed in 2016), FPL (LiteCast has oil at
  0.00%, the config does not), SRP (config lists oil; LiteCast has none), MISO (above). BE, FPL and SRP are kept
  with LiteCast's sources.
- **Concordance CarbonCast (decided 2026-12-12, narrowed 2026-12-13).** Tier 2 is the concordance version with
  one solver, SLSQP on the output layer (`slsqp_output`), at eps 0, 0.01, 0.1, 0.25, 0.5, 0.75 and 1 (training MSE
  allowed up to double the baseline's; the tier-2 study's grid stopped at 0.25). The base config's other
  `CONCORDANCE` settings are unchanged.
  SLSQP was the best solver in the 18-region study (-1.31 points of continuous extra carbon, 15 of 18 regions
  better); running only it keeps each date's tier 2 to a baseline and 7 variants instead of 21. (The local smoke
  run used three eps, 0, 0.05 and 0.25, to finish quickly.) Each date saves the baseline and the variants with the concordance summary; the forecast
  compared with LiteCast is the variant chosen on validation (`chosen_on_val`), with the baseline kept alongside.
- **Day-ahead solar and wind forecasts: off for now.** The 20 European regions and CISO are configured to replace
  tier 1's first 24 hours of solar and wind with the grid operator's day-ahead forecast
  (`PARTIAL_FORECAST_AVAILABILITY_LIST`, `PARTIAL_FORECAST_HOURS` = 24): ENTSO-E for Europe, CAISO OASIS for
  CISO. We do not have them yet: ENTSO-E API access was requested on 2026-12-12 (about 3 business days), and the
  fork's hard-coded ENTSO-E key belongs to upstream and is not to be used. Until then every region runs with these
  flags at 0, as LiteCast also has no such forecasts. Adding them later means downloading 2021-2023 with
  `src/entsoeSolarWindForecastParser.py` and `src/cisoSolarWindForecastParser.py` (CAISO needs no key), checking
  coverage per region, and rerunning the affected regions.
- **Dates:** LiteCast's existing evaluation starts at midnight first, then the every-hour run's days (Dates).
- **Approach:** retrain both tiers at D. Tier 2 learns from tier-1 forecasts made by the standard six-month
  schedule (Approaches, option 1).

## How CarbonCast forecasts (for the builder)

- **Tier 1:** one model per energy source predicts that source's generation for the next 168 hours from recent
  generation and the weather forecast. Only solar, wind and hydro use weather (`firstTierForecasts.py:80`).
- **Tier 2:** predicts carbon intensity for the next 168 hours. Its inputs are tier 1's 168-hour source forecasts,
  plus recent carbon intensity. It must learn from tier 1's *forecasts*, because forecasts are all it gets at
  forecast time. So it needs a history of out-of-sample tier-1 forecasts, each made by a tier 1 that had not seen
  that day.

## Approaches

| | At each date D | Trade-off |
|---|---|---|
| **1. Both tiers at D; tier 2 learns from the six-month schedule's tier-1 history (chosen)** | Retrain tier 1 on 2021 up to D and forecast D. Retrain tier 2 on 2022-01-01 up to D, with inputs from stored tier-1 forecasts made by the six-month schedule. Tier 2 turns tier 1's D forecast into carbon intensity. | Both models are fresh at D. Tier 2's inputs are honest out-of-sample forecasts, as in the paper. Costs a one-time tier-1 history run per region. |
| 2. Only tier 1 at D | Tier 2 from its last six-month retrain | Cheaper, but tier 2 can be six months stale, so not "retrain at every date". |
| 3. Rebuild tier 2's input history at D | Every past tier-1 forecast regenerated with models trained at D | Hundreds of tier-1 runs per date. Not feasible, and a tier 1 trained up to D has seen those days, so its "forecasts" would leak. |

## Design

### Data, per region R

All inputs are prepared once per region and stored on the `spatial-rook` PVC.

- **Generation and carbon intensity:** LiteCast's own file,
  `CarbonCast-SARIMAX-mat/data/<R>/mathew_recalculated/<R>_recalculated_2022_2023.csv`. Despite its name, it holds
  hourly carbon intensity and each source's generation from 2019-01-01 to 2024-01-03 for all 42 regions (PACW's
  starts 2021-12-01, one reason it is dropped). Convert it to the layout tier 1 reads (`<R>_clean.csv`: `UTC time` then one column
  per source, as in `data/AECI/AECI_clean.csv`), and use its `carbon_intensity` column as tier 2's target and as
  the actuals for scoring. This is what keeps both models on the same actuals.
- **Weather:** CarbonCast's aggregated weather layout, one block of 168 hourly rows per 00Z forecast day.
  - 2021: `weather-data` PVC, `retraining_archive/<R>/2021/<R>_aggregated_weather_data.csv` (made 2026-12-12; all
    365 days for every region, 2021-02-02 00Z built from the 06Z/18Z runs where NCAR's copy was missing, see
    `weather_download` `s3_download.py`).
  - 2022-2023: `CarbonCast-SARIMAX-mat/data/<R>/weather_data/<R>_aggregated_weather_data.csv`, present for all 42.
  - Concatenate the day blocks in date order into one 2021-2023 file. Check: 1,095 blocks, each 168 rows, the
    block for day d starting at d 00:00.

### Step 1, once per region: tier-1 history

Run tier 1's six-month schedule (the fork's `firstTierConfig.json` periods 0-3, PR #15) on the prepared data:
train on 2021 and forecast every day of H1 2022, then retrain on 2021 to H1 2022 and forecast H2 2022, and so on
through H2 2023. Output: one out-of-sample 168-hour source forecast per day from 2022-01-01 to 2023-12-31, in the
layout tier 2 reads (`<R>_168hr_forecasts_DA.csv`), with the actual carbon intensity alongside.

This is the input history for every date's tier 2. It runs once and is reused. 42 runs, one pod per region.

### Step 2, per region R and date D: retrain and forecast

1. **Tier 1 at D.** Generate a one-period tier-1 config: `DATASET_START` = 17,544 (2021-01-01),
   `DATASET_LIMITER` = the row of D 00:00 + 24 (tier 1 forecasts from the last `NUM_TEST_DAYS` of the rows it
   reads, so the period ends after D's 24 hours), `NUM_TEST_DAYS` = 1. Its validation days come from the end of the
   training range, before D. Train every source and forecast D's 168 hours.
2. **Tier 2 at D.** Build tier 2's input as Step 1's history for every day from 2022-01-01 to D-1, plus tier 1's
   fresh forecast from (1) as the one test day, D. Train tier 2 on the history days (its 90 validation days are the
   last 90 before D) and forecast D.
3. **Save** the 168-hour carbon-intensity forecast with the actuals, in the layout of
   `docs/CARBONCAST_DATA_FOR_COMPARISON.md` (`datetime`, `carbon_intensity_actual`,
   `avg_carbon_intensity_forecast`). Also save the trained models and the per-source forecasts, so later work, such
   as hourly starts, can reuse them.

**Leakage check, part of the build:** for a known D, show that every row used for fitting, scaling and early
stopping in both tiers is earlier than D. CarbonCast fits its min-max scaling on the training rows; confirm that
holds in the per-date path.

### Dates

All at 00:00 UTC, one forecast per (region, date).

1. **1 date (pilot):** 2023-05-12, the first of step 2's dates.
2. **5 dates:** the 5 midnight starts among LiteCast's 120 evaluation starts
   (`CarbonCast-SARIMAX-mat/src_clean/concordance_impl/dates/eval_dates_120.txt`): 2023-05-12, 2023-06-27,
   2023-07-14, 2023-07-17, 2023-08-01. LiteCast's forecasts for these already exist (run `eval_2023`). They span
   only May to August.
3. **30 dates:** the 00:00 start of each day of LiteCast's every-hour run, batch 1
   (`CarbonCast-SARIMAX-mat/src_clean/eval_2023/data/hourly_days.txt`, batch column = 1): 30 days from 2023-01-11
   to 2023-12-10, spanning the year. 2023-06-27 and 2023-08-01 are in both lists; their step-2 forecasts are reused.

### Running it

Nautilus, namespace `cse239fall2025`, the fork's image built as for the tier-2 runs
(`sarimax_concordance/carboncast_tier2`), outputs on `spatial-rook`.

- Step 1: an Indexed Job, one pod per region (42).
- Step 2: an Indexed Job, one pod per (region, date): 42 for the pilot, 210 for 5 dates, 1,260 for 30. Each pod
  skips its work if its output already exists, so a re-applied Job resumes. More than 400 pods means several Jobs
  of at most 400, per Nautilus's rules.
- Resources: 1 CPU / 2 GiB per pod (exempt from Nautilus's usage checks) unless the pilot shows training needs
  more. The pilot measures time per pod; that sets the 5- and 30-date plans.
- Every manifest is shown to the user before `kubectl apply`.

### Scoring

Compare with LiteCast's forecasts for the same (region, start) using the existing evaluation code
(`eval_2023.slack` for scheduling, `eval_2023.budget_accuracy` for c-index and MAPE), with CarbonCast added as one
more variant. After the 5-date run, then again after the 30; the pilot only checks that forecasts are produced
and sane.

## Dependencies

- LiteCast's forecasts: for the 5 dates, run `eval_2023` (exists); for the 30, the every-hour run's batch 1
  (`eval_2023_hourly_b1`). Check the latter exists before scoring the 30.
- 2021 aggregated weather for all regions: done (`weather-aggregate-2021*` Jobs, 2026-12-12), except PACE and ES,
  rerun by `weather-aggregate-2021-repair`.

## Possible later step: hourly starts

LiteCast's every-hour run also forecasts from 01:00 to 23:00. Each day's CarbonCast models could be reused for
those starts, fed the latest observations and the 00Z weather shifted by h hours. That needs weather out to f191
(we have f168) for the forecast days, and changes to CarbonCast's day-based slicing in both tiers. Not part of
this work; Step 2 saves the models so it can be added.

## Code

Mostly new scripts around CarbonCast, not changes to its models: both tier configs already have an entry for all
42 regions, and the tier-1 config already describes training periods as row ranges.

### carboncast_fork: new scripts (`scripts/`)

- `prepare_litecast_data.py`: converts LiteCast's `<R>_recalculated_2022_2023.csv` into tier 1's input file
  (`data/<R>/fuel_forecast/<R>_source_prod_clean.csv`), checking its source columns against the region's `SOURCES`
  list in `firstTierConfig.json` and failing on a mismatch; keeps LiteCast's `carbon_intensity` column for tier 2's
  target and for scoring. Joins the 2021 weather (PVC) and 2022-2023 weather (local) into one file and checks it:
  1,095 day blocks of 168 rows, each starting at 00:00.
- `make_date_config.py`: for a region and date D, writes the configs one retrain needs: tier 1 with one period
  (rows from 2021-01-01 up to D, 1 test day) and tier 2's test and validation days. Works like the existing
  `make_region_config.py`, which may be extended instead.
- `build_tier2_input.py`: tier 2's input for D: Step 1's history for 2022-01-01 to D-1, plus tier 1's fresh
  forecast for D as the single test day.
- `run_history.py`: Step 1 for one region: tier 1's six-month schedule, saving the history file. Mostly a wrapper
  around `firstTierForecasts.runFirstTier`.
- `run_date.py`: Step 2 for one (region, date): config, tier 1, tier 2's input, tier 2; saves the forecast, the
  trained models and the source forecasts; skips the work if the output already exists.

### carboncast_fork: tests (`tests/`)

- One test file per script: the date-to-row mapping, config generation, joining and checking the weather, building
  tier 2's input.
- The leakage test: for a known D, everything used for training, scaling and early stopping in both tiers comes
  from before D.

### carboncast_fork: existing code

- `src/firstTierForecasts.py` and `src/secondTierForecasts.py` are expected to run unchanged, driven by the
  generated configs. If the leakage test finds something fitted on data from D onward (for example the scaling, or
  how the test window is read), that function gets a small fix.

### carboncast_fork: docs

- A short doc in the manner of `docs/CARBONCAST_DATA_FOR_COMPARISON.md`: where the per-date forecasts are and their
  columns.

### sarimax_concordance: Nautilus

- `k8s/carboncast_history_job.yaml`: Step 1, one pod per region (42).
- `k8s/carboncast_retrain_date_job.yaml`: Step 2, one pod per (region, date), the date list a setting; runs over
  400 pods split into several Jobs.
- The image built as for the tier-2 runs, with the new scripts. Data stays on the `spatial-rook` PVC, not in the
  image.

### Later, for scoring (`CarbonCast-SARIMAX-mat/src_clean/eval_2023`)

- A small loader adding CarbonCast's per-date forecasts as one more variant in `slack.py` and
  `budget_accuracy.py`.

Each change goes on its own branch: PRs into `CarbonCast-v3.2` for the fork, GitLab MRs for `sarimax_concordance`,
and every manifest is shown before `kubectl apply`.

## Left to the builder

- How each region's LiteCast source columns map onto its `SOURCES` list where the names differ.
- How Step 1's output is stored and read back, and the per-pod script's details.

## Extension (2026-12-17): 49 regions, a six-month H1/H2 2023 run, and 26 evaluation dates

Decided with the user on 2026-12-17, after the five-date run (42 regions x 5 dates, finished 2026-12-13). This
replaces the thirty-date step above: it is not run.

### Decisions

- **Regions: 49.** The 42 above, plus PACW and MISO, plus ERCO, FI, HR, RS and SE. These are the regions of
  LiteCast's daily run (`sarimax_concordance/src_clean/daily_2023/days.py`, `REGIONS`).
  - Their data is in `sarimax_concordance/data/<R>/`. On 2026-12-17 every region's
    `mathew_recalculated/<R>_recalculated_2022_2023.csv` and `weather_data/<R>_aggregated_weather_data.csv` were
    byte-identical to the `CarbonCast-SARIMAX-mat/data` copies the five-date run used, so the 42 regions' inputs,
    histories and five-date results stand.
  - **PACW:** its file now covers 2019-01-01 to 2024-01-03, so the reason it was dropped is gone.
  - **MISO:** it gets its sources from LiteCast's file (coal, nat_gas, nuclear, hydro, solar, wind, other), as BE,
    FPL and SRP do. The config's oil is not used.
  - All 7 already have entries in both tier configs.
- **Evaluation dates: 26, shared by all regions.** These become the dates used for evaluation.
  - Take every other week of 2023, counted from 2023-01-01: the weeks starting Jan 1, Jan 15, ..., Dec 17.
  - Draw one day from each week with `numpy.random.default_rng(2023)`, as `integers(0, 7)` in week order. The
    same date is used in every region, with a 00:00 UTC start.
  - The resulting dates: 2023-01-04, 01-15, 01-30, 02-13, 02-28, 03-12, 03-30, 04-12, 04-24, 05-11, 05-21, 06-07,
    06-19, 07-07, 07-17, 08-03, 08-15, 09-02, 09-10, 09-25, 10-09, 10-25, 11-07, 11-24, 12-04, 12-18.
  - LiteCast's daily run forecasts every midnight from 2023-01-01 to 2023-12-28 in all 49 regions, so it covers
    every one of these dates.
  - 2023-07-17 is also one of the five dates, so its 42 existing results are reused.
  - The plan was one date per week (52). It was halved to every other week to keep the run to about a day.
- **The five dates are not run for the 7 new regions.**

### Stage A: inputs and tier-1 history for the 7 new regions

- Run `prepare_litecast_data.py` with `--litecast-root` and `--weather2223-root` pointing at
  `sarimax_concordance/data`, and 2021 weather from the `weather-data` PVC
  (`retraining_archive/<R>/2021/`). ERCO's folder there may be named `ERCOT` (the download's region list uses
  that name); map it, and say so in the provenance. The checks are the same as for the 42 regions.
- Upload the new inputs to `/spatial-rook/carboncast_retrain/inputs/` beside the 42 regions' inputs.
- Run the history Job for the 7 regions, one pod each, at 1 CPU. Memory follows the 42-region measurements: DE and
  ES (10 sources) needed 2 GiB, AECI (3 sources) peaked at 508 MB. FI and HR have 9 sources.

### Stage B: six-month H1/H2 2023 forecasts, baseline and concordance, 49 regions

This is tier 2 on the six-month split of `scripts/run_6month_forecasting.py` (`CHUNKS`):

| Chunk | Train | Validate | Test (forecast start days) |
| --- | --- | --- | --- |
| H1 | Jan-Jun 2022 | Jul-Dec 2022 | 2023-01-01 to 2023-06-30 |
| H2 | Jul-Dec 2022 | Jan-Jun 2023 | 2023-07-01 to 2023-12-31, capped by `cut_chunk` at the last day the data supports |

- **Inputs:** tier 2's input is each region's tier-1 history (Step 1, with tier 1 retrained every six months), so
  tier 2 again learns from out-of-sample tier-1 forecasts. The target is LiteCast's `carbon_intensity`.
- **Tier 2:** the concordance version with the same settings as the per-date runs: `slsqp_output` at eps 0, 0.01,
  0.1, 0.25, 0.5, 0.75 and 1, plus the baseline. Each chunk picks its own variant on its validation half
  (`chosen_on_val`).
- **Output:** per region and chunk, every variant's forecast and the concordance summary. Also, per variant, the
  two chunks merged into one 2023 file, as `merge_forecast_results` does.
- This replaces the 2026-11-28 tier-2 run (`nautilus_runs/carboncast_tier2/`, 18 regions), which used the old
  `s3_tar_files` weather blocks. Those blocks have no lead-time variation.
- **Code (changed with the user, 2026-12-17):** the existing `scripts/run_6month_forecasting.py`, not a new
  script. It reads `data/<R>/<R>_direct_emissions.csv` and `data/<R>/<R>_168hr_forecasts_DA.csv` from the folder
  it runs in.
  - Each pod stages a fresh `data/<R>/` from the prepared emissions and the region's tier-1 history. The fork's
    own `data/` folder keeps the old weather blocks and is not used.
  - The config comes from `make_region_config.py --solvers slsqp_output --eps ...`.
  - The one code change: `merge_forecast_results` also merges every variant and `chosen` (each chunk's variant
    chosen on validation), not just the default output.
  - The Job's shell script writes `done` and copies the results, as the 2026-11-28 tier-2 Job did.
  - H2's last test start is capped by `cut_chunk` at the last day the history and actuals support (2023-12-28
    for AECI).
- **Run:** one Indexed Job, one pod per region (49), on the same image. It is tier 2 only, sized from a single-region
  pilot (AECI).
- **Check first:** each history's last forecast block. The 2023-12-18 date needs a block for 2023-12-17.

### Stage C: the 26 dates

The per-date run (Step 2) is unchanged:
- 49 x 26 = 1,274 (region, date) pods, minus the 42 already done for 2023-07-17.
- The date list goes in `scripts/retrain_dates_biweekly.txt`, written once by a small seeded script and checked
  by a test against the dates above.
- Run as 4 Jobs of at most 400 pods, with 4 CPU and 2 GiB per pod as before, and the node that cannot reach the
  registry excluded.
- It starts after Stage A, because it needs the 7 new histories.

### Scoring

Task 9's loader scores the 26 dates for all 49 regions, and the H1/H2 run as a separate set.
