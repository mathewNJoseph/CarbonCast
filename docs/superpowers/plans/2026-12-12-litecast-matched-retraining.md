# CarbonCast retrained at each LiteCast date: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For 42 regions and each chosen date D, a CarbonCast carbon-intensity forecast for D 00:00 UTC to D+7d
from tier 1 and tier 2 both retrained on data before D, comparable with LiteCast's forecast for the same start.

**Architecture:** New scripts in `carboncast_fork/scripts/` prepare LiteCast's data in CarbonCast's layout, write
per-run configs and drive the unchanged `firstTierForecasts.runFirstTier` and `secondTierForecasts.runSecondTier`.
Step 1 runs tier 1's six-month schedule once per region to make tier 2's input history; step 2 retrains both tiers
per (region, date). Both run on Nautilus as Indexed Jobs from an image built in `sarimax_concordance`, reading
prepared inputs from the `spatial-rook` PVC.

**Tech Stack:** Python 3.10, TensorFlow 2.9 (the fork's pinned environment), pandas, json5, pytest; Kubernetes
(Nautilus), GitLab CI (kaniko).

**Spec:** `docs/superpowers/specs/2026-12-12-litecast-matched-retraining-design.md`

## Global Constraints

- Regions: LiteCast's 44 (`CarbonCast-SARIMAX-mat/src_clean/eval_2023/data/regions.txt`) minus PACW and MISO: 42. Each region's sources come from LiteCast's
  file's columns. Day-ahead solar and wind forecasts are off (every `PARTIAL_FORECAST_AVAILABILITY_LIST` entry 0)
  until ENTSO-E access arrives; see the spec's Decisions.
- Forecasts start at 00:00 UTC and cover 168 hours.
- Tier 1 trains on rows from 2021-01-01 (row 17,544 of data starting 2019-01-01) up to D; tier 2 trains from
  2022-01-01 up to D. Nothing from D onward is used for fitting, scaling or early stopping in either tier.
- Tier 1 validation: the last 30 days before D (the config's `NUM_VAL_DAYS`). Tier 2 validation: the last 90 days
  before D.
- Actuals and tier 2's target: LiteCast's `carbon_intensity` column from
  `CarbonCast-SARIMAX-mat/data/<R>/mathew_recalculated/<R>_recalculated_2022_2023.csv`.
- Date steps: pilot `2023-05-12`; five `2023-05-12, 2023-06-27, 2023-07-14, 2023-07-17, 2023-08-01`; thirty the
  batch-1 days of `CarbonCast-SARIMAX-mat/src_clean/eval_2023/data/hourly_days.txt`.
- Nautilus: namespace `cse239fall2025`; every manifest shown to the user before `kubectl apply`; at most 400 pods
  per Job; limits equal requests, ephemeral-storage set; finished Jobs deleted.
- Workflow: one branch and PR per change into `CarbonCast-v3.2` (fork); GitLab MR for `sarimax_concordance`; the
  user merges. Never stage the user's untracked files or `saved_first_tier_models/`.
- Tests run with the fork's environment:
  `/private/tmp/claude-501/-Users-mathewjoseph-Documents-UCSC-Masters-research-CarbonCast/67508eb1-0525-4588-a131-842e224bd2b1/scratchpad/tfenv/bin/python -m pytest`
  (rebuild per memory `carboncast-local-tf-test-env` if missing).

**Correction to the spec:** tier 1 reads rows `[DATASET_START, DATASET_LIMITER)` and takes the *last*
`NUM_TEST_DAYS * 24` of them as the test period (`firstTierForecasts.initialize`, `common.splitDataset`), so a
forecast at D needs `DATASET_LIMITER = row_of(D) + 24`, not `row_of(D)`. PR #15's periods agree: `PERIOD_0`'s
limiter 30,648 is 2022-07-01, the end of its test period. Task 3 fixes the spec's sentence.

## Review Focus

1. **A region whose LiteCast file has missing or NaN hours.** Expect `prepare_region` to fail naming the region
   and the first bad hour, not a model trained on a shifted series. (Task 2)
2. **A source that is all zeros for the region's history** (e.g. a source present in the column list but never
   generating). Expect it to be kept and trained without error; `scaleDataset` already skips zero-range columns.
   (Task 2, test with an all-zero column)
3. **A date whose 168-hour actuals run past the data's end (2024-01-03 23:00).** Expect `dates_for` to reject any
   D after 2023-12-27, so no forecast is scored on missing actuals. (Task 1)
4. **Tier 2's history missing a day's forecast block before D.** Expect `tier2_inputs` to fail naming the day,
   since tier 2 pairs blocks with days by position and a gap would shift every later block. (Task 4)
5. **A pod re-run after a partial failure.** Expect `run_date` to redo the date unless the final forecast file
   exists, never to treat leftover model or temp files as done. (Task 5)

---

### Task 1: Shared constants, row mapping and date steps

**Files:**
- Create: `scripts/retrain_common.py`, `scripts/retrain_regions.txt`, `scripts/retrain_dates_thirty.txt`
- Test: `tests/test_retrain_common.py`

**Interfaces:**
- Produces: `DATA_START = pd.Timestamp("2019-01-01")`, `TIER1_TRAIN_START = pd.Timestamp("2021-01-01")`,
  `TIER2_TRAIN_START = pd.Timestamp("2022-01-01")`, `TIER2_VAL_DAYS = 90`, `HORIZON_HOURS = 168`,
  `LAST_DATE = pd.Timestamp("2023-12-27")`;
  `row_of(ts) -> int`; `dates_for(step: str) -> list[pd.Timestamp]` for `"pilot" | "five" | "thirty"`;
  `regions() -> list[str]` (reads `retrain_regions.txt`, 42 lines, alphabetical, no PACW or MISO).

- [ ] **Step 1: Write the failing tests**

```python
def test_row_of():
    assert row_of("2021-01-01") == 17544
    assert row_of("2022-07-01") == 30648      # PR #15's PERIOD_0 limiter
    assert row_of("2023-05-12") == 38208

def test_date_steps():
    assert dates_for("pilot") == [pd.Timestamp("2023-05-12")]
    assert [d.strftime("%m-%d") for d in dates_for("five")] == ["05-12", "06-27", "07-14", "07-17", "08-01"]
    thirty = dates_for("thirty")
    assert len(thirty) == 30 and thirty[0] == pd.Timestamp("2023-01-11") and thirty[-1] == pd.Timestamp("2023-12-10")

def test_dates_need_seven_days_of_actuals():
    with pytest.raises(ValueError, match="2023-12-28"):
        check_date(pd.Timestamp("2023-12-28"))

def test_regions():
    r = regions()
    assert len(r) == 42 and "PACW" not in r and "MISO" not in r and r == sorted(r)
```

- [ ] **Step 2: Run them to see them fail** — `... -m pytest tests/test_retrain_common.py -v`, expect ImportError.
- [ ] **Step 3: Implement** `retrain_common.py`. `dates_for("thirty")` reads `hourly_days.txt` from
  `../CarbonCast-SARIMAX-mat/src_clean/eval_2023/data/` only through a committed copy
  `scripts/retrain_dates_thirty.txt` (the 30 batch-1 days, one per line), so the image needs no second repo.
  `check_date(D)` raises `ValueError` naming D when `D > LAST_DATE` or `D` is not midnight; `dates_for` calls it.
  `retrain_regions.txt`: `regions.txt` minus PACW and MISO.
- [ ] **Step 4: Run the tests to see them pass.**
- [ ] **Step 5: Commit** — `git add scripts/retrain_common.py scripts/retrain_regions.txt scripts/retrain_dates_thirty.txt tests/test_retrain_common.py`, message "Add row mapping and date steps for per-date retraining".

### Task 2: Prepare LiteCast's data in CarbonCast's layout

**Files:**
- Create: `scripts/prepare_litecast_data.py`
- Test: `tests/test_prepare_litecast_data.py`

**Interfaces:**
- Consumes: `retrain_common.DATA_START`, `regions()`.
- Produces: `split_litecast(path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]` (source production with
  `UTC time` + sources; emissions with `UTC time, carbon_intensity` + sources, the layout of
  `data/AECI/AECI_direct_emissions.csv`; source names in file order); `join_weather(w2021, w2022_23) -> pd.DataFrame`;
  `prepare_region(region, litecast_root, weather2021_root, weather2223_root, out_root) -> Path`, writing
  `out_root/<R>/<R>_source_prod_clean.csv`, `<R>_direct_emissions.csv`, `<R>_weather_forecast.csv` and
  `sources.json` (`{"sources": [...]}`). CLI: `python scripts/prepare_litecast_data.py --litecast-root ...
  --weather2021-root ... --weather2223-root ... --out-root ... [REGION ...]` (default all 42).

- [ ] **Step 1: Write the failing tests** on small made-up files:
  - `test_split_keeps_every_hour_and_column_order`: a 3-source file 2019-01-01..2024-01-03 23:00 gives 43,896 rows in
    both outputs, sources in file order, the index column gone.
  - `test_split_rejects_a_missing_hour`: drop 2021-03-14 02:00; `ValueError` naming that hour.
  - `test_split_rejects_nan_carbon_intensity`: one NaN; `ValueError` naming the hour.
  - `test_split_keeps_an_all_zero_source`.
  - `test_join_weather`: 365 + 730 blocks of 168 rows give 183,960 rows; block b starts at 2021-01-01 + b days.
  - `test_join_rejects_a_block_not_starting_at_midnight` and `test_join_rejects_a_missing_day`.
  - `test_prepare_region_on_real_aeci` (skipped when the local files are absent): AECI from the real roots gives
    sources `["coal", "nat_gas", "wind"]` and a 183,960-row weather file.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.** Hourly check: the index equals `pd.date_range(DATA_START, "2024-01-03 23:00", freq="h")`.
  Weather blocks are checked by position (block b = rows `168b .. 168b+167`, first row `day_b 00:00`).
- [ ] **Step 4: Run the tests to see them pass.**
- [ ] **Step 5: Commit**, message "Prepare LiteCast's generation and weather for CarbonCast".

### Task 3: Per-run configs

**Files:**
- Create: `scripts/make_date_config.py`
- Modify: `docs/superpowers/specs/2026-12-12-litecast-matched-retraining-design.md` (the `DATASET_LIMITER` sentence)
- Test: `tests/test_make_date_config.py`

**Interfaces:**
- Consumes: `retrain_common.row_of`, `TIER1_TRAIN_START`; `make_region_config.region_config(base, region,
  data_dir, eps=None, solvers=None)`.
- Produces: `history_periods(base1: dict) -> dict` (PR #15's four periods, read from the base tier-1 config);
  `date_period(D) -> dict` (`{"PERIOD_<YYYYMMDD>": {"DATASET_START": 17544, "DATASET_LIMITER": row_of(D) + 24,
  "NUM_TEST_DAYS": 1, "OUT_FILE_SUFFIX": "<YYYYMMDD>"}}`);
  `tier1_config(base1, region, sources, inputs_dir, out_dir, periods) -> dict`;
  `tier2_config(base2, region, emissions_path, forecasts_path, out_prefix, num_val_days, num_test_days) -> dict`.

- [ ] **Step 1: Write the failing tests:**
  - `test_date_period`: for 2023-05-12, `DATASET_LIMITER == 38232` and `NUM_TEST_DAYS == 1`.
  - `test_history_periods_are_pr15s`: limiters `[30648, 35064, 39408, 43824]`, starts all 17,544.
  - `test_tier1_config` (FPL, sources `["nat_gas", "nuclear", "oil", "solar", "other"]`): `REGION == ["FPL"]`;
    `SOURCES` upper-cased in that order; `SOURCE_COL == [0, 1, 2, 3, 4]`;
    `PARTIAL_FORECAST_AVAILABILITY_LIST == [0] * 5`; `IN_FILE_NAME_PREFIX == f"{inputs_dir}/FPL/FPL_"` so the file
    read is `FPL_source_prod_clean.csv`; weather `{inputs_dir}/FPL/FPL_weather_forecast.csv`; output prefix and
    aggregated forecast file under `out_dir`.
  - `test_tier2_config`: baseline only (`CONCORDANCE["SOLVERS"] == []`), the given paths, `NUM_VAL_DAYS`,
    `NUM_TEST_DAYS`, `NUM_FORECAST_FEATURES == 5 + n_sources` (from the forecasts file's columns, as
    `region_config` does).
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.** Load base configs with `json5` as `make_region_config` does. All 20 European regions and
  CISO have `PARTIAL_FORECAST_AVAILABILITY_LIST` entries of 1 (ENTSO-E/CAISO day-ahead forecasts, which we do not
  have); `tier1_config` sets every entry to 0. Fix the spec's sentence to `row_of(D) + 24`.
- [ ] **Step 4: Run the tests to see them pass.**
- [ ] **Step 5: Commit**, message "Write per-run tier 1 and tier 2 configs".

### Task 4: Tier 2's input for a date, and the leakage test

**Files:**
- Modify: `scripts/run_6month_forecasting.py` (extract the pure cutting logic of `modify_data_for_chunk`)
- Create: `scripts/build_tier2_input.py`
- Test: `tests/test_build_tier2_input.py`, `tests/test_retrain_leakage.py`

**Interfaces:**
- Consumes: `run_6month_forecasting.select_forecast_blocks`, `retrain_common`.
- Produces: in `run_6month_forecasting.py`, `cut_chunk(emissions_df, forecasts_df, dates: dict[str, pd.Timestamp],
  block_hours, prediction_hours) -> tuple[pd.DataFrame, pd.DataFrame, int, int]` (emissions chunk, forecasts chunk,
  num_val_days, num_test_days), with `modify_data_for_chunk` calling it and behaving as before;
  in `build_tier2_input.py`, `tier2_inputs(emissions_df, history_df, fresh_df, D, block_hours=168,
  prediction_hours=168) -> tuple[pd.DataFrame, pd.DataFrame, int, int]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_cut_chunk_matches_modify_data_for_chunk`: on a made-up region, `cut_chunk` with `CHUNKS["H1"]` gives the
    files `modify_data_for_chunk("H1", ...)` wrote before the change (compare frames).
  - `test_tier2_inputs`: history blocks for 2022-01-01..2023-05-11 plus a fresh block for 2023-05-12 give one
    block per day 2022-01-01..2023-05-12 with the last block equal to the fresh one (not the history's own
    2023-05-12 block), `num_test_days == 1`, `num_val_days == 90`, emissions 2022-01-01..2023-05-18 23:00.
  - `test_tier2_inputs_rejects_a_missing_history_day`: drop 2022-09-03's block; `ValueError` naming 2022-09-03.
  - `test_tier1_uses_nothing_from_D` (leakage): a made-up source file whose rows from D on are 1e9, run through the
    real `firstTierForecasts.initialize` and `common.splitDataset` with `date_period(D)` and 30 validation days:
    train and validation arrays all below 1e9; the test rows start at D.
  - `test_tier2_uses_nothing_from_D` (leakage): emissions from D on set to 1e9, cut by `tier2_inputs` and split as
    `secondTierForecasts.runSecondTier` does (last `NUM_TEST_DAYS + BUFFER_HOURS // 24` days test, `NUM_VAL_DAYS`
    before that validation): train and validation below 1e9, scaling min/max from the train rows only.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement** `cut_chunk` by moving the body of `modify_data_for_chunk` between reading the files and
  writing the chunk files; `tier2_inputs` builds the forecast frame from history blocks issued before D plus the
  fresh block and calls `cut_chunk` with `train_start=TIER2_TRAIN_START, val_start=D-90d, test_start=test_end=D`.
- [ ] **Step 4: Run the new tests and the existing suite** (`tests/`) to see them pass.
- [ ] **Step 5: Commit**, message "Build tier 2's per-date input; test that neither tier sees data from D".

### Task 5: The history run and the per-date run

**Files:**
- Create: `scripts/run_history.py`, `scripts/run_date.py`
- Test: `tests/test_run_retrain.py`

**Interfaces:**
- Consumes: Tasks 1-4; `firstTierForecasts.runFirstTier(config_path)`; `secondTierForecasts.runSecondTier(config_path,
  "-d", False)`.
- Produces: `run_history(region, inputs_dir, out_dir, epochs=None) -> Path` (`out_dir/<R>/history/<R>_168hr_forecasts_DA.csv`,
  checked to hold one block per day 2022-01-01..2023-12-10 or later);
  `run_date(region, D, inputs_dir, history_path, out_dir, epochs=None) -> Path` (`epochs`, when given, replaces
  `EPOCH` in both generated configs' hyperparameters; for the smoke run only)
  (`out_dir/<R>/<YYYYMMDD>/<R>_<YYYYMMDD>_ci_forecast.csv` with columns `datetime, carbon_intensity_actual,
  avg_carbon_intensity_forecast`, 168 rows from D 00:00; beside it the per-source forecasts, the D forecast block,
  both configs and the saved models; a `done` file last). CLIs:
  `python scripts/run_history.py REGION --inputs DIR --out DIR` and
  `python scripts/run_date.py REGION YYYY-MM-DD --inputs DIR --history FILE --out DIR`.

- [ ] **Step 1: Write the failing tests**, with `runFirstTier` and `runSecondTier` replaced by fakes that write
  files of the right layout:
  - `test_run_date_writes_one_168_hour_forecast` (columns, 168 rows from D, actuals equal LiteCast's
    `carbon_intensity`).
  - `test_run_date_skips_only_when_done_exists`: with `done` present nothing runs; with leftover model files but
    no `done`, it runs again.
  - `test_run_date_passes_configs`: the tier-1 config holds only `date_period(D)`; the tier-2 config points at the
    chunk files with 90 validation days and 1 test day.
  - `test_run_history_checks_its_blocks`: a fake output missing 2022-09-03 raises.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.** Each run works in a temporary directory, so pods never share files; outputs are copied
  into `out_dir` and `done` written last.
- [ ] **Step 4: Run the tests to see them pass.**
- [ ] **Step 5: Local smoke run** on AECI for 2023-05-12 with `--epochs 2` (the CLI form of `epochs=2`), history
  then date, checking the forecast file is produced end to end. Delete the outputs after.
- [ ] **Step 6: Commit**, then add `docs/CARBONCAST_RETRAIN_DATA.md` (where outputs live, columns, the date steps)
  and open the PR for Tasks 1-5. Wait for the user to merge.

### Task 6: Inputs on the PVC

- [ ] **Step 1:** Show the user a short pod manifest mounting `weather-data` read-only; on approval, copy the 42
  regions' `retraining_archive/<R>/2021/<R>_aggregated_weather_data.csv` to a local folder and delete the pod.
- [ ] **Step 2:** Run `prepare_litecast_data.py` for all 42 regions into a local `prepared/` folder; expect 42
  folders of four files and no errors.
- [ ] **Step 3:** Show the user `k8s/pvc_shell.yaml` (`sarimax_concordance`) adapted to mount `spatial-rook`; on
  approval, copy `prepared/` to `/spatial-rook/carboncast_retrain/inputs/` and check file counts and sizes there;
  delete the pod.

### Task 7: Image and Jobs (`sarimax_concordance`, one MR)

**Files:**
- Create: `sync_carboncast_retrain.sh` (copies the fork's `src/`, the new scripts and their data files, `tests/`,
  `requirements.txt` into `carboncast_retrain/`, and writes `SOURCE_COMMIT`, after `sync_carboncast_tier2.sh`);
  `Dockerfile.carboncast_retrain` (as `Dockerfile.carboncast_tier2`, code only, no data);
  `k8s/carboncast_history_job.yaml`; `k8s/carboncast_retrain_date_job.yaml`.
- Modify: `.gitlab-ci.yml` (a `build-carboncast-retrain-job` like `build-carboncast-tier2-job`).

- [ ] **Step 1:** History Job: Indexed, one pod per line of `retrain_regions.txt`, 1 CPU / 2 GiB / 4 GiB ephemeral,
  `backoffLimitPerIndex: 0`, writes `/spatial-rook/carboncast_retrain/history/<R>/`, skips a region whose history
  file exists.
- [ ] **Step 2:** Date Job: Indexed; env `DATES` (space-separated) and `REGIONS_FILE`; index `i` runs region
  `i // len(DATES)` at date `i % len(DATES)`; `completions` = regions x dates, at most 400 (the 30-date step is
  four Jobs over region ranges, `REGION_OFFSET` env); outputs `/spatial-rook/carboncast_retrain/dates/`.
- [ ] **Step 3:** Run the image's tests in CI (`pytest tests/`) and the sync script's own check that every copied file
  exists; open the MR. Wait for the user to merge and the pipeline to finish.

### Task 8: Runs, each manifest shown and approved first

- [ ] **Step 1: History for AECI only** (`completions: 1`). Measure time and peak memory (`kubectl top`); adjust
  resources if memory use passes 1.5 GiB.
- [ ] **Step 2: History for the other 41.** Check every region's history file covers 2022-01-01..2023-12-10.
- [ ] **Step 3: Pilot, AECI at 2023-05-12,** then **all 42 at 2023-05-12.** Check 42 forecast files of 168 rows,
  no NaN, values in the region's usual range; compare against LiteCast's 2023-05-12 00:00 forecast for a few
  regions by eye.
- [ ] **Step 4: Five dates** (210 pods).
- [ ] **Step 5: Confirm LiteCast's batch-1 results exist** (run `eval_2023_hourly_b1`, its output on the PVC);
  then **thirty dates** (1,260 pods, four Jobs; the two dates shared with the five-date step are skipped by `done`).
- [ ] **Step 6:** Delete each finished Job; copy the forecasts to `carboncast_fork/nautilus_runs/carboncast_retrain/`.

### Task 9: Scoring (`CarbonCast-SARIMAX-mat/src_clean/eval_2023`, after Task 8 step 4)

- [ ] Add a loader that turns the per-date forecast files into rows of the `combined_budgets/ci.csv` layout as
  variant `carboncast`, with a test on two made-up files; draw `slack` and `budget_accuracy` with it for the five
  dates, then for the thirty.
