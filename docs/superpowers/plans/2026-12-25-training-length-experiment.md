# Training-Length Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run CarbonCast with its whole training window limited to L days before each forecast date D, for
L in {24, 42, 91, 182, 365, 730}, at the 26 evaluation dates in all 49 regions.

**Architecture:** A pure function turns (D, L) into the split and four tier 1 fits. `run_date.py` gains a
`--window-days` mode that runs the four fits as four single-period tier 1 configs, concatenates fits 1–3's
forecasts as tier 2's input history, and runs tier 2 with a window-based start and validation length. Without
`--window-days` nothing changes. No change under `src/`.

**Tech Stack:** Python 3.10, pandas 1.4, TensorFlow 2.9 (untouched), pytest, Kubernetes Indexed Jobs on Nautilus.

**Spec:** `carboncast_fork/docs/superpowers/specs/2026-12-25-training-length-experiment-design.md` (fork PR #23)

**Repo:** `sarimax_concordance` on GitLab, folder `carboncast_retrain/`, from `main` (5198bfb), in a new worktree
on branch `feature/training-length`. Tests: from `carboncast_retrain/`, `python -m pytest tests` in the
Python 3.10 TF venv (memory: Local TF test env).

## Global Constraints

- Lengths: 24, 42, 91, 182, 365, 730 days (21 until the 8-day floor below, user's decision 2026-12-25). Dates: the 26 in `scripts/retrain_dates_biweekly.txt`. Regions: the
  49 in `scripts/retrain_regions.txt`.
- Tier 2 validation V = max(round_half_up(0.2 L), 8). R = L − V. Tier 1 alone A = ⌊R/2⌋. Tier 2 training
  T = R − A.
- Tier 1 fits (days 1..L before D, day L = D − 1): fit 1 trains on 1..A and forecasts A+1..A+⌊T/2⌋; fit 2 trains
  on 1..A+⌊T/2⌋ and forecasts the rest of T; fit 3 trains on 1..A+T and forecasts A+T+1..L; fit 4 trains on 1..L
  and forecasts D.
- Tier 1 validation per fit = max(round_half_up(0.15 × that fit's training days), 3).
- The window may not start before 2021-01-01 (`TIER1_TRAIN_START`); L may not be below 24 (tier 2's training and validation each need 8 days for its concordance practice windows).
- SPA 2023-11-07, 11-24, 12-04 and 12-18 are left out (user's decision, 2026-12-18).
- No change to `src/`, the models, losses or concordance tuning. Default behaviour (no `--window-days`) unchanged.
- MR, image build and every `kubectl apply` or delete need the user's explicit approval (run rules); emails on
  the run thread; each cluster action in `ACTIONS.md`.

## Review Focus

- **Rounding at .5:** 0.15 × 30 = 4.5 must give 5, not Python's banker's 4. Test in Task 1.
- **The earliest window:** L = 730 at 2023-01-04 starts 2021-01-04 and must be accepted; one day earlier must be
  refused with a clear message (tier 1's weather starts 2021-01-01). Test in Task 1.
- **A gap in tier 1's forecasts:** if a fit leaves out a day, tier 2 must fail naming that day, not train on a
  shifted series. Test in Task 4.
- **Two lengths, same region and date:** they must write separate folders with separate `done` markers. Test in
  Task 4.
- **SPA's flat validation:** at short windows SPA dates other than the four left out may also have all-zero
  validation CI and fail with tier 2's IndexError. They are reported as failures, not fixed. Checked in the pilot
  report (Task 5) and the batch reports.

---

### Task 1: The window split

**Files:**
- Create: `carboncast_retrain/scripts/window_split.py`
- Test: `carboncast_retrain/tests/test_window_split.py`

**Interfaces:**
- Produces:
  - `round_half_up(x: float) -> int`
  - `@dataclass(frozen=True) Fit: train_start: pd.Timestamp; forecast_first: pd.Timestamp;
    forecast_last: pd.Timestamp; val_days: int` (training runs train_start..forecast_first − 1 day)
  - `@dataclass(frozen=True) WindowSplit: d, start: pd.Timestamp; window_days, tier1_alone, tier2_train,
    tier2_val: int; fits: tuple[Fit, Fit, Fit, Fit]` with property `tier2_train_start: pd.Timestamp`
    (= start + A days)
  - `window_split(d, window_days: int) -> WindowSplit`

- [ ] **Step 1: Write the failing tests**

```python
TABLE = {21: (7, 7, 7, 3), 42: (17, 17, 8, 3), 91: (36, 37, 18, 5),
         182: (73, 73, 36, 11), 365: (146, 146, 73, 22), 730: (292, 292, 146, 44)}

@pytest.mark.parametrize("L", TABLE)
def test_the_split_matches_the_spec_table(L):
    s = window_split("2023-12-18", L)
    assert (s.tier1_alone, s.tier2_train, s.tier2_val, s.fits[0].val_days) == TABLE[L]
    assert s.tier1_alone + s.tier2_train + s.tier2_val == L

def test_the_two_year_example_dates():
    s = window_split("2023-12-18", 730)
    assert s.start == pd.Timestamp("2021-12-18")
    assert s.tier2_train_start == pd.Timestamp("2022-10-06")
    assert s.fits[2].forecast_first == pd.Timestamp("2023-07-25")

def test_fits_forecast_each_day_from_tier2s_start_to_D_once_and_out_of_sample():
    s = window_split("2023-06-07", 91)
    days = [x for f in s.fits[:3] for x in pd.date_range(f.forecast_first, f.forecast_last)]
    assert days == list(pd.date_range(s.tier2_train_start, s.d - pd.Timedelta(days=1)))
    assert all(f.train_start == s.start for f in s.fits)
    assert s.fits[3].forecast_first == s.fits[3].forecast_last == s.d

def test_tier1_validation_grows_with_each_fit():
    s = window_split("2023-12-18", 730)
    assert [f.val_days for f in s.fits] == [44, 66, 88, 110]   # 15% of 292, 438, 584, 730

def test_round_half_up():
    assert round_half_up(4.5) == 5 and round_half_up(4.4) == 4

def test_the_earliest_window_is_accepted_and_one_day_earlier_refused():
    assert window_split("2023-01-04", 730).start == pd.Timestamp("2021-01-04")
    with pytest.raises(ValueError, match="2021-01-01"):
        window_split("2023-01-04", 1100)

def test_windows_shorter_than_21_days_are_refused():
    with pytest.raises(ValueError, match="21"):
        window_split("2023-06-07", 20)
```

- [ ] **Step 2: Run and see them fail**

Run: `python -m pytest tests/test_window_split.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'window_split'`

- [ ] **Step 3: Implement `window_split.py`** from the Global Constraints formulas; `check_date(d)` from
`retrain_common` first. Module docstring cites the spec.

- [ ] **Step 4: Run and see them pass**

Run: `python -m pytest tests/test_window_split.py -v`
Expected: 12 passed (6 parametrized + 6)

- [ ] **Step 5: Commit**

```bash
git add carboncast_retrain/scripts/window_split.py carboncast_retrain/tests/test_window_split.py
git commit -m "Add the training-window split for the training-length experiment"
```

### Task 2: Tier 1 period for a fit

**Files:**
- Modify: `carboncast_retrain/scripts/make_date_config.py` (add `fit_period`; `tier1_config` gains
  `num_val_days`)
- Test: `carboncast_retrain/tests/test_make_date_config.py`

**Interfaces:**
- Consumes: `Fit` (Task 1)
- Produces: `fit_period(fit: Fit, name: str) -> dict` (one `PERIOD_<name>` entry with `DATASET_START` =
  `row_of(fit.train_start)`, `DATASET_LIMITER` = `row_of(fit.forecast_last) + 24`, `NUM_TEST_DAYS` = days from
  forecast_first to forecast_last inclusive, `OUT_FILE_SUFFIX` = name);
  `tier1_config(..., periods, num_val_days: int | None = None)` sets top-level `NUM_VAL_DAYS` when given.

- [ ] **Step 1: Write the failing tests**

```python
def test_fit_period_rows():
    f = window_split("2023-12-18", 730).fits[0]
    p = next(iter(fit_period(f, "fit1").values()))
    assert p["DATASET_START"] == row_of("2021-12-18")
    assert p["DATASET_LIMITER"] == row_of(f.forecast_last) + 24
    assert p["NUM_TEST_DAYS"] == 146

def test_the_fit_at_D_matches_date_period_but_for_its_start():
    f = window_split("2023-05-11", 91).fits[3]
    p, q = next(iter(fit_period(f, "x").values())), next(iter(date_period("2023-05-11").values()))
    assert (p["DATASET_LIMITER"], p["NUM_TEST_DAYS"]) == (q["DATASET_LIMITER"], 1)

def test_tier1_config_sets_validation_days_only_when_given():
    # build with the base config as the existing tests do; num_val_days=11 -> 11; omitted -> base value (30)
```

- [ ] **Step 2: Run and see them fail** — `python -m pytest tests/test_make_date_config.py -v`; Expected: FAIL,
  `ImportError: cannot import name 'fit_period'`
- [ ] **Step 3: Implement** both changes.
- [ ] **Step 4: Run and see them pass** — same command; Expected: all passed, the existing ones too.
- [ ] **Step 5: Commit** — `git commit -m "Tier 1 period and validation days for one training-window fit"`

### Task 3: Tier 2 input with a window

**Files:**
- Modify: `carboncast_retrain/scripts/build_tier2_input.py`
- Test: `carboncast_retrain/tests/test_build_tier2_input.py`, `carboncast_retrain/tests/test_retrain_leakage.py`

**Interfaces:**
- Produces: `tier2_inputs(emissions_df, history_df, fresh_df, d, block_hours=168, prediction_hours=168,
  train_start=TIER2_TRAIN_START, val_days=TIER2_VAL_DAYS)`; defaults keep today's behaviour.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_window_sets_tier2s_start_and_validation():
    s = window_split(D, 91)
    em_cut, fc_cut, num_val, num_test = tier2_inputs(em, history, fresh, D,
                                                     train_start=s.tier2_train_start, val_days=s.tier2_val)
    assert em_cut.index[0] == s.tier2_train_start and num_val == 18 and num_test == 1
    assert len(fc_cut) == (37 + 18 + 1) * 168

def test_windowed_tier2_uses_nothing_from_D_or_before_the_window():   # in test_retrain_leakage.py
    # as test_tier2_uses_nothing_from_D, also poisoning rows before s.tier2_train_start; train/val/scaling < POISON
```

- [ ] **Step 2: Run and see them fail** — `python -m pytest tests/test_build_tier2_input.py tests/test_retrain_leakage.py -v`;
  Expected: FAIL, `TypeError: tier2_inputs() got an unexpected keyword argument 'train_start'`
- [ ] **Step 3: Implement**: replace the two constants with the parameters; update the module docstring.
- [ ] **Step 4: Run and see them pass** — same command; Expected: all passed.
- [ ] **Step 5: Commit** — `git commit -m "Tier 2 input takes its start and validation days as arguments"`

### Task 4: `run_date.py --window-days`

**Files:**
- Modify: `carboncast_retrain/scripts/run_date.py`
- Test: `carboncast_retrain/tests/test_run_retrain.py`

**Interfaces:**
- Consumes: `window_split`, `fit_period`, `tier1_config(num_val_days=)`, `tier2_inputs(train_start=, val_days=)`
- Produces: `run_date(region, d, inputs_dir, history_path, out_dir, epochs=None, window_days=None) -> Path`.
  With `window_days`, `history_path` is ignored and may be None; the CLI makes `--history` required only without
  `--window-days`.

Behaviour with `window_days` (the rest as today):
- Fits 1–4 each run `ft.runFirstTier` with their own single-period config in `work/tier1_fit<k>/`, with
  `num_val_days = fit.val_days`.
- Fits 1–3's `<R>_168hr_forecasts_DA.csv` concatenated in order are the history; fit 4's is the fresh forecast.
- Tier 2 gets `train_start = split.tier2_train_start`, `val_days = split.tier2_val`.
- Output stays `OUT/<R>/<YYYYMMDD>/` (the caller passes a per-length OUT); keeps fit 4's tier 1 models and
  outputs as today, fits 1–3's forecast files and configs (`tier1_fit<k>_config.json`), not their models, and
  writes `window.json` (L, A, T, V, start, each fit's dates and validation days) before `done`.

- [ ] **Step 1: Write the failing tests** (using the existing `fake_tier1`/`fake_tier2`)

```python
def test_a_window_runs_four_tier1_fits_then_tier2(tmp_path, monkeypatch):
    # run_date("X", D, inputs, None, out, window_days=91)
    # tier1 calls: 4; each has one period equal to fit_period(fit_k); NUM_VAL_DAYS == [5, 8, 11, 14]
    #   (15% of 36, 54, 73, 91 days, at least 3)
    # tier2 config: NUM_VAL_DAYS == 18, NUM_TEST_DAYS == 1; its emissions start at split.tier2_train_start
    # out/X/20230512/: done, window.json with tier2_val == 18, tier1_fit1..4_config.json, no fit 1-3 models

def test_a_gap_in_a_fits_forecasts_fails_naming_the_day(tmp_path, monkeypatch):
    # fake_tier1(calls, skip_day=<a day in fit 2's forecasts>) -> ValueError mentioning that date; no `done`

def test_two_lengths_write_separate_folders(tmp_path, monkeypatch):
    # window_days 21 with out=tmp/w21 and 42 with out=tmp/w42 -> both `done`, window.json differ

def test_without_a_window_nothing_changes(...):
    # the existing run_date tests pass unmodified (no edit to them)
```

- [ ] **Step 2: Run and see them fail** — `python -m pytest tests/test_run_retrain.py -v`; Expected: the new
  tests FAIL with `TypeError: run_date() got an unexpected keyword argument 'window_days'`
- [ ] **Step 3: Implement** in `run_date.py`; keep the default path's code unchanged apart from the shared
  tier 2 call.
- [ ] **Step 4: Run the whole suite** — `python -m pytest tests -q`; Expected: all passed.
- [ ] **Step 5: Local smoke run** — one region, L = 21, `--epochs 1`, on the Mac's inputs copy:
  `python scripts/run_date.py AECI 2023-12-18 --inputs <inputs> --out <scratch>/w21 --window-days 21 --epochs 1`;
  Expected: prints the forecast path; `window.json` shows A=7, T=7, V=7; `chosen_variant.txt` exists.
- [ ] **Step 6: Commit** — `git commit -m "run_date --window-days: CarbonCast limited to a training window"`

### Task 5: Manifests, MR and pilot

**Files:**
- Create: `k8s/carboncast_trainlen_pilot_job.yaml`, `k8s/carboncast_trainlen_job.yaml` (template for batches)

Both are copies of `carboncast_retrain_biweekly_b4_job.yaml` (node exclusions, 3 CPU / 2 GiB / 4 Gi ephemeral,
limits = requests, threads 3, `backoffLimitPerIndex: 1`, `ttlSecondsAfterFinished: 86400`) with:
- env `WINDOWS="21 42 91 182 365 730"`; index i: window = i % 6, date = (i / 6) % 26, region = i / 156;
- `SKIP="SPA_2023-11-07 SPA_2023-11-24 SPA_2023-12-04 SPA_2023-12-18"`: a listed `<R>_<D>` exits 0 with a message;
- `run_date.py $R $D --inputs $ROOT/inputs --out $ROOT/trainlen/w$L --window-days $L`;
  log `$ROOT/logs/trainlen_${R}_${D//-/}_w$L.log`.
- Pilot: REGIONS="AECI", DATES="2023-12-18", completions and parallelism 6.

- [ ] **Step 1:** check the index arithmetic with a dry run of the shell over i = 0, 5, 6, 155, 156, 7643
  (echo R D L instead of running); Expected: AECI 2023-01-04 21 / … / last region 2023-12-18 730.
- [ ] **Step 2:** push the branch and open the MR — **only after the user approves**; the user merges; wait for
  main's image pipeline.
- [ ] **Step 3:** show the pilot manifest, apply it **only after the user approves**; measure each length's
  runtime, CPU and memory; report by email and in `ACTIONS.md`; delete the Job when done (approved with the apply).

### Task 6: Batches (after the pilot)

- [ ] Size the batch manifests from the pilot: four batches with the biweekly b1–b4 region groups
  (13, 12, 9 and 15 regions × 26 dates × 6 lengths), CPU and memory from the pilot's measurements, parallelism
  capped so a batch finishes in about a day. Each batch is shown and applied only with the user's approval.
- [ ] Results go to S3 and the Mac as for the biweekly run, with a README per length.

Storage note: the 2026-12-18 run used about 3.2 GB for 1,274 runs (mostly models). Keeping only fit 4's tier 1
models and tier 2's models, this run needs roughly 20 GB on `spatial-rook`; check free space before the batches.
