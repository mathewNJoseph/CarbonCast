# Training-length experiment: design

Status: draft, 2026-12-25, for the user's review.

## Intent

Measure how CarbonCast's forecasts change with the amount of history it is given, from 24 days (about 3.5 weeks) up to
2 years, at the shared evaluation dates. The comparison is with LiteCast, so the window must limit **all of
CarbonCast**: tier 1 as well as tier 2. Giving tier 1 a year while tier 2 sees 3 weeks would not be a 3-week
CarbonCast.

## Goals and non-goals

- **Goal:** for each window length L and date D, CarbonCast uses only the L days before D, split between the tiers
  the way the original CarbonCast splits its data.
- **Goal:** keep code changes small: run scripts and configs only, with no change to the models, losses or the
  concordance tuning.
- **Non-goal:** tuning hyperparameters per length. Short windows show how CarbonCast degrades; they are not tuned
  results.
- **Anti-goal:** in-sample tier 1 forecasts in tier 2's training data. Every tier 1 forecast tier 2 trains or
  validates on must come from a tier 1 model that never saw that day.

## The original structure (user's choice, 2026-12-25)

The paper (BuildSys '22, §4.1) trains tier 1 on 2019 and forecasts 2020–2021 six months at a time, retraining
with all data so far every six months. Tier 2 uses 2020–2021 split 50/25/25 (train 2020, validate H1 2021, test
H2 2021). As shares of the 2.5 years before its test: tier 1 alone 40%, tier 2 training 40%, tier 2 validation
20%, with tier 1 retrained on a growing window. Tier 1's forecasts are always out-of-sample; the tiers' training
periods overlap.

Approaches considered:

| Approach | Trade-off | Decision |
|---|---|---|
| Shorten tier 2 only | Tier 1 still sees years of data; not a fair L | Rejected |
| Strict no-overlap split (tier 1 ⅓, tier 2 ⅔, no refits) | Stricter than the original; tier 1 forecasts grow stale at long L | Rejected |
| **Original structure scaled to L** | CarbonCast's own design; out-of-sample; a few tier 1 fits per date | **Chosen** |
| Tier 1 trained on all of L, tier 2 on its in-sample forecasts | Cheap, but biases tier 2 to over-trust tier 1 | Rejected |

## The split

For a window of L days before D (days numbered 1..L, day L is D − 1):

- **Tier 2 validation:** the last V = max(round(0.2 L), 8) days.
- **Tier 2's 8-day floor** (found in the smoke run, 2026-12-25; the user chose a 24-day minimum window): tier 2's
  concordance tuning scores "practice windows" of 7 day-ahead predictions (`concordance_tier2.practice_windows`),
  each predicting a day from the one before, so n days give n − 7 windows. Training and validation each build
  their own, so each needs at least 8 days; with 7 the tuning crashes on an empty array. (The validation
  rollouts alone would need only 7.) The first draft had a 7-day floor and a 21-day minimum.
- **The rest**, R = L − V, is halved: tier 1 alone gets the first ⌊R/2⌋ days (A), tier 2 training gets the next
  R − A days (T).
- **Tier 1 fits** (growing window, the paper's "retrain with new data every six months", scaled):
  1. trained on days 1..A, forecasts the first half of T;
  2. trained on days 1..A + ⌊T/2⌋, forecasts the second half of T;
  3. trained on days 1..A + T, forecasts the V validation days;
  4. trained on days 1..L, forecasts D (the fresh forecast tier 2 is tested on).
- **Tier 1's own validation** (early stopping) is the last 15% of each fit's training days, at least 3 days
  (fewer than 2 days give no 48-hour samples; 3 give 25).

| L | Tier 1 alone (A) | Tier 2 train (T) | Tier 2 val (V) | Tier 1 val, first fit |
|---|---|---|---|---|
| 24 days | 8 | 8 | 8 | 3 |
| 6 weeks (42) | 17 | 17 | 8 | 3 |
| 3 months (91) | 36 | 37 | 18 | 5 |
| 6 months (182) | 73 | 73 | 36 | 11 |
| 12 months (365) | 146 | 146 | 73 | 22 |
| 2 years (730) | 292 | 292 | 146 | 44 |

From 3 months up the shares are the paper's 40/40/20. At 24 and 42 days the 8-day validation floor takes a larger
share. At 2 years tier 1 refits every 146 days, close to the paper's six months.

Example, L = 2 years, D = 2023-12-18: tier 1 alone 2021-12-18 – 2022-10-05; tier 2 training 2022-10-06 –
2023-07-24; tier 2 validation 2023-07-25 – 2023-12-17.

**Longest window:** 2 years before the first date (2023-01-04) starts 2021-01-04, just after tier 1's inputs
begin (2021-01-01), so 2 years is the maximum for all 26 dates.

## Code changes (in `sarimax_concordance/carboncast_retrain`, one MR)

- `make_date_config.py`: a function that builds the four tier 1 periods above from (D, L), using the existing
  `DATASET_START`, `DATASET_LIMITER`, `NUM_TEST_DAYS` and `NUM_VAL_DAYS`. No change to `firstTierForecasts.py`:
  a period's test days are already forecast out-of-sample, as in the history run.
- `build_tier2_input.py` and `retrain_common.py`: tier 2's training start and validation days become arguments
  (today the constants `TIER2_TRAIN_START` and `TIER2_VAL_DAYS = 90`), and tier 2 reads the per-date tier 1
  forecasts instead of the history file.
- `run_date.py`: a `--window-days L` option that wires these together; without it, the current behaviour is
  unchanged.
- Tests for the split table above, the 8-day floors and that every tier 1 forecast tier 2 sees is out-of-sample.

## Baseline

The 2026-12-18 run (tier 1 from 2021-01-01, tier 2 from 2022-01-01, history run for tier 2's inputs) is the
"current CarbonCast" baseline at the same 26 dates and 49 regions.

## Decided (2026-12-25)

- **Lengths:** 24 days, 6 wk, 3 mo, 6 mo, 12 mo, 2 yr (24, 42, 91, 182, 365, 730 days). The shortest was 3 weeks
  (21 days) until the 8-day floor above.
- **Scope:** all 49 regions × 26 dates × 6 lengths, after a pilot. Cost: each (region, date, length) needs four tier 1 fits and one tier 2 run. All 49 regions ×
  26 dates × 6 lengths is 7,644 runs, 6× as many as the 2026-12-18 run, each with four tier 1 fits instead of
  one (short windows train much faster, though). A smaller set of regions or dates may be enough; a pilot (one
  region, one date, all lengths) would measure the cost first.

## Left to the builder

Rounding of day counts, file layout under the output folder, and log messages.
