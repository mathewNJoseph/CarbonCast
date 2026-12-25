"""Tier 2's input for one forecast date D.

Tier 2 learns from tier 1's out-of-sample forecasts: the history made by tier 1's six-month schedule (run_history)
for every day from 2022-01-01 to D-1, and is tested on tier 1's fresh forecast for D (run_date). The result is cut
by run_6month_forecasting.cut_chunk so that secondTierForecasts' row-count split trains on 2022-01-01 to D-91,
validates on the 90 days before D and makes the single forecast issued at D; the emissions run on to D+6 23:00
only as that forecast's actuals.

The training-length experiment (run_date --window-days) passes its own train_start and val_days, and a history
made by the window's tier 1 fits (window_split) instead of run_history's.
"""
import pandas as pd

from retrain_common import TIER2_TRAIN_START, TIER2_VAL_DAYS
from run_6month_forecasting import cut_chunk


def _blocks_by_day(df, block_hours):
    """{issue day: block} for a forecast frame of whole block_hours-row blocks in file order."""
    if len(df) % block_hours:
        raise ValueError(f"forecast frame has {len(df)} rows, not whole {block_hours}-hour blocks")
    return {pd.Timestamp(df.index[i]).normalize(): df.iloc[i:i + block_hours]
            for i in range(0, len(df), block_hours)}


def tier2_inputs(emissions_df, history_df, fresh_df, d, block_hours=168, prediction_hours=168,
                 train_start=TIER2_TRAIN_START, val_days=TIER2_VAL_DAYS):
    """(emissions chunk, forecasts chunk, NUM_VAL_DAYS, NUM_TEST_DAYS) for tier 2 at D, training from train_start
    and validating on the val_days days before D. emissions_df is hourly, indexed by UTC time; history_df and
    fresh_df are forecast blocks indexed by datetime; history_df needs a block for every day from train_start
    to D-1."""
    train_start = pd.Timestamp(train_start)
    d = pd.Timestamp(d)
    fresh = _blocks_by_day(fresh_df, block_hours)
    if list(fresh) != [d]:
        issued = ", ".join(str(x.date()) for x in fresh)
        raise ValueError(f"the fresh forecast should be one block issued {d.date()}, not {issued}")
    history = _blocks_by_day(history_df, block_hours)
    days = pd.date_range(train_start, d - pd.Timedelta(days=1), freq="D")
    missing = [day for day in days if day not in history]
    if missing:
        raise ValueError(f"tier 1's history has no forecast issued {missing[0].date()} ({len(missing)} days missing "
                         f"between {days[0].date()} and {days[-1].date()})")
    forecasts = pd.concat([history[day] for day in days] + [fresh[d]])
    dates = {"train_start": train_start, "val_start": d - pd.Timedelta(days=val_days),
             "test_start": d, "test_end": d}
    return cut_chunk(emissions_df.sort_index(), forecasts, dates, block_hours, prediction_hours,
                     label=f"tier 2 at {d.date()}")
