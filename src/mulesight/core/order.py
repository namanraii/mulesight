"""One causal order for splits, features, and neighbor sampling.

An event A is visible to event B only when A is strictly earlier: an earlier
timestamp, or the same timestamp and a smaller source-file row order.
"""

from __future__ import annotations

import pandas as pd

CausalKey = tuple[pd.Timestamp, int]


def as_timestamp(value: object) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def causal_key(ts: object, row_order: object) -> CausalKey:
    return (as_timestamp(ts), int(row_order))


def sort_causal(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.sort_values(["ts", "row_order"], kind="mergesort")
    return ordered.reset_index(drop=True)


def epoch_seconds(ts: object) -> float:
    """Naive timestamps are measured from 1970-01-01, not the machine timezone."""
    delta = as_timestamp(ts) - pd.Timestamp("1970-01-01")
    return float(delta / pd.Timedelta(seconds=1))
