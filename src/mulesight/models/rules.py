"""Threshold rules on as-of features. Interpretable floor, not a trained model."""

from __future__ import annotations

import numpy as np
import pandas as pd

# These cuts are the interpretable floor. Validation chooses the score threshold
# that turns the max of the fired rules into a decision.
_FAN_COUNT = 3
_CV_MAX = 0.35
_PASS_LOW = 0.75
_PASS_HIGH = 1.35
_DWELL_SECONDS = 3600.0


def rule_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Score each edge in [0, 1] and name the rules that fired. Labels are not read."""
    work = features.copy()
    for column in (
        "sender_out_count_1h",
        "sender_unique_out_1h",
        "receiver_in_count_1h",
        "receiver_unique_in_1h",
        "sender_amount_cv_1h",
        "sender_passthrough_24h",
        "amount_over_sender_last_in",
        "seconds_since_sender_in",
        "cycle_flag",
    ):
        if column not in work.columns:
            raise ValueError(f"Rule features missing {column}")

    cv = work["sender_amount_cv_1h"].astype(float)
    dwell = work["seconds_since_sender_in"].astype(float)
    last_in_ratio = work["amount_over_sender_last_in"].astype(float)
    fan_out = (work["sender_unique_out_1h"].astype(float) / _FAN_COUNT).clip(0, 1)
    fan_out = fan_out.where(cv.fillna(0.0) <= _CV_MAX, fan_out * 0.25)
    fan_in = (work["receiver_unique_in_1h"].astype(float) / _FAN_COUNT).clip(0, 1)
    rapid_flag = dwell.notna() & (dwell <= _DWELL_SECONDS) & last_in_ratio.between(_PASS_LOW, _PASS_HIGH)
    rapid = rapid_flag.astype(float)
    cycle = work["cycle_flag"].astype(float).clip(0, 1)
    stack = (rapid_flag & (work["sender_out_count_24h"].astype(float) <= 3)).astype(float)

    pieces = {
        "fan-out": fan_out.astype(float),
        "fan-in": fan_in.astype(float),
        "rapid-pass-through": rapid,
        "cycle": cycle,
        "stack": stack,
    }
    score = np.vstack([series.to_numpy() for series in pieces.values()]).max(axis=0)
    names: list[str] = []
    for position in range(len(work)):
        fired = [name for name, series in pieces.items() if float(series.iloc[position]) >= 0.5]
        names.append(",".join(fired))
    return pd.DataFrame({"tx_id": work["tx_id"].to_numpy(), "rule_score": score, "rule_hits": names})
