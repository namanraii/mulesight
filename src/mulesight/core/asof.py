"""As-of edge features. A row at causal position t sees only rows strictly before t.

Histories are updated after the row is scored. Cycle search is capped at the
last 40 outgoing edges per account and 4 hops, so the feature is a bounded
view of the recent graph rather than a full motif census.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from statistics import median

import pandas as pd

from mulesight.core.order import causal_key, epoch_seconds, sort_causal
from mulesight.core.schema import ASOF_FEATURE_COLUMNS, LABEL_COLUMNS

_ONE_HOUR = 3600.0
_ONE_DAY = 86400.0
_CYCLE_FANOUT = 40
_CYCLE_HOPS = 4
_CYCLE_VISITS = 24


def _count_since(history: list[float], now: float, window: float) -> int:
    """Events in [now - window, now). History contains only strictly earlier rows."""
    cutoff = now - window
    return len(history) - bisect_left(history, cutoff)


def _slice_since(times: list[float], now: float, window: float) -> int:
    return bisect_left(times, now - window)


def _unique_since(times: list[float], partners: list[str], now: float, window: float) -> int:
    start = _slice_since(times, now, window)
    return len(set(partners[start:]))


def _cv_since(times: list[float], amounts: list[float], now: float, window: float) -> float | None:
    start = _slice_since(times, now, window)
    vals = amounts[start:]
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    if mean <= 0:
        return None
    var = sum((value - mean) ** 2 for value in vals) / len(vals)
    return math.sqrt(var) / mean


def _sum_since(times: list[float], amounts: list[float], now: float, window: float) -> float:
    start = _slice_since(times, now, window)
    return float(sum(amounts[start:]))


def _cycle_flag(
    outgoing: dict[str, list[tuple[float, str]]],
    origin: str,
    destination: str,
    now: float,
) -> int:
    """1 when earlier edges already connect destination back to origin within 4 hops.

    The edge under scoring would close that walk. The search never reads the
    edge itself because callers append to `outgoing` only after the lookup.
    """
    if origin == destination:
        return 0
    queue: list[tuple[str, int]] = [(destination, 0)]
    seen = {destination}
    while queue:
        node, depth = queue.pop()
        if depth >= _CYCLE_HOPS:
            continue
        for timestamp, nxt in outgoing.get(node, ()):
            if timestamp >= now:
                continue
            if nxt == origin and depth + 1 >= 1:
                return 1
            if nxt not in seen and len(seen) < _CYCLE_VISITS:
                seen.add(nxt)
                queue.append((nxt, depth + 1))
    return 0


def asof_edge_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return tx_id plus feature columns. Labels are not read and not returned."""
    needed = ["tx_id", "ts", "row_order", "from_node", "to_node", "from_bank", "to_bank", "amount_usd"]
    missing = [name for name in needed if name not in frame.columns]
    if missing:
        raise ValueError(f"Feature frame is missing columns: {missing}")
    overlap = set(ASOF_FEATURE_COLUMNS) & set(LABEL_COLUMNS)
    if overlap:
        raise RuntimeError(f"Feature columns overlap labels: {sorted(overlap)}")

    work = sort_causal(frame.loc[:, needed].copy())
    out_times: dict[str, list[float]] = {}
    out_amounts: dict[str, list[float]] = {}
    out_partners: dict[str, list[str]] = {}
    in_times: dict[str, list[float]] = {}
    in_amounts: dict[str, list[float]] = {}
    in_partners: dict[str, list[str]] = {}
    outgoing: dict[str, list[tuple[float, str]]] = {}
    records: list[dict[str, object]] = []

    for row in work.itertuples(index=False):
        sender = str(row.from_node)
        receiver = str(row.to_node)
        now = epoch_seconds(row.ts)
        amount = float(row.amount_usd)
        sent_t = out_times.setdefault(sender, [])
        sent_a = out_amounts.setdefault(sender, [])
        sent_p = out_partners.setdefault(sender, [])
        recv_t = in_times.setdefault(receiver, [])
        sender_in_t = in_times.setdefault(sender, [])
        sender_in_a = in_amounts.setdefault(sender, [])
        out_sum = _sum_since(sent_t, sent_a, now, _ONE_DAY)
        in_sum = _sum_since(sender_in_t, sender_in_a, now, _ONE_DAY)
        prior_median = median(sent_a) if sent_a else None
        last_in = sender_in_a[-1] if sender_in_a else None
        records.append(
            {
                "tx_id": row.tx_id,
                "log_amount_usd": math.log1p(amount),
                "same_bank": int(row.from_bank == row.to_bank),
                "hour": int(pd.Timestamp(row.ts).hour),
                "seconds_since_sender_prev": None if not sent_t else now - sent_t[-1],
                "seconds_since_receiver_prev_in": None if not recv_t else now - recv_t[-1],
                "seconds_since_sender_in": None if not sender_in_t else now - sender_in_t[-1],
                "sender_out_count_1h": _count_since(sent_t, now, _ONE_HOUR),
                "sender_out_count_24h": _count_since(sent_t, now, _ONE_DAY),
                "sender_unique_out_1h": _unique_since(sent_t, sent_p, now, _ONE_HOUR),
                "receiver_in_count_1h": _count_since(recv_t, now, _ONE_HOUR),
                "receiver_in_count_24h": _count_since(recv_t, now, _ONE_DAY),
                "receiver_unique_in_1h": _unique_since(
                    recv_t, in_partners.setdefault(receiver, []), now, _ONE_HOUR
                ),
                "sender_amount_cv_1h": _cv_since(sent_t, sent_a, now, _ONE_HOUR),
                "amount_over_sender_median": None
                if not prior_median
                else amount / float(prior_median),
                "amount_over_sender_last_in": None if not last_in else amount / float(last_in),
                "sender_passthrough_24h": None if in_sum <= 0 else out_sum / in_sum,
                "cycle_flag": _cycle_flag(outgoing, sender, receiver, now),
            }
        )
        sent_t.append(now)
        sent_a.append(amount)
        sent_p.append(receiver)
        recv_t.append(now)
        in_amounts.setdefault(receiver, []).append(amount)
        in_partners.setdefault(receiver, []).append(sender)
        hops = outgoing.setdefault(sender, [])
        hops.append((now, receiver))
        if len(hops) > _CYCLE_FANOUT:
            del hops[: len(hops) - _CYCLE_FANOUT]

    features = pd.DataFrame.from_records(records)
    return features[["tx_id", *ASOF_FEATURE_COLUMNS]]


def incident_edges_before(frame: pd.DataFrame, tx_id: str) -> set[str]:
    """One-hop edges that touch either endpoint and sit strictly earlier in causal order."""
    matches = frame.index[frame["tx_id"] == tx_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {tx_id}, found {len(matches)}")
    target = frame.loc[matches[0]]
    target_key = causal_key(target["ts"], target["row_order"])
    nodes = {target["from_node"], target["to_node"]}
    seen: set[str] = set()
    for row in frame.itertuples(index=False):
        if causal_key(row.ts, row.row_order) >= target_key:
            continue
        if row.from_node in nodes or row.to_node in nodes:
            seen.add(str(row.tx_id))
    return seen
