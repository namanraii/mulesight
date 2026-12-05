"""Temporal 60/20/20 split that keeps each laundering pattern in one side.

Non-pattern rows are cut on causal order. A pattern is assigned by its
earliest member, and every member of that pattern inherits the assignment.
That stops a ring from training the model on its own later edges.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mulesight.core.ingest import content_hash
from mulesight.core.order import causal_key, sort_causal


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class SplitBoundaries:
    val_tx_id: str
    test_tx_id: str
    val_ts: str
    test_ts: str
    train_frac: float
    val_frac: float


def assign_splits(
    frame: pd.DataFrame,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> tuple[pd.DataFrame, SplitBoundaries]:
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise SplitError("Fractions must be positive and sum to less than 1")
    if len(frame) < 5:
        raise SplitError("Need at least 5 transactions to cut a 60/20/20 split")

    ordered = sort_causal(frame)
    n = len(ordered)
    val_index = int(n * train_frac)
    test_index = int(n * (train_frac + val_frac))
    if val_index <= 0 or test_index <= val_index or test_index >= n:
        raise SplitError(f"Split indices collapsed for n={n}: val={val_index}, test={test_index}")

    val_row = ordered.iloc[val_index]
    test_row = ordered.iloc[test_index]
    val_key = causal_key(val_row["ts"], val_row["row_order"])
    test_key = causal_key(test_row["ts"], test_row["row_order"])

    def time_split(ts: object, row_order: object) -> str:
        key = causal_key(ts, row_order)
        if key < val_key:
            return "train"
        if key < test_key:
            return "val"
        return "test"

    out = ordered.copy()
    out["split_time"] = [
        time_split(ts, row_order) for ts, row_order in zip(out["ts"], out["row_order"], strict=True)
    ]
    out["split"] = out["split_time"]

    claimed: dict[str, str] = {}
    patterned = out["pattern_id"].notna()
    for _pattern_id, group in out.loc[patterned].groupby("pattern_id", sort=False):
        earliest = group.sort_values(["ts", "row_order"], kind="mergesort").iloc[0]
        assigned = str(earliest["split_time"])
        for tx_id in group["tx_id"]:
            previous = claimed.get(str(tx_id))
            if previous is not None and previous != assigned:
                raise SplitError(f"{tx_id} is claimed by two patterns with splits {previous} and {assigned}")
            claimed[str(tx_id)] = assigned
        out.loc[group.index, "split"] = assigned

    _assert_no_straddle(out)
    boundaries = SplitBoundaries(
        val_tx_id=str(val_row["tx_id"]),
        test_tx_id=str(test_row["tx_id"]),
        val_ts=pd.Timestamp(val_row["ts"]).isoformat(),
        test_ts=pd.Timestamp(test_row["ts"]).isoformat(),
        train_frac=train_frac,
        val_frac=val_frac,
    )
    return out, boundaries


def _assert_no_straddle(frame: pd.DataFrame) -> None:
    patterned = frame["pattern_id"].notna()
    if not patterned.any():
        return
    widths = frame.loc[patterned].groupby("pattern_id")["split"].nunique()
    straddling = widths[widths > 1]
    if not straddling.empty:
        raise SplitError(f"Patterns straddle splits: {list(straddling.index)}")


def split_summary(frame: pd.DataFrame, boundaries: SplitBoundaries) -> dict[str, object]:
    counts = {name: int((frame["split"] == name).sum()) for name in ("train", "val", "test")}
    illicit = {}
    for name in ("train", "val", "test"):
        part = frame.loc[frame["split"] == name, "is_laundering"]
        illicit[name] = {
            "count": int(part.sum()),
            "ratio": float(part.mean()) if len(part) else 0.0,
        }
    patterns = {}
    patterned = frame["pattern_id"].notna()
    if patterned.any():
        first = (
            frame.loc[patterned]
            .sort_values(["ts", "row_order"], kind="mergesort")
            .groupby("pattern_id", sort=False)
            .head(1)
        )
        for name in ("train", "val", "test"):
            patterns[name] = int((first["split"] == name).sum())
    else:
        patterns = {"train": 0, "val": 0, "test": 0}
    moved = int((frame["split"] != frame["split_time"]).sum())
    unlabeled_illicit = int(((frame["is_laundering"] == 1) & frame["pattern_id"].isna()).sum())
    return {
        "n_transactions": int(len(frame)),
        "boundaries": {
            "val_ts": boundaries.val_ts,
            "test_ts": boundaries.test_ts,
            "val_tx_id": boundaries.val_tx_id,
            "test_tx_id": boundaries.test_tx_id,
            "train_frac": boundaries.train_frac,
            "val_frac": boundaries.val_frac,
        },
        "counts": counts,
        "illicit": illicit,
        "patterns_by_first_transaction": patterns,
        "rows_moved_onto_pattern_split": moved,
        "illicit_rows_without_pattern": unlabeled_illicit,
        "straddling_patterns": 0,
        "data_hash": content_hash(frame),
    }


def write_splits(frame: pd.DataFrame, boundaries: SplitBoundaries, out_dir: Path) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_dir / "splits.parquet", index=False)
    summary = split_summary(frame, boundaries)
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
