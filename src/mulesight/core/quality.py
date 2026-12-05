"""Dataset checks that fail closed. A bad extract should not reach training."""

from __future__ import annotations

import pandas as pd

from mulesight.core.order import sort_causal
from mulesight.core.schema import ASOF_FEATURE_COLUMNS, CANONICAL_COLUMNS, LABEL_COLUMNS


class QualityError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def check_transactions(frame: pd.DataFrame) -> None:
    problems: list[str] = []
    missing = [name for name in CANONICAL_COLUMNS if name not in frame.columns]
    if missing:
        problems.append(f"missing columns {missing}")
        raise QualityError(problems)

    if frame["tx_id"].duplicated().any():
        problems.append("duplicate tx_id")
    if frame["row_order"].duplicated().any():
        problems.append("duplicate row_order")
    if not frame["is_laundering"].isin([0, 1]).all():
        problems.append("is_laundering outside {0, 1}")
    if (frame["amount_usd"] < 0).any():
        problems.append("negative amount_usd")
    if frame["payment_format"].astype(str).str.strip().eq("").any():
        problems.append("blank payment_format")
    blank_from = frame["from_node"].astype(str).str.strip().eq("").any()
    blank_to = frame["to_node"].astype(str).str.strip().eq("").any()
    if blank_from or blank_to:
        problems.append("blank node key")

    ordered = sort_causal(frame)
    if ordered["tx_id"].tolist() != frame["tx_id"].tolist():
        problems.append("frame is not in causal order")
    stamps = pd.to_datetime(frame["ts"])
    if stamps.isna().any():
        problems.append("unparsed timestamp")
    if not bool(stamps.is_monotonic_increasing):
        problems.append("timestamps go backwards")

    if problems:
        raise QualityError(problems)


def check_feature_frame(features: pd.DataFrame) -> None:
    problems: list[str] = []
    leaked = [name for name in features.columns if name in LABEL_COLUMNS]
    if leaked:
        problems.append(f"label columns in features: {leaked}")
    missing = [name for name in ASOF_FEATURE_COLUMNS if name not in features.columns]
    if missing:
        problems.append(f"missing feature columns {missing}")
    if problems:
        raise QualityError(problems)
