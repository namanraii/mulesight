import pandas as pd
import pytest

from mulesight.core.ingest import ingest_frame
from mulesight.core.splits import SplitError, assign_splits
from mulesight.sim.generate import simulate


def _rows(n: int = 10) -> pd.DataFrame:
    start = pd.Timestamp("2022-09-01")
    frame = pd.DataFrame(
        {
            "tx_id": [f"tx-{i:08d}" for i in range(n)],
            "row_order": list(range(n)),
            "ts": [start + pd.Timedelta(days=i) for i in range(n)],
            "pattern_id": pd.Series([pd.NA] * n, dtype="string"),
            "is_laundering": [0] * n,
            "from_node": ["1|A"] * n,
            "to_node": ["1|B"] * n,
            "amount_usd": [1.0] * n,
        }
    )
    return frame


def test_pattern_that_crosses_the_cut_stays_with_its_start():
    frame = _rows()
    frame.loc[1, "pattern_id"] = "stack-0000"
    frame.loc[9, "pattern_id"] = "stack-0000"
    frame.loc[[1, 9], "is_laundering"] = 1
    assigned, _boundaries = assign_splits(frame)
    pattern = assigned.loc[assigned["pattern_id"] == "stack-0000"]
    assert set(pattern["split"]) == {"train"}
    late = pattern.loc[pattern["row_order"] == 9].iloc[0]
    assert late["split_time"] == "test"
    assert late["split"] == "train"
    assert int((assigned["split"] != assigned["split_time"]).sum()) == 1


def test_split_requires_enough_rows():
    with pytest.raises(SplitError):
        assign_splits(_rows(4))


def test_dev_world_places_each_typology_where_it_was_planted():
    raw, patterns = simulate(seed=0)
    assigned, _boundaries = assign_splits(ingest_frame(raw, patterns).frame)
    by_pattern = assigned.loc[assigned["pattern_id"].notna()].groupby("pattern_id")["split"].agg(set)
    assert by_pattern["stack-0000"] == {"train"}
    assert by_pattern["fan-out-0001"] == {"train"}
    assert by_pattern["fan-in-0002"] == {"val"}
    assert by_pattern["fan-in-0003"] == {"test"}
    stack = assigned.loc[assigned["pattern_id"] == "stack-0000"]
    assert "test" in set(stack["split_time"])
    assert int(((assigned["is_laundering"] == 1) & assigned["pattern_id"].isna()).sum()) == 0
    payroll = assigned.loc[assigned["from_account"] == "PAYROLL"]
    assert set(payroll["split"]) == {"train"}
    assert int(payroll["is_laundering"].sum()) == 0
