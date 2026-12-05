import pandas as pd

from mulesight.core.asof import asof_edge_features
from mulesight.core.ingest import ingest_frame
from mulesight.eval.metrics import jaccard, minority_f1, ring_recovery
from mulesight.models.sample import sample_neighborhoods


def test_closing_edge_sees_the_cycle_and_not_the_future():
    raw = pd.DataFrame(
        [
            {
                "timestamp": "2022/09/03 13:00",
                "from_bank": 6,
                "from_account": "A",
                "to_bank": 6,
                "to_account": "B",
                "amount_received": 10,
                "receiving_currency": "US Dollar",
                "amount_paid": 10,
                "payment_currency": "US Dollar",
                "payment_format": "Wire",
                "is_laundering": 1,
            },
            {
                "timestamp": "2022/09/03 13:20",
                "from_bank": 6,
                "from_account": "B",
                "to_bank": 6,
                "to_account": "A",
                "amount_received": 10,
                "receiving_currency": "US Dollar",
                "amount_paid": 10,
                "payment_currency": "US Dollar",
                "payment_format": "Wire",
                "is_laundering": 1,
            },
        ]
    )
    frame = ingest_frame(raw).frame
    features = asof_edge_features(frame).set_index("tx_id")
    closing = frame.loc[frame["row_order"] == 1, "tx_id"].iloc[0]
    opening = frame.loc[frame["row_order"] == 0, "tx_id"].iloc[0]
    assert features.loc[opening, "cycle_flag"] == 0
    assert features.loc[closing, "cycle_flag"] == 1

    future = frame.iloc[0].copy()
    future["tx_id"] = "later"
    future["row_order"] = 9
    future["ts"] = pd.Timestamp("2022/09/04 13:00")
    future["amount_usd"] = 50_000
    augmented = pd.concat([frame, future.to_frame().T], ignore_index=True)
    augmented["row_order"] = augmented["row_order"].astype(int)
    augmented["amount_usd"] = augmented["amount_usd"].astype(float)
    before = {graph.tx_id: graph for graph in sample_neighborhoods(frame)}
    after = {graph.tx_id: graph for graph in sample_neighborhoods(augmented)}
    assert before[str(opening)].edges == after[str(opening)].edges
    assert len(after["later"].edges) > len(before[str(opening)].edges)


def test_metric_helpers():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    labels = pd.Series([0, 1, 1, 0]).to_numpy()
    scores = pd.Series([0.1, 0.9, 0.2, 0.8]).to_numpy()
    assert minority_f1(labels, scores, 0.5) == 0.5
    recovery = ring_recovery([{"a", "b", "c"}], [{"a", "b", "d"}], 0.5)
    assert recovery["recall"] == 1.0
    assert ring_recovery([{"a"}], [{"z"}], 0.5)["recall"] == 0.0
