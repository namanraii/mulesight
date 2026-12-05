import pandas as pd

from mulesight.core.asof import asof_edge_features, incident_edges_before
from mulesight.core.ingest import ingest_frame
from mulesight.core.quality import check_feature_frame
from mulesight.core.schema import ASOF_FEATURE_COLUMNS, LABEL_COLUMNS
from mulesight.sim.generate import simulate


def _world():
    raw, patterns = simulate(n_background=80, seed=3)
    return ingest_frame(raw, patterns).frame


def test_feature_columns_exclude_labels():
    assert set(ASOF_FEATURE_COLUMNS).isdisjoint(LABEL_COLUMNS)
    features = asof_edge_features(_world())
    check_feature_frame(features)


def test_flipping_labels_does_not_change_features():
    frame = _world()
    flipped = frame.copy()
    flipped["is_laundering"] = 1 - flipped["is_laundering"]
    flipped["pattern_id"] = pd.NA
    flipped["typology"] = pd.NA
    left = asof_edge_features(frame).set_index("tx_id").sort_index()
    right = asof_edge_features(flipped).set_index("tx_id").sort_index()
    pd.testing.assert_frame_equal(left, right)


def test_same_timestamp_respects_row_order():
    raw = pd.DataFrame(
        [
            {
                "timestamp": "2022/09/01 00:00",
                "from_bank": 1,
                "from_account": "A",
                "to_bank": 1,
                "to_account": "B",
                "amount_received": 10,
                "receiving_currency": "US Dollar",
                "amount_paid": 10,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
                "is_laundering": 0,
            },
            {
                "timestamp": "2022/09/01 00:00",
                "from_bank": 1,
                "from_account": "A",
                "to_bank": 1,
                "to_account": "C",
                "amount_received": 12,
                "receiving_currency": "US Dollar",
                "amount_paid": 12,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
                "is_laundering": 0,
            },
        ]
    )
    frame = ingest_frame(raw).frame
    features = asof_edge_features(frame).set_index("tx_id")
    earlier = frame.loc[frame["row_order"] == 0, "tx_id"].iloc[0]
    later = frame.loc[frame["row_order"] == 1, "tx_id"].iloc[0]
    assert features.loc[earlier, "sender_out_count_1h"] == 0
    assert features.loc[later, "sender_out_count_1h"] == 1
    assert features.loc[later, "seconds_since_sender_prev"] == 0
    assert later not in incident_edges_before(frame, earlier)
    assert earlier in incident_edges_before(frame, later)


def test_injected_future_event_is_invisible():
    frame = _world()
    before = asof_edge_features(frame)
    target = frame.iloc[len(frame) // 2]
    future = target.copy()
    future["tx_id"] = "tx-future"
    future["row_order"] = int(frame["row_order"].max()) + 1
    future["ts"] = pd.Timestamp(target["ts"]) + pd.Timedelta(days=1)
    future["amount_usd"] = 1_000_000_000.0
    future["is_laundering"] = 1
    future["pattern_id"] = pd.NA
    future["typology"] = "should-not-leak"
    augmented = pd.concat([frame, future.to_frame().T], ignore_index=True)
    augmented["row_order"] = augmented["row_order"].astype(int)
    augmented["amount_usd"] = augmented["amount_usd"].astype(float)
    augmented["is_laundering"] = augmented["is_laundering"].astype(int)
    after = asof_edge_features(augmented)
    merged = before.merge(after, on="tx_id", suffixes=("_before", "_after"))
    for column in ASOF_FEATURE_COLUMNS:
        pd.testing.assert_series_equal(
            merged[f"{column}_before"],
            merged[f"{column}_after"],
            check_names=False,
            obj=column,
        )
    assert "tx-future" not in incident_edges_before(augmented, str(target["tx_id"]))


def test_one_hour_window_drops_older_sender_activity():
    raw = pd.DataFrame(
        [
            {
                "timestamp": "2022/09/01 00:00",
                "from_bank": 1,
                "from_account": "A",
                "to_bank": 2,
                "to_account": "B",
                "amount_received": 10,
                "receiving_currency": "US Dollar",
                "amount_paid": 10,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
                "is_laundering": 0,
            },
            {
                "timestamp": "2022/09/01 00:30",
                "from_bank": 1,
                "from_account": "A",
                "to_bank": 2,
                "to_account": "C",
                "amount_received": 10,
                "receiving_currency": "US Dollar",
                "amount_paid": 10,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
                "is_laundering": 0,
            },
            {
                "timestamp": "2022/09/01 01:00",
                "from_bank": 1,
                "from_account": "A",
                "to_bank": 2,
                "to_account": "D",
                "amount_received": 10,
                "receiving_currency": "US Dollar",
                "amount_paid": 10,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
                "is_laundering": 0,
            },
            {
                "timestamp": "2022/09/01 03:00",
                "from_bank": 1,
                "from_account": "A",
                "to_bank": 2,
                "to_account": "E",
                "amount_received": 10,
                "receiving_currency": "US Dollar",
                "amount_paid": 10,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
                "is_laundering": 0,
            },
        ]
    )
    frame = ingest_frame(raw).frame
    features = asof_edge_features(frame).set_index("tx_id")
    by_order = frame.set_index("row_order")["tx_id"]
    assert features.loc[by_order[0], "sender_out_count_1h"] == 0
    assert features.loc[by_order[1], "sender_out_count_1h"] == 1
    assert features.loc[by_order[2], "sender_out_count_1h"] == 2
    # 00:00 and 00:30 are both outside the hour before 03:00. 01:00 is exactly two hours before.
    assert features.loc[by_order[3], "sender_out_count_1h"] == 0
