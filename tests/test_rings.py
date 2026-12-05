import pandas as pd

from mulesight.rings.assemble import assemble_rings, validate_narrative


def _edge(tx_id, minute, src, dst, score, amount=1000.0):
    return {
        "tx_id": tx_id,
        "ts": pd.Timestamp("2022-09-03 11:00") + pd.Timedelta(minutes=minute),
        "row_order": minute,
        "from_node": src,
        "to_node": dst,
        "amount_usd": amount,
        "score": score,
    }


def test_fan_out_becomes_one_ring_with_a_source():
    frame = pd.DataFrame(
        [
            _edge("e0", 0, "8|SOURCE", "8|M0", 0.2),
            _edge("e1", 5, "8|SOURCE", "8|M1", 0.7),
            _edge("e2", 10, "8|SOURCE", "8|M2", 0.9),
            _edge("e3", 15, "8|SOURCE", "8|M3", 0.95),
            _edge("noise", 3, "1|A", "1|B", 0.05, amount=20),
        ]
    )
    rings = assemble_rings(frame, threshold=0.5, support=0.2)
    assert len(rings) == 1
    ring = rings[0]
    assert "fan-out" in ring.typologies
    assert any(member.role == "source" and member.node == "8|SOURCE" for member in ring.members)
    assert "noise" not in ring.edge_ids
    assert validate_narrative(ring.narrative, ring.account_set()) == []


def test_narrative_rejects_an_unknown_account():
    unknown = validate_narrative("Forwarded to 9|GHOST.", {"8|SOURCE"})
    assert unknown == ["9|GHOST"]


def test_cycle_is_tagged():
    frame = pd.DataFrame(
        [
            _edge("c0", 0, "6|A", "6|B", 0.6, amount=700),
            _edge("c1", 15, "6|B", "6|C", 0.6, amount=700),
            _edge("c2", 30, "6|C", "6|D", 0.6, amount=700),
            _edge("c3", 45, "6|D", "6|A", 0.9, amount=700),
        ]
    )
    rings = assemble_rings(frame, threshold=0.5, support=0.5)
    assert len(rings) == 1
    assert "cycle" in rings[0].typologies
