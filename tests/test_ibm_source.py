from pathlib import Path

from fastapi.testclient import TestClient

from mulesight.api.app import create_app
from mulesight.core.patterns import pattern_transactions


def test_pattern_transactions_keep_each_block():
    text = """
BEGIN LAUNDERING ATTEMPT - FAN-OUT: sample
2022/09/01 01:00,000008,SRC,000008,M0,100.00,US Dollar,100.00,US Dollar,ACH,1
2022/09/01 01:05,000008,SRC,000008,M1,100.00,US Dollar,100.00,US Dollar,ACH,1
2022/09/01 01:10,000008,SRC,000008,M2,110.00,US Dollar,110.00,US Dollar,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - CYCLE
2022/09/02 02:00,000006,A,000006,B,50.00,Euro,50.00,Euro,Wire,1
2022/09/02 02:10,000006,B,000006,A,50.00,Euro,50.00,Euro,Wire,1
END LAUNDERING ATTEMPT - CYCLE
"""
    frame, patterns = pattern_transactions(text)
    assert len(frame) == 5
    assert [item.pattern_id for item in patterns] == ["fan-out-0000", "cycle-0001"]
    assert frame.iloc[0]["from_bank"] == "000008"


def test_ibm_endpoint_loads_labeled_rings(tmp_path: Path, monkeypatch):
    patterns = tmp_path / "patterns.txt"
    patterns.write_text(
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT\n"
        "2022/09/03 11:10,8,SOURCE,8,MULE0,980.00,US Dollar,980.00,US Dollar,ACH,1\n"
        "2022/09/03 11:15,8,SOURCE,8,MULE1,990.00,US Dollar,990.00,US Dollar,ACH,1\n"
        "2022/09/03 11:20,8,SOURCE,8,MULE2,1000.00,US Dollar,1000.00,US Dollar,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-OUT\n"
    )
    monkeypatch.setenv("MULESIGHT_IBM_PATTERNS", str(patterns))
    client = TestClient(create_app(tmp_path / "desk.db"))
    loaded = client.post("/v1/sources/ibm")
    assert loaded.status_code == 200
    body = loaded.json()
    assert body["accepted"] == 3
    assert body["source"] == "IBM HI-Small labels"
    assert len(body["rings"]) == 1
    ring = body["rings"][0]
    assert ring["ring_id"] == "fan-out-0000"
    assert "dataset" in ring["narrative"]
    detail = client.get(f"/v1/rings/{ring['ring_id']}")
    assert detail.status_code == 200
    assert len(detail.json()["edges"]) == 3
    health = client.get("/health").json()
    assert health["models"]["source"] == "IBM HI-Small labels"
