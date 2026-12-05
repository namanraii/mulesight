from pathlib import Path

from fastapi.testclient import TestClient

from mulesight.api.app import create_app


def test_demo_queue_disposition_and_audit(tmp_path: Path):
    app = create_app(tmp_path / "mulesight.db")
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["models"]["rules"] is True

    loaded = client.post("/v1/demo")
    assert loaded.status_code == 200
    assert loaded.json()["accepted"] > 0

    rings = client.get("/v1/rings").json()["rings"]
    assert rings
    fan = next(ring for ring in rings if any(member["node"] == "8|SOURCE" for member in ring["members"]))
    assert "fan-out" in fan["typologies"]
    assert any(member["role"] == "source" for member in fan["members"])
    assert any(any(member["node"] == "1|PAYROLL" for member in ring["members"]) for ring in rings)

    detail = client.get(f"/v1/rings/{fan['ring_id']}")
    assert detail.status_code == 200
    assert detail.json()["edges"]

    explanation = client.get(f"/v1/rings/{fan['ring_id']}/explanation").json()
    assert explanation["unknown_entities"] == []
    assert "8|SOURCE" in explanation["narrative"]

    report = client.get(f"/v1/rings/{fan['ring_id']}/report").json()
    assert "8|SOURCE" in report["markdown"]

    disposed = client.post(
        f"/v1/rings/{fan['ring_id']}/disposition",
        json={"action": "dismiss", "notes": "payroll-like but the source is not a payroll account"},
    )
    assert disposed.status_code == 200
    assert disposed.json()["status"] == "dismiss"
    audit = client.get(f"/v1/rings/{fan['ring_id']}/audit").json()["events"]
    assert audit[0]["action"] == "dismiss"
    assert client.get("/v1/rings?status=dismiss").json()["rings"]

    neighborhood = client.get("/v1/accounts/8|SOURCE/neighborhood").json()
    assert "8|SOURCE" in neighborhood["nodes"]
    assert neighborhood["edges"]

    again = client.post(
        "/v1/transactions:batch",
        json={
            "transactions": [
                {
                    "tx_id": "fan-0",
                    "timestamp": "2022/09/03 11:10",
                    "from_bank": 8,
                    "from_account": "SOURCE",
                    "to_bank": 8,
                    "to_account": "MULE0",
                    "amount_paid": 980,
                    "payment_currency": "US Dollar",
                    "payment_format": "ACH",
                }
            ]
        },
    )
    assert again.json()["accepted"] == 0


def test_bad_disposition_is_rejected(tmp_path: Path):
    client = TestClient(create_app(tmp_path / "mulesight.db"))
    client.post("/v1/demo")
    ring_id = client.get("/v1/rings").json()["rings"][0]["ring_id"]
    response = client.post(
        f"/v1/rings/{ring_id}/disposition",
        json={"action": "delete", "notes": ""},
    )
    assert response.status_code == 422
