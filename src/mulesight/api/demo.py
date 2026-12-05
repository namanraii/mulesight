"""A short scripted day for the console. Payroll is legitimate. The fan-out is not."""

from __future__ import annotations


def demo_transactions() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, amount in enumerate((40, 18, 220, 75)):
        rows.append(
            {
                "tx_id": f"bg-{index}",
                "timestamp": f"2022/09/03 09:{index:02d}",
                "from_bank": 1,
                "from_account": f"B{index}",
                "to_bank": 2,
                "to_account": f"C{index}",
                "amount_paid": amount,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
            }
        )
    for index in range(5):
        rows.append(
            {
                "tx_id": f"pay-{index}",
                "timestamp": f"2022/09/03 10:{index:02d}",
                "from_bank": 1,
                "from_account": "PAYROLL",
                "to_bank": 1,
                "to_account": f"EMP{index}",
                "amount_paid": 2400,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
            }
        )
    for index in range(4):
        rows.append(
            {
                "tx_id": f"fan-{index}",
                "timestamp": f"2022/09/03 11:{10 + index * 5:02d}",
                "from_bank": 8,
                "from_account": "SOURCE",
                "to_bank": 8,
                "to_account": f"MULE{index}",
                "amount_paid": 980 + index * 10,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
            }
        )
    cycle = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]
    for index, (src, dst) in enumerate(cycle):
        rows.append(
            {
                "tx_id": f"cyc-{index}",
                "timestamp": f"2022/09/03 13:{index * 15:02d}",
                "from_bank": 6,
                "from_account": src,
                "to_bank": 6,
                "to_account": dst,
                "amount_paid": 700,
                "payment_currency": "US Dollar",
                "payment_format": "Wire",
            }
        )
    return rows
