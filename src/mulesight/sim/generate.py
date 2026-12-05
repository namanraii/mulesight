"""Dev dataset with benign traffic, hard negatives, and planted rings.

The generator writes the same CSV and pattern-block layout as IBM AMLworld so
ingestion is exercised without downloading the Kaggle files. It is not a
substitute for the published benchmark.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from mulesight.core.ids import norm_account, norm_bank
from mulesight.core.order import as_timestamp
from mulesight.core.patterns import Pattern, PatternMember

_FORMATS = ("ACH", "Cheque", "Credit Card", "Wire")


def _at(days: int, hours: int, minutes: int = 0) -> pd.Timestamp:
    return as_timestamp(pd.Timestamp("2022-09-01") + pd.Timedelta(days=days, hours=hours, minutes=minutes))


def _member(
    ts: pd.Timestamp,
    from_bank: int,
    from_account: str,
    to_bank: int,
    to_account: str,
    amount: float,
    currency: str = "US Dollar",
) -> PatternMember:
    return PatternMember(
        ts=as_timestamp(ts),
        from_bank=norm_bank(from_bank),
        from_account=norm_account(from_account),
        to_bank=norm_bank(to_bank),
        to_account=norm_account(to_account),
        amount_paid=float(amount),
        payment_currency=currency,
    )


def _row(
    ts: pd.Timestamp,
    from_bank: int,
    from_account: str,
    to_bank: int,
    to_account: str,
    amount: float,
    *,
    currency: str = "US Dollar",
    payment_format: str = "ACH",
    is_laundering: int = 0,
) -> dict[str, object]:
    return {
        "timestamp": as_timestamp(ts),
        "from_bank": from_bank,
        "from_account": from_account,
        "to_bank": to_bank,
        "to_account": to_account,
        "amount_received": float(amount),
        "receiving_currency": currency,
        "amount_paid": float(amount),
        "payment_currency": currency,
        "payment_format": payment_format,
        "is_laundering": is_laundering,
    }


def _chain(pattern_header: str, typology: str, hops: list[tuple]) -> tuple[Pattern, list[dict[str, object]]]:
    members: list[PatternMember] = []
    rows: list[dict[str, object]] = []
    for ts, src_bank, src, dst_bank, dst, amount in hops:
        members.append(_member(ts, src_bank, src, dst_bank, dst, amount))
        rows.append(
            _row(ts, src_bank, src, dst_bank, dst, amount, payment_format="ACH", is_laundering=1)
        )
    pattern = Pattern(pattern_id="", typology=typology, header=pattern_header, members=tuple(members))
    return pattern, rows


def simulate(n_background: int = 800, seed: int = 0) -> tuple[pd.DataFrame, list[Pattern]]:
    """Build one reproducible dev world. File order is shuffled; time is not."""
    if n_background < 50:
        raise ValueError("n_background must be at least 50 so the time cuts are meaningful")
    rng = np.random.default_rng(seed)
    accounts = [f"A{i:04d}" for i in range(60)]
    banks = np.array([1, 2, 3, 4])
    span_minutes = 10 * 24 * 60
    rows: list[dict[str, object]] = []
    for index in range(n_background):
        ts = _at(0, 0) + pd.Timedelta(minutes=int(index * span_minutes / n_background))
        src_i = int(rng.integers(0, len(accounts)))
        dst_i = int(rng.integers(0, len(accounts) - 1))
        if dst_i >= src_i:
            dst_i += 1
        currency = "Yen" if index == 0 else "US Dollar"
        amount = float(rng.integers(10, 5_000)) if currency == "US Dollar" else 10_000.0
        rows.append(
            _row(
                ts,
                int(banks[int(rng.integers(0, len(banks)))]),
                accounts[src_i],
                int(banks[int(rng.integers(0, len(banks)))]),
                accounts[dst_i],
                amount,
                currency=currency,
                payment_format=_FORMATS[index % len(_FORMATS)],
            )
        )

    # Hard negatives: payroll fan-out and a merchant fan-in. Legitimate, so unlabeled.
    payroll_ts = _at(4, 9)
    for offset, employee in enumerate([f"E{i:04d}" for i in range(6)]):
        rows.append(
            _row(
                payroll_ts + pd.Timedelta(minutes=offset),
                1,
                "PAYROLL",
                1,
                employee,
                2_500.0,
                payment_format="ACH",
            )
        )
    merchant_ts = _at(4, 15)
    for offset, shopper in enumerate([f"S{i:04d}" for i in range(5)]):
        rows.append(
            _row(
                merchant_ts + pd.Timedelta(minutes=offset),
                2,
                shopper,
                2,
                "MERCHANT",
                80.0 + offset,
                payment_format="Credit Card",
            )
        )

    patterns: list[Pattern] = []
    stack, stack_rows = _chain(
        "STACK: layering chain",
        "stack",
        [
            (_at(0, 12), 9, "PSTACK0", 9, "PSTACK1", 1_000.0),
            (_at(2, 1), 9, "PSTACK1", 9, "PSTACK2", 990.0),
            (_at(3, 1), 9, "PSTACK2", 9, "PSTACK3", 980.0),
            (_at(8, 1), 9, "PSTACK3", 9, "PSTACK4", 970.0),
            (_at(9, 12), 9, "PSTACK4", 9, "PSTACK5", 960.0),
        ],
    )
    fan_out, fan_out_rows = _chain(
        "FAN-OUT: burst",
        "fan-out",
        [
            (_at(1, 6, 10 * i), 8, "PFANOUT", 8, f"POUT{i}", 400.0 + i)
            for i in range(4)
        ],
    )
    fan_in_val, fan_in_val_rows = _chain(
        "FAN-IN: validation window",
        "fan-in",
        [(_at(7, 3, 5 * i), 7, f"PVIN{i}", 7, "PCOLLECTVAL", 300.0 + i) for i in range(3)],
    )
    fan_in_test, fan_in_test_rows = _chain(
        "FAN-IN: test window",
        "fan-in",
        [(_at(9, 8, 5 * i), 6, f"PTIN{i}", 6, "PCOLLECTTEST", 450.0 + i) for i in range(4)],
    )
    for pattern, planted in (
        (stack, stack_rows),
        (fan_out, fan_out_rows),
        (fan_in_val, fan_in_val_rows),
        (fan_in_test, fan_in_test_rows),
    ):
        patterns.append(pattern)
        rows.extend(planted)

    order = rng.permutation(len(rows))
    shuffled = [rows[int(i)] for i in order]
    numbered = [
        Pattern(
            pattern_id=f"{pattern.typology}-{index:04d}",
            typology=pattern.typology,
            header=pattern.header,
            members=pattern.members,
        )
        for index, pattern in enumerate(patterns)
    ]
    return pd.DataFrame(shuffled), numbered


def format_patterns(patterns: list[Pattern]) -> str:
    blocks: list[str] = []
    for pattern in patterns:
        lines = [f"BEGIN LAUNDERING ATTEMPT - {pattern.header}"]
        for member in pattern.members:
            lines.append(
                ",".join(
                    [
                        member.ts.strftime("%Y/%m/%d %H:%M"),
                        f"{int(member.from_bank):06d}",
                        member.from_account,
                        f"{int(member.to_bank):06d}",
                        member.to_account,
                        f"{member.amount_paid:.2f}",
                        member.payment_currency,
                        f"{member.amount_paid:.2f}",
                        member.payment_currency,
                        "ACH",
                        "1",
                    ]
                )
            )
        lines.append(f"END LAUNDERING ATTEMPT - {pattern.typology.upper()}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def write_ibm_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Timestamp",
                "From Bank",
                "Account",
                "To Bank",
                "Account",
                "Amount Received",
                "Receiving Currency",
                "Amount Paid",
                "Payment Currency",
                "Payment Format",
                "Is Laundering",
            ]
        )
        for row in frame.itertuples(index=False):
            writer.writerow(
                [
                    pd.Timestamp(row.timestamp).strftime("%Y/%m/%d %H:%M"),
                    row.from_bank,
                    row.from_account,
                    row.to_bank,
                    row.to_account,
                    f"{float(row.amount_received):.2f}",
                    row.receiving_currency,
                    f"{float(row.amount_paid):.2f}",
                    row.payment_currency,
                    row.payment_format,
                    int(row.is_laundering),
                ]
            )


def write_simulation(frame: pd.DataFrame, patterns: list[Pattern], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_ibm_csv(frame, out_dir / "transactions.csv")
    (out_dir / "patterns.txt").write_text(format_patterns(patterns))
