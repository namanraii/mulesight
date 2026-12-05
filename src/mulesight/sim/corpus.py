"""Larger synthetic world for training. The week-1 `simulate` defaults stay unchanged.

Rings are short, so a pattern usually sits inside one temporal split. Payroll
fan-outs and merchant fan-ins are legitimate and unlabeled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mulesight.core.patterns import Pattern
from mulesight.sim.generate import _at, _chain, _row

TYPOLOGIES = ("fan-out", "fan-in", "cycle", "scatter-gather", "gather-scatter", "stack")


def _start(minute: int) -> pd.Timestamp:
    return _at(0, 0) + pd.Timedelta(minutes=int(minute))


def _plant(typology: str, index: int, start: pd.Timestamp) -> tuple[Pattern, list[dict[str, object]]]:
    bank = 20 + TYPOLOGIES.index(typology)
    tag = f"R{typology[:3].upper()}{index:02d}"
    rng_amounts = [800.0 + 15 * hop for hop in range(6)]

    if typology == "fan-out":
        hops = [
            (start + pd.Timedelta(minutes=10 * hop), bank, f"{tag}S", bank, f"{tag}M{hop}", rng_amounts[hop])
            for hop in range(4)
        ]
        header = "FAN-OUT: corpus"
    elif typology == "fan-in":
        hops = [
            (start + pd.Timedelta(minutes=8 * hop), bank, f"{tag}S{hop}", bank, f"{tag}C", rng_amounts[hop])
            for hop in range(4)
        ]
        header = "FAN-IN: corpus"
    elif typology == "cycle":
        nodes = [f"{tag}{hop}" for hop in range(4)]
        hops = []
        for hop in range(4):
            src = nodes[hop]
            dst = nodes[(hop + 1) % 4]
            hops.append((start + pd.Timedelta(minutes=20 * hop), bank, src, bank, dst, 700.0 + hop))
        header = "CYCLE: corpus"
    elif typology == "scatter-gather":
        hops = []
        for hop in range(3):
            hops.append(
                (start + pd.Timedelta(minutes=5 * hop), bank, f"{tag}S", bank, f"{tag}M{hop}", 900.0)
            )
            hops.append(
                (
                    start + pd.Timedelta(minutes=40 + 5 * hop),
                    bank,
                    f"{tag}M{hop}",
                    bank,
                    f"{tag}K",
                    860.0,
                )
            )
        header = "SCATTER-GATHER: corpus"
    elif typology == "gather-scatter":
        hops = []
        for hop in range(3):
            hops.append(
                (start + pd.Timedelta(minutes=6 * hop), bank, f"{tag}S{hop}", bank, f"{tag}H", 650.0)
            )
        for hop in range(3):
            hops.append(
                (
                    start + pd.Timedelta(minutes=50 + 6 * hop),
                    bank,
                    f"{tag}H",
                    bank,
                    f"{tag}D{hop}",
                    620.0,
                )
            )
        header = "GATHER-SCATTER: corpus"
    else:
        nodes = [f"{tag}{hop}" for hop in range(5)]
        hops = [
            (
                start + pd.Timedelta(minutes=15 * hop),
                bank,
                nodes[hop],
                bank,
                nodes[hop + 1],
                1000.0 - 30 * hop,
            )
            for hop in range(4)
        ]
        header = "STACK: corpus"
    return _chain(header, typology, hops)


def simulate_corpus(
    n_background: int = 1500,
    rings_per_type: int = 4,
    seed: int = 0,
    days: int = 12,
) -> tuple[pd.DataFrame, list[Pattern]]:
    if n_background < 50:
        raise ValueError("n_background must be at least 50")
    if rings_per_type < 1:
        raise ValueError("rings_per_type must be at least 1")
    rng = np.random.default_rng(seed)
    accounts = [f"B{i:04d}" for i in range(80)]
    banks = np.array([1, 2, 3, 4])
    span = days * 24 * 60
    rows: list[dict[str, object]] = []
    for index in range(n_background):
        ts = _start(int(index * span / n_background))
        src_i = int(rng.integers(0, len(accounts)))
        dst_i = int(rng.integers(0, len(accounts) - 1))
        if dst_i >= src_i:
            dst_i += 1
        rows.append(
            _row(
                ts,
                int(banks[int(rng.integers(0, len(banks)))]),
                accounts[src_i],
                int(banks[int(rng.integers(0, len(banks)))]),
                accounts[dst_i],
                float(rng.integers(15, 4_000)),
                currency="US Dollar",
                payment_format="ACH",
            )
        )

    for day in range(0, days, 2):
        payroll_ts = _at(day, 9)
        for offset in range(5):
            rows.append(
                _row(
                    payroll_ts + pd.Timedelta(minutes=offset),
                    1,
                    f"PAY{day}",
                    1,
                    f"EMP{day}{offset}",
                    2_400.0,
                    payment_format="ACH",
                )
            )
        merchant_ts = _at(day, 16)
        for offset in range(4):
            rows.append(
                _row(
                    merchant_ts + pd.Timedelta(minutes=offset),
                    2,
                    f"SHOP{day}{offset}",
                    2,
                    f"STORE{day}",
                    45.0 + offset,
                    payment_format="Credit Card",
                )
            )

    patterns: list[Pattern] = []
    total = len(TYPOLOGIES) * rings_per_type
    slot = 0
    planted_rows: list[dict[str, object]] = []
    for typology in TYPOLOGIES:
        for index in range(rings_per_type):
            minute = int((slot + 1) / (total + 1) * (span - 180))
            pattern, planted = _plant(typology, index, _start(minute))
            patterns.append(pattern)
            planted_rows.extend(planted)
            slot += 1
    rows.extend(planted_rows)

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
