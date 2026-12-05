"""Parser for IBM `*_Patterns.txt` laundering blocks."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from mulesight.core.ids import norm_account, norm_bank
from mulesight.core.order import as_timestamp

_BEGIN = re.compile(r"^BEGIN LAUNDERING ATTEMPT - (.+)$", re.IGNORECASE)
_END = re.compile(r"^END LAUNDERING ATTEMPT\b", re.IGNORECASE)


@dataclass(frozen=True)
class PatternMember:
    ts: pd.Timestamp
    from_bank: str
    from_account: str
    to_bank: str
    to_account: str
    amount_paid: float
    payment_currency: str

    def key(self) -> tuple[str, str, str, str, str, float, str]:
        return (
            self.ts.strftime("%Y-%m-%d %H:%M"),
            self.from_bank,
            self.from_account,
            self.to_bank,
            self.to_account,
            round(self.amount_paid, 2),
            self.payment_currency,
        )


@dataclass(frozen=True)
class Pattern:
    pattern_id: str
    typology: str
    header: str
    members: tuple[PatternMember, ...]


def normalize_typology(header_tail: str) -> str:
    head = header_tail.split(":", 1)[0].strip().lower()
    return "-".join(head.split())


def _parse_amount(text: str) -> float:
    return float(text.strip().replace(",", ""))


def _parse_member(line: str) -> PatternMember:
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != 11:
        raise ValueError(f"Pattern transaction row has {len(parts)} fields, expected 11: {line!r}")
    return PatternMember(
        ts=as_timestamp(pd.to_datetime(parts[0], format="%Y/%m/%d %H:%M")),
        from_bank=norm_bank(parts[1]),
        from_account=norm_account(parts[2]),
        to_bank=norm_bank(parts[3]),
        to_account=norm_account(parts[4]),
        amount_paid=_parse_amount(parts[7]),
        payment_currency=" ".join(parts[8].split()),
    )


def parse_patterns(text: str) -> list[Pattern]:
    patterns: list[Pattern] = []
    current_header: str | None = None
    current_members: list[PatternMember] = []

    def close(header: str, members: list[PatternMember]) -> None:
        typology = normalize_typology(header)
        pattern_id = f"{typology}-{len(patterns):04d}"
        patterns.append(Pattern(pattern_id, typology, header.strip(), tuple(members)))

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        begin = _BEGIN.match(line)
        if begin:
            if current_header is not None:
                raise ValueError(f"Pattern block opened before the previous one closed: {line}")
            current_header = begin.group(1).strip()
            current_members = []
            continue
        if _END.match(line):
            if current_header is None:
                raise ValueError(f"Pattern block ended without a begin line: {line}")
            close(current_header, current_members)
            current_header = None
            current_members = []
            continue
        if current_header is None:
            raise ValueError(f"Pattern row outside a block: {line}")
        current_members.append(_parse_member(line))

    if current_header is not None:
        raise ValueError("Pattern file ended inside an open laundering block")
    return patterns


def pattern_transactions(text: str) -> tuple[pd.DataFrame, list[Pattern]]:
    """Turn each labeled pattern block into transaction rows plus Pattern objects.

    The pattern file already contains the laundering transfers. This does not
    read the multi-million-row transaction CSV.
    """
    patterns: list[Pattern] = []
    rows: list[dict[str, object]] = []
    header: str | None = None
    members: list[PatternMember] = []

    def close(block_header: str, block_members: list[PatternMember]) -> None:
        typology = normalize_typology(block_header)
        patterns.append(
            Pattern(
                pattern_id=f"{typology}-{len(patterns):04d}",
                typology=typology,
                header=block_header.strip(),
                members=tuple(block_members),
            )
        )

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        begin = _BEGIN.match(line)
        if begin:
            if header is not None:
                raise ValueError(f"Pattern block opened before the previous one closed: {line}")
            header = begin.group(1).strip()
            members = []
            continue
        if _END.match(line):
            if header is None:
                raise ValueError(f"Pattern block ended without a begin line: {line}")
            close(header, members)
            header = None
            members = []
            continue
        if header is None:
            raise ValueError(f"Pattern row outside a block: {line}")
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 11:
            raise ValueError(f"Pattern transaction row has {len(parts)} fields, expected 11")
        member = _parse_member(line)
        members.append(member)
        rows.append(
            {
                "timestamp": parts[0],
                "from_bank": parts[1],
                "from_account": parts[2],
                "to_bank": parts[3],
                "to_account": parts[4],
                "amount_received": parts[5].replace(",", ""),
                "receiving_currency": parts[6],
                "amount_paid": parts[7].replace(",", ""),
                "payment_currency": parts[8],
                "payment_format": parts[9],
                "is_laundering": 1,
            }
        )
    if header is not None:
        raise ValueError("Pattern file ended inside an open laundering block")
    return pd.DataFrame(rows), patterns


def transaction_key(
    ts: object,
    from_bank: object,
    from_account: object,
    to_bank: object,
    to_account: object,
    amount_paid: float,
    payment_currency: str,
) -> tuple[str, str, str, str, str, float, str]:
    stamp = as_timestamp(ts)
    return (
        stamp.strftime("%Y-%m-%d %H:%M"),
        norm_bank(from_bank),
        norm_account(from_account),
        norm_bank(to_bank),
        norm_account(to_account),
        round(float(amount_paid), 2),
        " ".join(str(payment_currency).split()),
    )
