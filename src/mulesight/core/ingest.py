"""IBM CSV to a canonical, causally sorted Parquet table."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mulesight.core.fx import to_usd
from mulesight.core.ids import node_key, norm_account, norm_bank
from mulesight.core.order import as_timestamp, sort_causal
from mulesight.core.patterns import Pattern, parse_patterns, transaction_key
from mulesight.core.schema import CANONICAL_COLUMNS, IBM_RENAME


class IngestError(ValueError):
    pass


@dataclass(frozen=True)
class IngestResult:
    frame: pd.DataFrame
    patterns: list[Pattern]
    unmatched_members: int
    data_hash: str


def _parse_amount(value: object) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().replace(",", "")
    if text == "":
        raise IngestError("amount is empty")
    return float(text)


def _parse_timestamp(value: object) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        return as_timestamp(value)
    text = str(value).strip()
    try:
        return as_timestamp(pd.to_datetime(text, format="%Y/%m/%d %H:%M"))
    except (ValueError, pd.errors.ParserError):
        parsed = pd.to_datetime(text, errors="raise")
        return as_timestamp(parsed)


def read_ibm_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    return rename_ibm_columns(frame)


def rename_ibm_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if "Timestamp" not in frame.columns and "timestamp" in frame.columns:
        return frame.copy()
    missing = [name for name in IBM_RENAME if name not in frame.columns]
    if missing:
        raise IngestError(f"IBM CSV is missing columns: {missing}")
    renamed = frame.rename(columns=IBM_RENAME)
    return renamed


def _match_patterns(frame: pd.DataFrame, patterns: list[Pattern]) -> tuple[pd.DataFrame, int]:
    buckets: dict[tuple, list[int]] = {}
    for position, row in frame.iterrows():
        key = transaction_key(
            row["ts"],
            row["from_bank"],
            row["from_account"],
            row["to_bank"],
            row["to_account"],
            float(row["amount_paid"]),
            str(row["payment_currency"]),
        )
        buckets.setdefault(key, []).append(int(position))

    pattern_ids = [pd.NA] * len(frame)
    typologies = [pd.NA] * len(frame)
    unmatched = 0
    for pattern in patterns:
        for member in pattern.members:
            positions = buckets.get(member.key())
            if not positions:
                unmatched += 1
                continue
            index = positions.pop(0)
            pattern_ids[index] = pattern.pattern_id
            typologies[index] = pattern.typology
    out = frame.copy()
    out["pattern_id"] = pd.Series(pattern_ids, dtype="string")
    out["typology"] = pd.Series(typologies, dtype="string")
    return out, unmatched


def _assign_node_ids(frame: pd.DataFrame) -> pd.DataFrame:
    keys = sorted(set(frame["from_node"]).union(frame["to_node"]))
    mapping = {key: index for index, key in enumerate(keys)}
    out = frame.copy()
    out["from_id"] = out["from_node"].map(mapping).astype("int64")
    out["to_id"] = out["to_node"].map(mapping).astype("int64")
    return out


def content_hash(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    ordered = sort_causal(frame)
    for row in ordered.itertuples(index=False):
        payload = "|".join(
            [
                str(row.tx_id),
                as_timestamp(row.ts).isoformat(),
                str(row.from_node),
                str(row.to_node),
                f"{float(row.amount_usd):.6f}",
                str(int(row.is_laundering)),
                "" if pd.isna(row.pattern_id) else str(row.pattern_id),
            ]
        )
        digest.update(payload.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def ingest_frame(raw: pd.DataFrame, patterns: list[Pattern] | None = None) -> IngestResult:
    """Normalize one transaction table. `raw` uses IBM headers or canonical names."""
    patterns = patterns or []
    frame = rename_ibm_columns(raw)
    required = [
        "timestamp",
        "from_bank",
        "from_account",
        "to_bank",
        "to_account",
        "amount_received",
        "receiving_currency",
        "amount_paid",
        "payment_currency",
        "payment_format",
        "is_laundering",
    ]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise IngestError(f"Transaction table is missing columns: {missing}")

    rows: list[dict[str, object]] = []
    for row_order, row in enumerate(frame.itertuples(index=False)):
        record = row._asdict()
        label = int(str(record["is_laundering"]).strip())
        if label not in (0, 1):
            raise IngestError(f"is_laundering must be 0 or 1, got {record['is_laundering']!r}")
        amount_paid = _parse_amount(record["amount_paid"])
        amount_received = _parse_amount(record["amount_received"])
        payment_currency = " ".join(str(record["payment_currency"]).strip().split())
        receiving_currency = " ".join(str(record["receiving_currency"]).strip().split())
        from_bank = norm_bank(record["from_bank"])
        to_bank = norm_bank(record["to_bank"])
        from_account = norm_account(record["from_account"])
        to_account = norm_account(record["to_account"])
        rows.append(
            {
                "tx_id": f"tx-{row_order:08d}",
                "row_order": row_order,
                "ts": _parse_timestamp(record["timestamp"]),
                "from_bank": from_bank,
                "from_account": from_account,
                "to_bank": to_bank,
                "to_account": to_account,
                "from_node": node_key(from_bank, from_account),
                "to_node": node_key(to_bank, to_account),
                "amount_received": amount_received,
                "receiving_currency": receiving_currency,
                "amount_paid": amount_paid,
                "payment_currency": payment_currency,
                "amount_usd": to_usd(amount_paid, payment_currency),
                "payment_format": " ".join(str(record["payment_format"]).strip().split()),
                "is_laundering": label,
            }
        )
    built = pd.DataFrame(rows)
    built, unmatched = _match_patterns(built, patterns)
    built = _assign_node_ids(built)
    built = sort_causal(built)
    built = built[CANONICAL_COLUMNS]
    return IngestResult(built, list(patterns), unmatched, content_hash(built))


def write_dataset(result: IngestResult, out_dir: Path, source_csv: str | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.frame.to_parquet(out_dir / "transactions.parquet", index=False)
    nodes = (
        pd.concat(
            [
                result.frame[["from_id", "from_node", "from_bank", "from_account"]].rename(
                    columns={
                        "from_id": "node_id",
                        "from_node": "node_key",
                        "from_bank": "bank",
                        "from_account": "account",
                    }
                ),
                result.frame[["to_id", "to_node", "to_bank", "to_account"]].rename(
                    columns={
                        "to_id": "node_id",
                        "to_node": "node_key",
                        "to_bank": "bank",
                        "to_account": "account",
                    }
                ),
            ],
            ignore_index=True,
        )
        .drop_duplicates("node_key")
        .sort_values("node_id")
    )
    nodes.to_parquet(out_dir / "nodes.parquet", index=False)
    manifest = {
        "n_transactions": int(len(result.frame)),
        "n_accounts": int(len(nodes)),
        "n_patterns": len(result.patterns),
        "unmatched_pattern_members": result.unmatched_members,
        "illicit_count": int(result.frame["is_laundering"].sum()),
        "data_hash": result.data_hash,
        "source_csv": source_csv,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def ingest_files(csv_path: Path, patterns_path: Path | None, out_dir: Path) -> IngestResult:
    raw = read_ibm_csv(csv_path)
    patterns = parse_patterns(patterns_path.read_text()) if patterns_path else []
    result = ingest_frame(raw, patterns)
    write_dataset(result, out_dir, source_csv=str(csv_path))
    return result
