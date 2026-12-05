from pathlib import Path

import pandas as pd
import pytest

from mulesight.core.fx import UnknownCurrencyError
from mulesight.core.ingest import ingest_files, ingest_frame
from mulesight.core.patterns import parse_patterns
from mulesight.core.quality import QualityError, check_transactions
from mulesight.sim.generate import simulate, write_simulation


def test_comma_amounts_and_padded_banks_round_trip(tmp_path: Path):
    csv_path = tmp_path / "tiny.csv"
    csv_path.write_text(
        "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
        "Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
        "2022/09/01 00:20,0217,8000EBD30,003514,801F08FB0,\"3,697.34\",Yen,\"3,697.34\",Yen,ACH,1\n"
        "2022/09/01 00:00,10,8000F4580,1,8000F5340,10.00,US Dollar,10.00,US Dollar,Cheque,0\n"
    )
    patterns = tmp_path / "patterns.txt"
    patterns.write_text(
        "BEGIN LAUNDERING ATTEMPT - FAN-OUT\n"
        "2022/09/01 00:20,000217,8000EBD30,003514,801F08FB0,3697.34,Yen,3697.34,Yen,ACH,1\n"
        "END LAUNDERING ATTEMPT - FAN-OUT\n"
    )
    result = ingest_files(csv_path, patterns, tmp_path / "out")
    assert result.unmatched_members == 0
    yen = result.frame.loc[result.frame["is_laundering"] == 1].iloc[0]
    assert yen["from_bank"] == "217"
    assert yen["to_bank"] == "3514"
    assert yen["amount_paid"] == pytest.approx(3697.34)
    assert yen["amount_usd"] == pytest.approx(3697.34 * 0.007)
    assert yen["pattern_id"] == "fan-out-0000"
    # The later clock time was written first. Causal order puts 00:00 first.
    assert result.frame["ts"].is_monotonic_increasing
    assert result.frame.iloc[0]["row_order"] == 1
    check_transactions(result.frame)


def test_unknown_currency_raises():
    raw = pd.DataFrame(
        [
            {
                "timestamp": "2022/09/01 00:00",
                "from_bank": 1,
                "from_account": "A",
                "to_bank": 2,
                "to_account": "B",
                "amount_received": 1,
                "receiving_currency": "Space Bucks",
                "amount_paid": 1,
                "payment_currency": "Space Bucks",
                "payment_format": "ACH",
                "is_laundering": 0,
            }
        ]
    )
    with pytest.raises(UnknownCurrencyError):
        ingest_frame(raw)


def test_bad_label_raises():
    raw = pd.DataFrame(
        [
            {
                "timestamp": "2022/09/01 00:00",
                "from_bank": 1,
                "from_account": "A",
                "to_bank": 2,
                "to_account": "B",
                "amount_received": 1,
                "receiving_currency": "US Dollar",
                "amount_paid": 1,
                "payment_currency": "US Dollar",
                "payment_format": "ACH",
                "is_laundering": 2,
            }
        ]
    )
    with pytest.raises(ValueError, match="is_laundering"):
        ingest_frame(raw)


def test_simulation_file_round_trip_matches_in_memory(tmp_path: Path):
    frame, patterns = simulate(n_background=80, seed=1)
    direct = ingest_frame(frame, patterns)
    write_simulation(frame, patterns, tmp_path)
    via_files = ingest_files(tmp_path / "transactions.csv", tmp_path / "patterns.txt", tmp_path / "parquet")
    assert via_files.unmatched_members == 0
    assert via_files.data_hash == direct.data_hash
    assert int(via_files.frame["is_laundering"].sum()) == 16
    check_transactions(via_files.frame)
    reparsed = parse_patterns((tmp_path / "patterns.txt").read_text())
    assert [item.pattern_id for item in reparsed] == [item.pattern_id for item in patterns]


def test_quality_rejects_a_shuffled_copy():
    frame, patterns = simulate(n_background=80, seed=2)
    clean = ingest_frame(frame, patterns).frame
    shuffled = clean.sample(frac=1, random_state=0).reset_index(drop=True)
    with pytest.raises(QualityError, match="causal order"):
        check_transactions(shuffled)
