import pytest

from mulesight.core.patterns import parse_patterns


def test_parse_zero_padded_banks_and_typology():
    text = """
BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out
2022/09/06 14:12,000008,8089DC420,000017,80936C2A0,10476.07,Euro,10476.07,Euro,ACH,1
2022/09/07 05:47,000008,8089DC420,000009,807051670,234399.31,Ruble,234399.31,Ruble,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - SCATTER-GATHER
2022/09/09 21:07,000236,8021353D0,000152,80266F880,11931.69,Euro,11931.69,Euro,ACH,1
END LAUNDERING ATTEMPT - SCATTER-GATHER
"""
    patterns = parse_patterns(text)
    assert [item.typology for item in patterns] == ["fan-out", "scatter-gather"]
    assert patterns[0].pattern_id == "fan-out-0000"
    assert patterns[0].members[0].from_bank == "8"
    assert patterns[0].members[0].to_bank == "17"
    assert patterns[0].members[0].amount_paid == 10476.07
    assert patterns[1].members[0].key()[0] == "2022-09-09 21:07"


def test_unclosed_block_raises():
    with pytest.raises(ValueError, match="open"):
        parse_patterns("BEGIN LAUNDERING ATTEMPT - CYCLE\n")


def test_row_outside_block_raises():
    with pytest.raises(ValueError, match="outside"):
        parse_patterns("2022/09/01 00:00,1,A,1,B,1,US Dollar,1,US Dollar,ACH,1\n")
