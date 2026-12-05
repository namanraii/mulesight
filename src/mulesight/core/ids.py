"""Identifier normalization. Bank ids in the pattern file are zero-padded; the CSV is not."""

from __future__ import annotations

import math


def norm_bank(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("bank id is missing")
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    try:
        return str(int(text, 10))
    except ValueError:
        return text


def norm_account(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("account id is missing")
    return str(value).strip().upper()


def node_key(bank: object, account: object) -> str:
    return f"{norm_bank(bank)}|{norm_account(account)}"
