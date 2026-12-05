"""Column contracts for IBM AMLworld files and the canonical transaction table.

Labels never belong in a feature frame. `LABEL_COLUMNS` is the list the
leakage tests check against.
"""

from __future__ import annotations

IBM_COLUMNS = [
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

# pandas renames the second "Account" header when it reads an IBM CSV.
IBM_RENAME = {
    "Timestamp": "timestamp",
    "From Bank": "from_bank",
    "Account": "from_account",
    "To Bank": "to_bank",
    "Account.1": "to_account",
    "Amount Received": "amount_received",
    "Receiving Currency": "receiving_currency",
    "Amount Paid": "amount_paid",
    "Payment Currency": "payment_currency",
    "Payment Format": "payment_format",
    "Is Laundering": "is_laundering",
}

CANONICAL_COLUMNS = [
    "tx_id",
    "row_order",
    "ts",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "from_node",
    "to_node",
    "from_id",
    "to_id",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "amount_usd",
    "payment_format",
    "is_laundering",
    "pattern_id",
    "typology",
]

LABEL_COLUMNS = frozenset({"is_laundering", "pattern_id", "typology"})

ASOF_FEATURE_COLUMNS = [
    "log_amount_usd",
    "same_bank",
    "hour",
    "seconds_since_sender_prev",
    "seconds_since_receiver_prev_in",
    "seconds_since_sender_in",
    "sender_out_count_1h",
    "sender_out_count_24h",
    "sender_unique_out_1h",
    "receiver_in_count_1h",
    "receiver_in_count_24h",
    "receiver_unique_in_1h",
    "sender_amount_cv_1h",
    "amount_over_sender_median",
    "amount_over_sender_last_in",
    "sender_passthrough_24h",
    "cycle_flag",
]
