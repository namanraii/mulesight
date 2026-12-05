"""Fixed currency table. Rates are research constants, not market data.

They exist so every machine converts the same IBM row to the same USD amount.
The date label matches the AMLworld Small window, not a claim of that day's close.
"""

from __future__ import annotations

# USD per 1 unit of the named currency, chosen as round September 2022 magnitudes.
USD_PER_UNIT: dict[str, float] = {
    "us dollar": 1.0,
    "euro": 1.0,
    "uk pound": 1.15,
    "swiss franc": 1.02,
    "canadian dollar": 0.75,
    "australian dollar": 0.68,
    "yuan": 0.14,
    "yen": 0.007,
    "ruble": 0.016,
    "mexican peso": 0.05,
    "brazil real": 0.19,
    "brazilian real": 0.19,
    "indian rupee": 0.0125,
    "rupee": 0.0125,
    "saudi riyal": 0.27,
    "shekel": 0.29,
    "bitcoin": 20_000.0,
}


class UnknownCurrencyError(ValueError):
    pass


def canonical_currency(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def usd_rate(currency: str) -> float:
    key = canonical_currency(currency)
    try:
        return USD_PER_UNIT[key]
    except KeyError as exc:
        raise UnknownCurrencyError(f"No fixed USD rate for currency {currency!r}") from exc


def to_usd(amount: float, currency: str) -> float:
    return float(amount) * usd_rate(currency)
