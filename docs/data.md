# Data

MuleSight trains on synthetic transactions only. It does not accept account files from a real institution.

## IBM AMLworld

The benchmark is the IBM synthetic AML dataset described in Altman et al., "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models" (NeurIPS 2023, arXiv:2306.16424).

- Download: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- License: Community Data License Agreement — Sharing, Version 1.0. The code in this repo is Apache-2.0 and does not include those files.
- Use `HI-Small` while developing and `HI-Medium` for the final table. Each release has a `*_Trans.csv` and a `*_Patterns.txt`.
- Transaction columns: Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency, Amount Paid, Payment Currency, Payment Format, Is Laundering.
- Pattern blocks look like `BEGIN LAUNDERING ATTEMPT - FAN-OUT` followed by the same 11 CSV fields and `END LAUNDERING ATTEMPT`.

```bash
mulesight ingest \
  --csv data/raw/ibm/HI-Small_Trans.csv \
  --patterns data/raw/ibm/HI-Small_Patterns.txt \
  --out data/parquet/hi-small
mulesight split --parquet data/parquet/hi-small/transactions.parquet --out data/splits/hi-small
```

`data/raw/` is gitignored. Do not commit the IBM files.

## Dev world

`make data` builds a few hundred synthetic rows in that same file shape, with payroll and merchant hard negatives and four planted patterns. Split stats for seed 0 are written to `docs/week1-split-stats.md`. Those numbers are a check that the cut behaves. They are not a model result.

## What week 1 checks

- Schema and label domain.
- Unique transaction ids, causal order, non-negative USD amounts.
- Every pattern member either matches one transaction or is counted as unmatched.
- No pattern occupies two splits.
- As-of features and one-hop neighbors cannot see a future row, including a row with the same timestamp and a later file order.
