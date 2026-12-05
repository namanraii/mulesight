# ADR 0001: Week-1 data contract and temporal splits

## Status

Accepted, 21 Nov 2026.

## Context

MuleSight has to show that a later model beat a baseline without seeing the future. The IBM AMLworld files are the benchmark. They are large, behind a Kaggle login, and licensed separately from this code. Week 1 still has to prove the split and the as-of rule.

## Decision

- Code in this repo is Apache-2.0. IBM transaction files are not redistributed. Their license is CDLA-Sharing-1.0. Download them from the Kaggle dataset `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` and pass the paths to `mulesight ingest`.
- Until those files are on disk, `mulesight simulate` writes a small IBM-shaped world: benign transfers, payroll and merchant hard negatives, and planted rings with a pattern file. Benchmarks will not be quoted from this world.
- Amounts convert to USD through a fixed rate table in `mulesight.core.fx`. The table is a research constant so two machines agree. It is not a market feed.
- Bank ids are compared with leading zeros stripped. The pattern file zero-pads them and the transaction CSV does not.
- Causal order is `(timestamp, source row order)`. An event is visible only when it is strictly earlier in that order. Same-minute rows keep the file order as the tie break.
- The 60/20/20 cut is taken on that order. Each laundering pattern is then moved, as a whole, onto the split of its earliest member. A ring cannot train on its own later hops.
- Labels (`is_laundering`, `pattern_id`, `typology`) are stored on the transaction table and are not columns of the feature frame. The feature function does not read them.
- Neighbor lookup for a target edge returns incident edges strictly before that edge. A test inserts a future transfer and checks that neither features nor neighbors change.

## Consequences

- Egressy et al. (AAAI 2024) split AMLworld by timestamp alone. Our pattern-start rule is stricter. A reproduction of their minority-class F1 has to be run on their protocol. The number from that paper is recorded in `docs/reference-baseline.md` and is not a target under this split.
- Integer node ids are assigned from sorted `bank|account` keys inside one extract. They are not stable across datasets.
- The as-of feature set in week 1 is the slice the leakage tests need. Degree windows beyond 1 hour, motifs, and the model features from the PRD arrive with the week-2 baseline.
- Schema checks are explicit Python, in the style of a Pandera contract, without a Pandera dependency.

## Confirmation

`tests/test_leakage.py` injects a future event and a same-timestamp later row. `tests/test_splits.py` puts one pattern across the train/test cut and expects both hops in train.
