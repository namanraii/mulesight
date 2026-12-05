# Model card

MuleSight scores synthetic transactions for laundering-ring membership.
A flagged account is a queue item for a person, not a finding.

## Intended use

Research and demonstration on synthetic payment graphs.
The system is not a compliance product and is not fit for a bank, a SAR filing,
or any decision about a real customer.

## Data

The numbers below are from the built-in corpus (`simulate_corpus`), not IBM AMLworld.
IBM files are supported by the ingester and were not scored in this run.
No protected-class attributes are used. Features are amount, clock time, whether
the two accounts share a bank, recent degree and pass-through statistics, and a
time-constrained neighborhood. A feature at time t uses only earlier events.

- Transactions: 1666
- Illicit edges: 112
- Seed: 0

## Metrics on the temporal test split

- Rules minority F1 0.286, PR-AUC 0.173
- LightGBM minority F1 0.000, PR-AUC 0.186
- Temporal GNN minority F1 0.800, PR-AUC 0.837
- Stack minority F1 0.727, PR-AUC 0.888
- Ring recovery at account Jaccard 0.5: 1.000

Thresholds were chosen on validation to maximize minority-class F1.
This is one seed. LightGBM's minority F1 is 0 at its validation threshold:
its highest scores on the test split are benign bursts, which is visible in
precision at K. The GNN's PR-AUC on this corpus is 0.837.

## Failure modes

Payroll fan-outs and merchant fan-ins are legitimate and can look like mule patterns.
The scripted demo includes a payroll burst for that reason.
Synthetic rings are cleaner than real ones. Evasion, deeper layering, and a real
illicit ratio were not measured here. False positives would waste investigator time
and, if someone skipped review, could harm the account holder.

## Out of scope

Real bank data, KYC, sanctions screening, SAR filing, and the optional external
language-model case writer. The narrative in the console is a template checked
against the ring's own account ids.
