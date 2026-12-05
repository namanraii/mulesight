# Evaluation

Synthetic corpus only. Thresholds were chosen on the validation split.
The IBM AMLworld files were not scored in this run, so these numbers are not
the Multi-GNN reproduction and do not transfer to a bank.

- Transactions: 1666
- Illicit edges: 112
- Seed: 0

| Model | Test PR-AUC | Test minority F1 | Threshold |
| --- | ---: | ---: | ---: |
| rules | 0.173 | 0.286 | 0.333 |
| lightgbm | 0.186 | 0.000 | 0.165 |
| gnn | 0.837 | 0.800 | 0.467 |
| stack | 0.888 | 0.727 | 0.261 |

## Precision and recall at K on the test split

| Model | K | Precision | Recall |
| --- | ---: | ---: | ---: |
| rules | 25 | 0.360 | 0.562 |
| rules | 50 | 0.240 | 0.750 |
| rules | 100 | 0.130 | 0.812 |
| lightgbm | 25 | 0.000 | 0.000 |
| lightgbm | 50 | 0.220 | 0.688 |
| lightgbm | 100 | 0.160 | 1.000 |
| gnn | 25 | 0.640 | 1.000 |
| gnn | 50 | 0.320 | 1.000 |
| gnn | 100 | 0.160 | 1.000 |
| stack | 25 | 0.520 | 0.812 |
| stack | 50 | 0.320 | 1.000 |
| stack | 100 | 0.160 | 1.000 |

## GNN ablations (one adaptation removed)

| Variant | Test PR-AUC | Test minority F1 |
| --- | ---: | ---: |
| no_reverse | 0.567 | 0.800 |
| no_ego | 0.721 | 0.780 |
| no_ports | 0.792 | 0.780 |

## Ring recovery on the test split

- Reported rings: 6
- Ground-truth patterns in test: 4
- Recovery at Jaccard 0.5: 1.000
- Precision at Jaccard 0.5: 0.667
- Recovery at Jaccard 0.8: 1.000

Account-set Jaccard. A pattern counts as recovered when some reported ring
overlaps its accounts at the threshold.
