# Week 1 split stats

Dev world from `mulesight simulate --seed 0`. This is not the IBM benchmark.

- Transactions: 827
- Data hash: `a2a5947022e83ffaa1578d885f493ce24a67dbd5a31dee1a36bfd9c8a81ace59`
- Validation boundary: `2022-09-06T23:24:00` at `tx-00000567`
- Test boundary: `2022-09-09T00:00:00` at `tx-00000808`
- Rows moved onto their pattern's first-transaction split: 2
- Illicit rows with no pattern id: 0
- Patterns that straddle a split: 0

| Split | Transactions | Share | Illicit rows | Illicit ratio | Patterns |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 498 | 60.2% | 9 | 0.0181 | 2 |
| val | 165 | 20.0% | 3 | 0.0182 | 1 |
| test | 164 | 19.8% | 4 | 0.0244 | 1 |

A pattern is dated by its earliest transaction. Later hops stay in that split,
so a ring that starts in train cannot leave its tail in test.
Rows counted as moved are those tails: their own timestamp would have fallen later.

Hard negatives (payroll fan-out, merchant fan-in) are unlabeled and follow the time cut.
