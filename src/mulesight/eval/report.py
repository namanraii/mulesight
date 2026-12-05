"""Markdown split report. This is the week-1 record of how the cut behaves."""

from __future__ import annotations


def render_split_report(summary: dict[str, object]) -> str:
    counts = summary["counts"]
    illicit = summary["illicit"]
    patterns = summary["patterns_by_first_transaction"]
    boundaries = summary["boundaries"]
    n = int(summary["n_transactions"])
    lines = [
        "# Week 1 split stats",
        "",
        "Dev world from `mulesight simulate --seed 0`. This is not the IBM benchmark.",
        "",
        f"- Transactions: {n}",
        f"- Data hash: `{summary['data_hash']}`",
        f"- Validation boundary: `{boundaries['val_ts']}` at `{boundaries['val_tx_id']}`",
        f"- Test boundary: `{boundaries['test_ts']}` at `{boundaries['test_tx_id']}`",
        "- Rows moved onto their pattern's first-transaction split: "
        f"{summary['rows_moved_onto_pattern_split']}",
        f"- Illicit rows with no pattern id: {summary['illicit_rows_without_pattern']}",
        f"- Patterns that straddle a split: {summary['straddling_patterns']}",
        "",
        "| Split | Transactions | Share | Illicit rows | Illicit ratio | Patterns |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("train", "val", "test"):
        count = int(counts[name])
        share = count / n if n else 0.0
        info = illicit[name]
        lines.append(
            f"| {name} | {count} | {share:.1%} | {info['count']} | {info['ratio']:.4f} | {patterns[name]} |"
        )
    lines.extend(
        [
            "",
            "A pattern is dated by its earliest transaction. Later hops stay in that split,",
            "so a ring that starts in train cannot leave its tail in test.",
            "Rows counted as moved are those tails: their own timestamp would have fallen later.",
            "",
            "Hard negatives (payroll fan-out, merchant fan-in) are unlabeled and follow the time cut.",
            "",
        ]
    )
    return "\n".join(lines)
