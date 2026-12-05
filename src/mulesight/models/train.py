"""Fit rules, LightGBM, the temporal GNN, and a validation-only stack.

Test rows are scored after thresholds are frozen. They are not used to pick
thresholds, stop training, or fit the stack.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from mulesight.core.asof import asof_edge_features
from mulesight.core.ingest import ingest_frame
from mulesight.core.splits import assign_splits
from mulesight.eval.metrics import (
    best_f1_threshold,
    minority_f1,
    pr_auc,
    precision_recall_at_k,
    ring_recovery,
)
from mulesight.models.boost import feature_matrix, train_lightgbm
from mulesight.models.gnn import GNNConfig, fit_gnn
from mulesight.models.rules import rule_frame
from mulesight.models.sample import sample_neighborhoods
from mulesight.rings.assemble import assemble_rings
from mulesight.sim.corpus import simulate_corpus


def _mask(split: pd.Series, name: str) -> np.ndarray:
    return (split.to_numpy() == name)


def _edge_block(
    name: str,
    labels: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
    threshold: float,
) -> dict:
    y = labels[mask]
    s = scores[mask]
    block: dict[str, object] = {
        "pr_auc": pr_auc(y, s),
        "minority_f1": minority_f1(y, s, threshold),
        "threshold": threshold,
        "positives": int(y.sum()),
        "rows": int(mask.sum()),
    }
    for k in (25, 50, 100):
        block[f"at_{k}"] = precision_recall_at_k(y, s, k)
    block["name"] = name
    return block


def _fit_stack(val_scores: np.ndarray, val_labels: np.ndarray) -> LogisticRegression | None:
    if val_labels.sum() == 0 or val_labels.sum() == len(val_labels):
        return None
    model = LogisticRegression(max_iter=200)
    model.fit(val_scores, val_labels)
    return model


def _apply_stack(model: LogisticRegression | None, scores: np.ndarray) -> np.ndarray:
    if model is None:
        return scores.mean(axis=1)
    return model.predict_proba(scores)[:, 1]


def run_training(
    out_dir: Path,
    seed: int = 0,
    n_background: int = 1200,
    rings_per_type: int = 3,
    epochs: int = 4,
    ablations: bool = True,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, patterns = simulate_corpus(
        n_background=n_background,
        rings_per_type=rings_per_type,
        seed=seed,
    )
    frame = ingest_frame(raw, patterns).frame
    assigned, _boundaries = assign_splits(frame)
    features = asof_edge_features(assigned)
    merged = assigned.merge(features, on="tx_id", how="left")
    labels = merged["is_laundering"].to_numpy().astype(int)
    train_mask = _mask(merged["split"], "train")
    val_mask = _mask(merged["split"], "val")
    test_mask = _mask(merged["split"], "test")

    rules = rule_frame(features)
    # features follow causal order; merged follows the split frame. Align on tx_id.
    rules = merged[["tx_id"]].merge(rules, on="tx_id", how="left")
    rule_scores = rules["rule_score"].to_numpy(dtype=float)
    rule_threshold, _ = best_f1_threshold(labels[val_mask], rule_scores[val_mask])

    matrix = feature_matrix(features)
    # feature_matrix follows asof order, which is causal, not merged order.
    feature_order = features[["tx_id"]].copy()
    feature_order["row"] = np.arange(len(feature_order))
    aligned_rows = merged[["tx_id"]].merge(feature_order, on="tx_id", how="left")["row"].to_numpy()
    matrix = matrix[aligned_rows]
    booster, gbm_scores = train_lightgbm(matrix, labels, train_mask, val_mask, seed)
    gbm_threshold, _ = best_f1_threshold(labels[val_mask], gbm_scores[val_mask])

    graphs = sample_neighborhoods(merged)
    graph_order = {graph.tx_id: index for index, graph in enumerate(graphs)}
    graphs = [graphs[graph_order[tx_id]] for tx_id in merged["tx_id"].astype(str)]
    config = GNNConfig(epochs=epochs, seed=seed)
    gnn, gnn_scores = fit_gnn(graphs, labels, train_mask, val_mask, config)
    gnn_threshold, _ = best_f1_threshold(labels[val_mask], gnn_scores[val_mask])

    stack_inputs = np.column_stack([rule_scores, gbm_scores, gnn_scores])
    stack_model = _fit_stack(stack_inputs[val_mask], labels[val_mask])
    stack_scores = _apply_stack(stack_model, stack_inputs)
    stack_threshold, _ = best_f1_threshold(labels[val_mask], stack_scores[val_mask])

    report: dict[str, object] = {
        "seed": seed,
        "n_transactions": int(len(merged)),
        "illicit": int(labels.sum()),
        "models": {
            "rules": _edge_block("rules", labels, rule_scores, test_mask, rule_threshold),
            "lightgbm": _edge_block("lightgbm", labels, gbm_scores, test_mask, gbm_threshold),
            "gnn": _edge_block("gnn", labels, gnn_scores, test_mask, gnn_threshold),
            "stack": _edge_block("stack", labels, stack_scores, test_mask, stack_threshold),
        },
    }

    ablation_report = {}
    if ablations:
        for name, overrides in (
            ("no_reverse", {"use_reverse": False}),
            ("no_ego", {"use_ego": False}),
            ("no_ports", {"use_ports": False}),
        ):
            ab_config = GNNConfig(epochs=max(2, epochs // 2), seed=seed, **overrides)
            _model, scores = fit_gnn(graphs, labels, train_mask, val_mask, ab_config)
            threshold, _ = best_f1_threshold(labels[val_mask], scores[val_mask])
            ablation_report[name] = _edge_block(name, labels, scores, test_mask, threshold)
    report["ablations"] = ablation_report

    scored = merged.copy()
    scored["score"] = stack_scores
    test_edges = scored.loc[test_mask].copy()
    rings = assemble_rings(test_edges, threshold=stack_threshold, support=min(0.2, stack_threshold))
    truth = []
    for _pattern_id, group in test_edges.loc[test_edges["pattern_id"].notna()].groupby("pattern_id"):
        truth.append(set(group["from_node"].astype(str)) | set(group["to_node"].astype(str)))
    predicted = [ring.account_set() for ring in rings]
    report["rings"] = {
        "reported": len(rings),
        "ground_truth_in_test": len(truth),
        "jaccard_0.5": ring_recovery(truth, predicted, 0.5),
        "jaccard_0.8": ring_recovery(truth, predicted, 0.8),
    }
    report["operating_point"] = {
        "mode": "validation minority-F1",
        "stack_threshold": stack_threshold,
    }

    booster.booster_.save_model(str(out_dir / "lightgbm.txt"))
    import torch

    torch.save({"state": gnn.state_dict(), "config": config.__dict__}, out_dir / "gnn.pt")
    with (out_dir / "stack.pkl").open("wb") as handle:
        pickle.dump(
            {"model": stack_model, "threshold": stack_threshold, "rule_threshold": rule_threshold},
            handle,
        )
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=_json_default) + "\n")
    (out_dir / "evaluation.md").write_text(render_evaluation(report))
    return report


def _json_default(value: object) -> float | None:
    if isinstance(value, float) and np.isnan(value):
        return None
    raise TypeError(type(value))


def render_evaluation(report: dict[str, object]) -> str:
    lines = [
        "# Evaluation",
        "",
        "Synthetic corpus only. Thresholds were chosen on the validation split.",
        "The IBM AMLworld files were not scored in this run, so these numbers are not",
        "the Multi-GNN reproduction and do not transfer to a bank.",
        "",
        f"- Transactions: {report['n_transactions']}",
        f"- Illicit edges: {report['illicit']}",
        f"- Seed: {report['seed']}",
        "",
        "| Model | Test PR-AUC | Test minority F1 | Threshold |",
        "| --- | ---: | ---: | ---: |",
    ]
    models = report["models"]
    assert isinstance(models, dict)
    for name in ("rules", "lightgbm", "gnn", "stack"):
        block = models[name]
        assert isinstance(block, dict)
        lines.append(
            "| {name} | {auc} | {f1} | {threshold} |".format(
                name=name,
                auc=_fmt(block["pr_auc"]),
                f1=_fmt(block["minority_f1"]),
                threshold=_fmt(block["threshold"]),
            )
        )
    lines.extend(["", "## Precision and recall at K on the test split", ""])
    lines.append("| Model | K | Precision | Recall |")
    lines.append("| --- | ---: | ---: | ---: |")
    for name in ("rules", "lightgbm", "gnn", "stack"):
        block = models[name]
        assert isinstance(block, dict)
        for k in (25, 50, 100):
            point = block[f"at_{k}"]
            assert isinstance(point, dict)
            lines.append(
                f"| {name} | {int(point['k'])} | {_fmt(point['precision'])} | {_fmt(point['recall'])} |"
            )
    ablations = report.get("ablations") or {}
    if isinstance(ablations, dict) and ablations:
        lines.extend(["", "## GNN ablations (one adaptation removed)", ""])
        lines.append("| Variant | Test PR-AUC | Test minority F1 |")
        lines.append("| --- | ---: | ---: |")
        for name, block in ablations.items():
            assert isinstance(block, dict)
            lines.append(f"| {name} | {_fmt(block['pr_auc'])} | {_fmt(block['minority_f1'])} |")
    rings = report["rings"]
    assert isinstance(rings, dict)
    lines.extend(
        [
            "",
            "## Ring recovery on the test split",
            "",
            f"- Reported rings: {rings['reported']}",
            f"- Ground-truth patterns in test: {rings['ground_truth_in_test']}",
            f"- Recovery at Jaccard 0.5: {_fmt(rings['jaccard_0.5']['recall'])}",
            f"- Precision at Jaccard 0.5: {_fmt(rings['jaccard_0.5']['precision'])}",
            f"- Recovery at Jaccard 0.8: {_fmt(rings['jaccard_0.8']['recall'])}",
            "",
            "Account-set Jaccard. A pattern counts as recovered when some reported ring",
            "overlaps its accounts at the threshold.",
            "",
        ]
    )
    return "\n".join(lines)


def render_model_card(report: dict[str, object]) -> str:
    models = report["models"]
    assert isinstance(models, dict)
    stack = models["stack"]
    light = models["lightgbm"]
    gnn = models["gnn"]
    rules = models["rules"]
    assert isinstance(stack, dict)
    assert isinstance(light, dict) and isinstance(gnn, dict) and isinstance(rules, dict)
    rings = report["rings"]
    assert isinstance(rings, dict)
    return "\n".join(
        [
            "# Model card",
            "",
            "MuleSight scores synthetic transactions for laundering-ring membership.",
            "A flagged account is a queue item for a person, not a finding.",
            "",
            "## Intended use",
            "",
            "Research and demonstration on synthetic payment graphs.",
            "The system is not a compliance product and is not fit for a bank, a SAR filing,",
            "or any decision about a real customer.",
            "",
            "## Data",
            "",
            "The numbers below are from the built-in corpus (`simulate_corpus`), not IBM AMLworld.",
            "IBM files are supported by the ingester and were not scored in this run.",
            "No protected-class attributes are used. Features are amounts, time, payment format,",
            "and structure that was visible strictly before the transaction.",
            "",
            f"- Transactions: {report['n_transactions']}",
            f"- Illicit edges: {report['illicit']}",
            f"- Seed: {report['seed']}",
            "",
            "## Metrics on the temporal test split",
            "",
            f"- Rules minority F1 {_fmt(rules['minority_f1'])}, PR-AUC {_fmt(rules['pr_auc'])}",
            f"- LightGBM minority F1 {_fmt(light['minority_f1'])}, PR-AUC {_fmt(light['pr_auc'])}",
            f"- Temporal GNN minority F1 {_fmt(gnn['minority_f1'])}, PR-AUC {_fmt(gnn['pr_auc'])}",
            f"- Stack minority F1 {_fmt(stack['minority_f1'])}, PR-AUC {_fmt(stack['pr_auc'])}",
            f"- Ring recovery at account Jaccard 0.5: {_fmt(rings['jaccard_0.5']['recall'])}",
            "",
            "Thresholds were chosen on validation to maximize minority-class F1.",
            "Read the table as one seed on this corpus. A zero F1 means the validation",
            "threshold made no correct positive calls on the test split.",
            "",
            "## Failure modes",
            "",
            "Payroll fan-outs and merchant fan-ins are legitimate and can look like mule patterns.",
            "The scripted demo includes a payroll burst for that reason.",
            "Synthetic rings are cleaner than real ones. Evasion, deeper layering, and a real",
            "illicit ratio were not measured here. False positives would waste investigator time",
            "and, if someone skipped review, could harm the account holder.",
            "",
            "## Out of scope",
            "",
            "Real bank data, KYC, sanctions screening, SAR filing, and the optional external",
            "language-model case writer. The narrative in the console is a template checked",
            "against the ring's own account ids.",
            "",
        ]
    )


def _fmt(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{float(value):.3f}"
