"""Edge and ring metrics. Thresholds are chosen by the caller on validation rows."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def minority_f1(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    predicted = (y_score >= threshold).astype(int)
    if predicted.sum() == 0 or np.asarray(y_true).sum() == 0:
        return 0.0
    return float(f1_score(y_true, predicted, pos_label=1, zero_division=0))


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    labels = np.asarray(y_true).astype(int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float("nan")
    return float(average_precision_score(labels, y_score))


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Pick a threshold on this set. Call it with validation scores, never test."""
    labels = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    if len(scores) == 0 or labels.sum() == 0:
        return 0.5, 0.0
    candidates = np.unique(np.round(scores, 4))
    best_threshold = float(candidates[0])
    best_score = -1.0
    for threshold in candidates:
        value = minority_f1(labels, scores, float(threshold))
        if value > best_score:
            best_score = value
            best_threshold = float(threshold)
    return best_threshold, best_score


def precision_recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> dict[str, float]:
    labels = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    if len(labels) == 0 or k <= 0:
        return {"k": float(k), "precision": 0.0, "recall": 0.0}
    take = min(k, len(labels))
    order = np.argsort(-scores)[:take]
    hits = int(labels[order].sum())
    positives = int(labels.sum())
    return {
        "k": float(take),
        "precision": hits / take,
        "recall": 0.0 if positives == 0 else hits / positives,
    }


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def ring_recovery(
    ground_truth: list[set[str]],
    predicted: list[set[str]],
    threshold: float,
) -> dict[str, float]:
    """Share of ground-truth rings matched, and share of predictions that match one."""
    if not ground_truth:
        return {"recall": float("nan"), "precision": float("nan"), "matched": 0.0}
    matched_gt = 0
    for truth in ground_truth:
        if any(jaccard(truth, guess) >= threshold for guess in predicted):
            matched_gt += 1
    matched_pred = 0
    for guess in predicted:
        if any(jaccard(truth, guess) >= threshold for truth in ground_truth):
            matched_pred += 1
    precision = matched_pred / len(predicted) if predicted else 0.0
    return {
        "recall": matched_gt / len(ground_truth),
        "precision": precision,
        "matched": float(matched_gt),
    }
