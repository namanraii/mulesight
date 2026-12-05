"""LightGBM edge baseline on the same as-of features the rules see."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping

from mulesight.core.schema import ASOF_FEATURE_COLUMNS


def feature_matrix(features: pd.DataFrame) -> np.ndarray:
    work = features.loc[:, ASOF_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return work.fillna(0.0).to_numpy(dtype=np.float64)


def train_lightgbm(
    matrix: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    seed: int,
) -> tuple[LGBMClassifier, np.ndarray]:
    positives = max(float(labels[train_mask].sum()), 1.0)
    negatives = float(train_mask.sum()) - positives
    model = LGBMClassifier(
        n_estimators=120,
        learning_rate=0.08,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=max(negatives, 1.0) / positives,
        random_state=seed,
        verbose=-1,
    )
    model.fit(
        matrix[train_mask],
        labels[train_mask],
        eval_X=matrix[val_mask],
        eval_y=labels[val_mask],
        callbacks=[early_stopping(15, verbose=False)],
    )
    scores = model.predict_proba(matrix)[:, 1]
    return model, scores
