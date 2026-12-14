"""AUC with a patient-level bootstrap confidence interval, plus external validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def bootstrap_auc(
    labels: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 400,
    seed: int = 7,
) -> dict:
    """Cluster bootstrap over patients so repeated biopsies are not treated as independent."""
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    groups = np.asarray(groups).astype(str)
    finite = np.isfinite(probabilities)
    labels, probabilities, groups = labels[finite], probabilities[finite], groups[finite]
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return {"auc": None, "ci_low": None, "ci_high": None, "n": int(len(labels)), "n_boot": 0}
    point = float(roc_auc_score(labels, probabilities))
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    scores: list[float] = []
    for _ in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        parts_y = [labels[groups == group] for group in drawn]
        parts_p = [probabilities[groups == group] for group in drawn]
        resampled_y = np.concatenate(parts_y)
        resampled_p = np.concatenate(parts_p)
        if len(np.unique(resampled_y)) < 2:
            continue
        scores.append(float(roc_auc_score(resampled_y, resampled_p)))
    if not scores:
        return {"auc": point, "ci_low": None, "ci_high": None, "n": int(len(labels)), "n_boot": 0}
    return {
        "auc": point,
        "ci_low": float(np.percentile(scores, 2.5)),
        "ci_high": float(np.percentile(scores, 97.5)),
        "n": int(len(labels)),
        "n_boot": int(len(scores)),
    }


def evaluate_oof(oof: pd.DataFrame, n_boot: int, seed: int) -> dict[str, dict]:
    metrics = {}
    for column in oof.columns:
        if not column.startswith("p_"):
            continue
        name = column[2:]
        metrics[name] = bootstrap_auc(
            oof["label"].to_numpy(),
            oof[column].to_numpy(),
            oof["patient_id"].to_numpy(),
            n_boot=n_boot,
            seed=seed,
        )
    return metrics
