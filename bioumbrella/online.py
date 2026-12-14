"""Customer-scoped online scoring and incremental learning."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bioumbrella.customer_store import job_dir, read_status, write_status


def _feature_names(model) -> list[str] | None:
    if hasattr(model, "feature_names_in_"):
        return [str(name) for name in model.feature_names_in_]
    if isinstance(model, Pipeline):
        for step in model.named_steps.values():
            if hasattr(step, "feature_names_in_"):
                return [str(name) for name in step.feature_names_in_]
    return None


def _load_batch_model(job_id: str):
    path = job_dir(job_id) / "models" / "elastic_net.joblib"
    if not path.is_file():
        raise FileNotFoundError("elastic_net.joblib missing; run analysis first")
    return joblib.load(path)


def _online_model_path(job_id: str) -> Path:
    return job_dir(job_id) / "models" / "online_sgd.joblib"


def _align_matrix(frame: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} required genes (e.g. {missing[:5]})")
    aligned = frame.loc[:, feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return aligned.astype(float)


def score(job_id: str, expression: pd.DataFrame) -> dict[str, Any]:
    """Score samples x genes using the paid batch model, preferring online SGD if present."""
    read_status(job_id)
    online_path = _online_model_path(job_id)
    if online_path.is_file():
        artifact = joblib.load(online_path)
        model = artifact["model"]
        feature_names = artifact["feature_names"]
        source = "online_sgd"
    else:
        model = _load_batch_model(job_id)
        feature_names = _feature_names(model)
        if not feature_names:
            raise ValueError("Batch model has no feature_names_in_; cannot align genes")
        source = "elastic_net"
    matrix = _align_matrix(expression, feature_names)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(matrix)[:, 1]
    else:
        decision = model.decision_function(matrix)
        proba = 1.0 / (1.0 + np.exp(-decision))
    return {
        "job_id": job_id,
        "model": source,
        "n_samples": int(len(matrix)),
        "n_genes": int(matrix.shape[1]),
        "probabilities": [float(value) for value in proba],
        "research_use_only": True,
    }


def learn(job_id: str, expression: pd.DataFrame, labels: np.ndarray) -> dict[str, Any]:
    """Incremental logistic updates with SGDClassifier.partial_fit."""
    read_status(job_id)
    labels = np.asarray(labels).astype(int)
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError("Labels must be 0/1")
    if len(labels) != len(expression):
        raise ValueError("Label count must match sample rows")

    online_path = _online_model_path(job_id)
    if online_path.is_file():
        artifact = joblib.load(online_path)
        model: SGDClassifier = artifact["model"]
        feature_names = artifact["feature_names"]
        n_updates = int(artifact.get("n_updates", 0))
    else:
        batch = _load_batch_model(job_id)
        feature_names = _feature_names(batch)
        if not feature_names:
            raise ValueError("Batch model has no feature names")
        model = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, random_state=7)
        # Cold start: one partial_fit to set classes, then continue.
        seed = _align_matrix(expression.iloc[:1], feature_names)
        model.partial_fit(seed, labels[:1], classes=np.array([0, 1]))
        n_updates = 0

    matrix = _align_matrix(expression, feature_names)
    model.partial_fit(matrix, labels, classes=np.array([0, 1]))
    n_updates += 1
    artifact = {
        "model": model,
        "feature_names": feature_names,
        "n_updates": n_updates,
        "updated_at": time.time(),
    }
    online_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, online_path)
    log_path = job_dir(job_id) / "models" / "online_log.jsonl"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"t": time.time(), "n_samples": int(len(labels)), "n_updates": n_updates}) + "\n"
        )
    status = read_status(job_id)
    status["online_updates"] = n_updates
    write_status(job_id, status)
    return {
        "job_id": job_id,
        "n_updates": n_updates,
        "n_samples": int(len(labels)),
        "research_use_only": True,
    }
