"""Lightweight paid-cohort analysis for the web tier (no PyTorch required)."""

from __future__ import annotations

import html
import json
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from bioumbrella import DISCLAIMER
from bioumbrella.customer_store import job_dir, read_status, write_status

_lock = threading.Lock()


def _read_table(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, sep=sep)


def _load_inputs(job_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    directory = job_dir(job_id)
    matrix_path = directory / "matrix.csv"
    meta_path = directory / "metadata.csv"
    if not matrix_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("matrix.csv and metadata.csv are required")
    matrix = _read_table(matrix_path)
    metadata = _read_table(meta_path)
    if matrix.columns[0].lower() in {"gene", "gene_id", "symbol", "id"}:
        matrix = matrix.set_index(matrix.columns[0])
    # Genes as rows, samples as columns → transpose to samples x genes
    expression = matrix.T
    expression.index = expression.index.astype(str)
    expression = expression.apply(pd.to_numeric, errors="coerce")
    metadata["sample_id"] = metadata["sample_id"].astype(str)
    metadata = metadata.loc[~metadata["sample_id"].str.startswith("EXAMPLE")].copy()
    metadata = metadata.set_index("sample_id")
    shared = expression.index.intersection(metadata.index)
    if len(shared) < 8:
        raise ValueError("Need at least 8 overlapping sample ids between matrix and metadata")
    expression = expression.loc[shared]
    metadata = metadata.loc[shared]
    return expression, metadata


def _labels_from_metadata(metadata: pd.DataFrame) -> np.ndarray:
    if "rejection" not in metadata.columns:
        raise ValueError("metadata must include a rejection column (yes/no)")
    raw = metadata["rejection"].astype(str).str.strip().str.lower()
    positive = raw.isin({"yes", "1", "true", "tcmr", "nkrl"})
    negative = raw.isin({"no", "0", "false", "nr"})
    keep = positive | negative
    if keep.sum() < 8:
        raise ValueError("Need at least 8 labeled rejection yes/no samples")
    y = positive.loc[keep].astype(int).to_numpy()
    return keep.to_numpy(), y


def run_analysis(job_id: str) -> dict:
    status = read_status(job_id)
    if status.get("status") not in {"uploaded", "paid", "running", "finished", "failed"}:
        raise RuntimeError("Job is not ready for analysis")
    if not status.get("has_matrix") or not status.get("has_metadata"):
        raise RuntimeError("Upload matrix and metadata first")

    write_status(job_id, {**status, "status": "running", "analysis": "running"})
    try:
        expression, metadata = _load_inputs(job_id)
        keep_mask, y = _labels_from_metadata(metadata)
        expression = expression.loc[keep_mask]
        # Variance filter
        variances = expression.var(axis=0).replace(0, np.nan)
        top = variances.nlargest(min(500, expression.shape[1])).index
        x = expression.loc[:, top].fillna(expression.loc[:, top].median())
        import inspect

        logit_params = inspect.signature(LogisticRegression.__init__).parameters
        logit_kwargs = dict(
            solver="saga",
            l1_ratio=0.7,
            max_iter=2000,
            class_weight="balanced",
            random_state=7,
            tol=1e-3,
        )
        if "alpha" in logit_params:
            logit_kwargs["alpha"] = 0.2
        else:
            logit_kwargs["penalty"] = "elasticnet"
            logit_kwargs["C"] = 1.0
        pipe = Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(**logit_kwargs)),
            ]
        )
        # Out-of-fold AUC when possible
        oof = np.full(len(y), np.nan)
        n_splits = int(min(5, np.bincount(y).min(), len(y) // 2))
        if n_splits >= 2:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=7)
            for train_idx, test_idx in splitter.split(x, y):
                model = Pipeline(pipe.steps)
                model.fit(x.iloc[train_idx], y[train_idx])
                oof[test_idx] = model.predict_proba(x.iloc[test_idx])[:, 1]
            finite = np.isfinite(oof)
            auc = float(roc_auc_score(y[finite], oof[finite])) if finite.sum() > 3 else None
        else:
            auc = None
        pipe.fit(x, y)

        models_dir = job_dir(job_id) / "models"
        results_dir = job_dir(job_id) / "results"
        models_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, models_dir / "elastic_net.joblib")

        coef = pipe.named_steps["clf"].coef_.ravel()
        biomarkers = (
            pd.DataFrame({"gene": list(x.columns), "coefficient": coef})
            .assign(abs_coef=lambda frame: frame["coefficient"].abs())
            .sort_values("abs_coef", ascending=False)
            .drop(columns=["abs_coef"])
        )
        biomarkers.to_csv(results_dir / "biomarkers.csv", index=False)
        evaluation = {
            "oof": {"elastic_net": {"auc": auc, "n": int(len(y))}},
            "n_genes_used": int(x.shape[1]),
            "n_samples": int(len(y)),
            "research_use_only": True,
        }
        (results_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")

        top_rows = biomarkers.head(12).to_dict(orient="records")
        row_bits = []
        for row in top_rows:
            coef = f"{float(row['coefficient']):.4f}"
            row_bits.append(
                "<tr><td>{gene}</td><td>{coef}</td></tr>".format(
                    gene=html.escape(str(row["gene"])),
                    coef=html.escape(coef),
                )
            )
        rows_html = "".join(row_bits)
        report = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Bio Umbrella customer report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;line-height:1.45}}
.banner{{border:1px solid #8d3b32;background:#f8e6e1;padding:0.8rem 1rem}}</style></head>
<body>
<p class="banner">{html.escape(DISCLAIMER)}</p>
<h1>Customer cohort report</h1>
<p>Job <code>{html.escape(job_id)}</code>. Elastic-net OOF AUC: <strong>{html.escape(str(auc))}</strong>
on {len(y)} labeled samples × {x.shape[1]} genes.</p>
<table><thead><tr><th>Gene</th><th>Coefficient</th></tr></thead><tbody>{rows_html}</tbody></table>
<p class="banner">{html.escape(DISCLAIMER)}</p>
</body></html>
"""
        (results_dir / "report.html").write_text(report)

        status = read_status(job_id)
        status.update(
            {
                "status": "finished",
                "analysis": "finished",
                "auc": auc,
                "n_samples": int(len(y)),
                "n_genes": int(x.shape[1]),
            }
        )
        return write_status(job_id, status)
    except Exception as exc:
        status = read_status(job_id)
        status.update({"status": "failed", "analysis": "failed", "error": str(exc)})
        write_status(job_id, status)
        raise


def start_analysis_async(job_id: str) -> None:
    def _run() -> None:
        with _lock:
            try:
                run_analysis(job_id)
            except Exception:
                return

    threading.Thread(target=_run, daemon=True).start()
