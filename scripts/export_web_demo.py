"""Copy aggregate public-data results into web/ for the cloud site.

Does not copy expression matrices, sample metadata, or per-sample predictions.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"

COHORTS = {
    "liver": {
        "results": ROOT / "results" / "liver_transplant",
        "title": "Liver transplant rejection",
        "accession": "GSE277334",
        "endpoint": "TCMR or NKRL versus no rejection (NR). Injury archetypes are excluded.",
        "note": (
            "INTERLIVER liver-transplant biopsies. The labels are molecular archetypes "
            "assigned from expression in the source study, so the AUC recovers that label. "
            "The public matrix has no Banff grade, patient id, or clinical labs."
        ),
    },
    "smoke": {
        "results": ROOT / "results" / "smoke_gse89632",
        "title": "NASH versus simple steatosis",
        "accession": "GSE89632",
        "endpoint": "NASH versus simple steatosis. Healthy controls are excluded.",
        "note": (
            "Sixty-three liver biopsies with expression plus ALT, AST, ALP, HbA1c, lipids, "
            "and BMI in the series matrix. The elastic-net model uses expression only. "
            "The multimodal model also uses the labs."
        ),
    },
}

FIGURES = ("qc_library.png", "qc_pca.png", "volcano.png", "heatmap.png", "roc.png", "shap.png")


def _records(frame: pd.DataFrame, columns: list[str], limit: int) -> list[dict]:
    present = [column for column in columns if column in frame.columns]
    rows = []
    for record in frame.loc[:, present].head(limit).to_dict(orient="records"):
        clean = {}
        for key, value in record.items():
            if pd.isna(value):
                continue
            if hasattr(value, "item"):
                value = value.item()
            clean[key] = value
        rows.append(clean)
    return rows


def export_one(cohort_id: str, spec: dict) -> None:
    source = spec["results"]
    evaluation = json.loads((source / "evaluation.json").read_text())
    qc = json.loads((source / "qc.json").read_text())
    biomarkers = pd.read_csv(source / "biomarkers.csv")
    biomarkers = biomarkers.loc[biomarkers["fdr"].fillna(1) < 0.05].copy()
    biomarkers["_abs_coef"] = biomarkers["mean_coefficient"].abs()
    biomarkers = biomarkers.sort_values(["stability_frequency", "_abs_coef"], ascending=False)
    gsea = pd.read_csv(source / "pathways_gsea.csv")
    if "FDR q-val" in gsea.columns:
        gsea = gsea.sort_values("FDR q-val")
    static = WEB / "static" / cohort_id
    static.mkdir(parents=True, exist_ok=True)
    figures = []
    for name in FIGURES:
        src = source / "figures" / name
        if src.exists():
            shutil.copyfile(src, static / name)
            figures.append(name)
    payload = {
        "id": cohort_id,
        "title": spec["title"],
        "accession": spec["accession"],
        "endpoint": spec["endpoint"],
        "note": spec["note"],
        "qc": {
            "n_samples": qc.get("n_samples"),
            "n_genes": qc.get("n_genes"),
            "n_labeled_positive": qc.get("n_labeled_positive"),
            "n_labeled_negative": qc.get("n_labeled_negative"),
            "n_unlabeled": qc.get("n_unlabeled"),
            "n_outliers": qc.get("n_outliers"),
            "normalisation": qc.get("normalisation"),
            "batch_correction": qc.get("batch_correction"),
            "labs": qc.get("labs") or [],
        },
        "metrics": evaluation.get("oof") or {},
        "biomarkers": _records(
            biomarkers,
            ["rank", "gene", "stability_frequency", "mean_coefficient", "log2_fold_change", "fdr", "mean_abs_shap"],
            12,
        ),
        "pathways": _records(gsea, ["library", "Term", "NES", "FDR q-val"], 8),
        "figures": figures,
    }
    dest = WEB / "demo" / f"{cohort_id}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {dest} ({len(payload['biomarkers'])} genes, {len(figures)} figures)")


def main() -> None:
    for cohort_id, spec in COHORTS.items():
        export_one(cohort_id, spec)


if __name__ == "__main__":
    main()
