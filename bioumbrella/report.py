"""Self-contained HTML report with QC, volcano, heatmap, ROC, and SHAP figures."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bioumbrella import DISCLAIMER


def _embed(path: Path) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,{payload}"/>'


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _table(frame: pd.DataFrame, columns: list[str], n: int = 20) -> str:
    if frame is None or frame.empty:
        return "<p>None.</p>"
    present = [column for column in columns if column in frame.columns]
    view = frame.loc[:, present].head(n)
    header = "".join(f"<th>{html.escape(column)}</th>" for column in present)
    rows = []
    for _, row in view.iterrows():
        cells = []
        for column in present:
            value = row[column]
            if isinstance(value, float):
                text = f"{value:.4g}"
            else:
                text = str(value)
            cells.append(f"<td>{html.escape(text)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<table><thead><tr>" + header + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"


def make_figures(
    expression: pd.DataFrame,
    metadata: pd.DataFrame,
    pca: pd.DataFrame,
    de: pd.DataFrame,
    oof: pd.DataFrame,
    shap: pd.DataFrame,
    figdir: Path,
) -> dict[str, Path]:
    figdir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    library = metadata["library_size"] if "library_size" in metadata.columns else expression.sum(axis=1)
    figure, axis = plt.subplots(figsize=(6.2, 3.6))
    axis.hist(np.asarray(library, dtype=float), bins=20, color="#1f6f6a")
    axis.set_xlabel("Library size (relative signal mass)")
    axis.set_ylabel("Samples")
    axis.set_title("QC: library size")
    paths["library"] = _save(figure, figdir / "qc_library.png")

    figure, axis = plt.subplots(figsize=(6.2, 4.6))
    labels = metadata.reindex(pca.index)["outcome_value"].astype(str) if "outcome_value" in metadata.columns else pd.Series("sample", index=pca.index)
    for name, group in pca.groupby(labels):
        axis.scatter(group["pc1"], group["pc2"], s=18, label=str(name), alpha=0.85)
    flagged = pca.loc[pca["outlier"]]
    if len(flagged):
        axis.scatter(flagged["pc1"], flagged["pc2"], s=64, facecolors="none", edgecolors="black", label="outlier")
    axis.set_xlabel("PC1")
    axis.set_ylabel("PC2")
    axis.set_title("QC: PCA")
    axis.legend(frameon=False, fontsize=8)
    paths["pca"] = _save(figure, figdir / "qc_pca.png")

    if de is not None and not de.empty:
        figure, axis = plt.subplots(figsize=(6.2, 4.6))
        x = de["log2_fold_change"].to_numpy(dtype=float)
        pvalues = de["fdr"].fillna(de["pvalue"]).to_numpy(dtype=float)
        y = -np.log10(np.clip(pvalues, 1e-300, 1))
        significant = (de["fdr"].fillna(1).to_numpy() < 0.05) & (np.abs(x) >= 0.5)
        axis.scatter(x[~significant], y[~significant], s=8, c="#9aa3a1", alpha=0.7)
        axis.scatter(x[significant], y[significant], s=10, c="#b84a3a", alpha=0.85)
        axis.set_xlabel("log2 fold change (positive class − negative class)")
        axis.set_ylabel("-log10 FDR")
        axis.set_title("Differential expression")
        paths["volcano"] = _save(figure, figdir / "volcano.png")

        ranked = de.dropna(subset=["log2_fold_change"]).copy()
        ranked["abs"] = ranked["log2_fold_change"].abs()
        top = ranked.sort_values("abs", ascending=False).head(25)
        genes = top["gene"].astype(str).tolist()
        genes = [gene for gene in genes if gene in expression.columns]
        if genes:
            block = expression.loc[:, genes]
            order = metadata.reindex(block.index)["label"].fillna(-1).sort_values().index
            block = block.loc[order]
            if len(block) > 80:
                step = max(1, len(block) // 80)
                block = block.iloc[::step].iloc[:80]
            z = block.sub(block.mean(axis=0)).div(block.std(axis=0).replace(0, np.nan)).fillna(0)
            figure, axis = plt.subplots(figsize=(8.2, 5.2))
            image = axis.imshow(z.to_numpy().T, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
            axis.set_yticks(range(len(genes)))
            axis.set_yticklabels(genes, fontsize=7)
            axis.set_xlabel("Samples (ordered by label, subsampled when large)")
            axis.set_title("Top genes by |log2 fold change|")
            figure.colorbar(image, ax=axis, fraction=0.03)
            paths["heatmap"] = _save(figure, figdir / "heatmap.png")

    if oof is not None and not oof.empty:
        from sklearn.metrics import roc_curve

        figure, axis = plt.subplots(figsize=(5.6, 5.2))
        axis.plot([0, 1], [0, 1], color="#bbbbbb", lw=1)
        colors = {"elastic_net": "#1f6f6a", "gradient_boosting": "#c47b2b", "multimodal": "#2f3d4c"}
        for name, color in colors.items():
            column = f"p_{name}"
            if column not in oof.columns or oof[column].isna().all():
                continue
            mask = oof[column].notna()
            if oof.loc[mask, "label"].nunique() < 2:
                continue
            fpr, tpr, _ = roc_curve(oof.loc[mask, "label"], oof.loc[mask, column])
            axis.plot(fpr, tpr, color=color, label=name.replace("_", " "))
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.set_title("Nested grouped cross-validation")
        axis.legend(frameon=False)
        paths["roc"] = _save(figure, figdir / "roc.png")

    if shap is not None and not shap.empty:
        view = shap.head(20).iloc[::-1]
        figure, axis = plt.subplots(figsize=(6.4, 5.2))
        axis.barh(view["gene"].astype(str), view["mean_abs_shap"], color="#2f3d4c")
        axis.set_xlabel("Mean |SHAP| (full-data gradient boosting model)")
        axis.set_title("SHAP")
        paths["shap"] = _save(figure, figdir / "shap.png")
    return paths


def render_report(
    path: Path,
    title: str,
    cohort_note: str,
    qc: dict,
    metrics: dict,
    biomarkers: pd.DataFrame,
    gsea: pd.DataFrame,
    ora: pd.DataFrame,
    figures: dict[str, Path],
    device: str,
) -> Path:
    metric_rows = []
    for name, values in metrics.items():
        if not isinstance(values, dict) or "auc" not in values:
            continue
        metric_rows.append(
            {
                "model": name,
                "auc": values.get("auc"),
                "ci_low": values.get("ci_low"),
                "ci_high": values.get("ci_high"),
                "n": values.get("n"),
            }
        )
    metric_frame = pd.DataFrame(metric_rows)
    sections = [
        ("Library size", figures.get("library")),
        ("PCA", figures.get("pca")),
        ("Volcano", figures.get("volcano")),
        ("Heatmap", figures.get("heatmap")),
        ("ROC", figures.get("roc")),
        ("SHAP", figures.get("shap")),
    ]
    figure_html = []
    for heading, figure in sections:
        if figure is None:
            continue
        figure_html.append(f"<h2>{html.escape(heading)}</h2>{_embed(figure)}")
    gsea_columns = ["library", "Term", "NES", "NOM p-val", "FDR q-val"]
    ora_columns = ["library", "Term", "Overlap", "P-value", "Adjusted P-value"]
    body = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
body {{ font-family: Georgia, "Iowan Old Style", serif; margin: 2rem auto; max-width: 920px; color: #1c2422; background: #f7f4ee; }}
h1, h2 {{ font-family: "Avenir Next", "Segoe UI", sans-serif; font-weight: 600; }}
.banner {{ border: 1px solid #8c3a32; background: #f8e8e4; padding: 0.8rem 1rem; }}
img {{ width: 100%; height: auto; background: white; }}
table {{ border-collapse: collapse; width: 100%; background: white; font-size: 0.92rem; }}
th, td {{ border-bottom: 1px solid #ddd; text-align: left; padding: 0.3rem 0.45rem; }}
code {{ font-family: ui-monospace, monospace; }}
</style>
</head>
<body>
<p class="banner">{html.escape(DISCLAIMER)}</p>
<h1>{html.escape(title)}</h1>
<p>{html.escape(cohort_note)}</p>
<p>Torch device for the multimodal model: <code>{html.escape(device)}</code>.
Labeled samples: {html.escape(str(qc.get("n_labeled_positive")))} positive,
{html.escape(str(qc.get("n_labeled_negative")))} negative,
{html.escape(str(qc.get("n_unlabeled")))} unlabeled or excluded.
Outliers flagged: {html.escape(str(qc.get("n_outliers")))}.
Normalisation: {html.escape(str(qc.get("normalisation")))}.
Batch correction: {html.escape(str(qc.get("batch_correction")))}.</p>
<h2>Discrimination</h2>
{_table(metric_frame, ["model", "auc", "ci_low", "ci_high", "n"])}
<p>AUC is the out-of-fold estimate from grouped nested cross-validation.
The interval is a patient-level bootstrap of those predictions.
SHAP and the stability ranking describe a model refit on the full labeled cohort.</p>
<h2>Ranked biomarkers</h2>
{_table(biomarkers, ["rank", "gene", "stability_frequency", "mean_coefficient", "coefficient", "log2_fold_change", "fdr", "mean_abs_shap"], 25)}
{''.join(figure_html)}
<h2>Gene sets</h2>
<h3>Preranked GSEA</h3>
{_table(gsea, gsea_columns, 15)}
<h3>Over-representation</h3>
{_table(ora, ora_columns, 15)}
<p class="banner">{html.escape(DISCLAIMER)}</p>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path
