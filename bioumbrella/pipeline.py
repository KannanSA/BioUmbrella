"""Wire fetch, preprocess, differential expression, training, evaluation, and the report."""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import torch

from bioumbrella.config import raw_dir, results_dir, section
from bioumbrella.de import _vst_blind, differential_expression
from bioumbrella.evaluate import bootstrap_auc, evaluate_oof
from bioumbrella.fetch import fetch_all
from bioumbrella.geo import (
    align_count_matrix,
    is_usable_gene_symbol,
    load_platform_map,
    read_delimited,
    read_local_metadata,
    read_series_expression,
    read_series_header,
    write_json,
)
from bioumbrella.models import TrainConfig, predict_trained, run_training
from bioumbrella.pathways import ensure_genesets, run_pathways
from bioumbrella.preprocess import (
    assign_labels,
    assign_patients,
    collapse_probes,
    combat_correct,
    impute_genes,
    lab_matrix,
    library_size,
    log2_normalise,
    median_ratio_log,
    run_qc,
    top_variable_genes,
)
from bioumbrella.report import make_figures, render_report
from bioumbrella.storage import load_matrix, save_matrix

LOGGER = logging.getLogger("bioumbrella")


def train_config_from(cfg: dict) -> TrainConfig:
    block = section(cfg, "train")
    names = tuple(block.get("models") or ("elastic_net", "gradient_boosting", "multimodal"))
    alphas = tuple(float(value) for value in block.get("alphas", (0.05, 0.3, 1.0)))
    l1_ratios = tuple(float(value) for value in block.get("l1_ratios", (0.5, 0.85)))
    return TrainConfig(
        outer_folds=int(block.get("outer_folds", 5)),
        inner_folds=int(block.get("inner_folds", 3)),
        alphas=alphas,
        l1_ratios=l1_ratios,
        logit_max_iter=int(block.get("logit_max_iter", 800)),
        gb_features=int(block.get("gb_features", 400)),
        torch_features=int(block.get("torch_features", 48)),
        torch_epochs=int(block.get("torch_epochs", 30)),
        torch_hidden=int(block.get("torch_hidden", 32)),
        stability_draws=int(block.get("stability_draws", 20)),
        stability_fraction=float(block.get("stability_fraction", 0.7)),
        seed=int(cfg.get("seed", 7)),
        model_names=names,
    )


def _dataset_directory(cfg: dict, dataset: dict) -> Path:
    return raw_dir(cfg) / str(dataset.get("accession") or dataset.get("id"))


def _count_path(cfg: dict, dataset: dict) -> Path | None:
    directory = _dataset_directory(cfg, dataset)
    for item in dataset.get("supplementary") or []:
        if isinstance(item, dict) and item.get("role") == "counts":
            return directory / Path(urlparse(item["url"]).path).name
    local = dataset.get("local_matrix")
    if local:
        path = Path(local)
        return path if path.is_absolute() else Path.cwd() / path
    return None


def _looks_like_symbols(ids: pd.Index) -> bool:
    sample = [str(value) for value in list(ids[:400])]
    if not sample:
        return False
    usable = sum(is_usable_gene_symbol(value) for value in sample)
    return usable >= 0.5 * len(sample)


def _load_one(cfg: dict, dataset: dict) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame, str]:
    """Return samples x genes expression, optional raw counts, metadata, normalisation name."""
    accession = dataset.get("accession")
    assay = str(dataset.get("assay", "microarray")).lower()
    directory = _dataset_directory(cfg, dataset)
    if dataset.get("local_metadata"):
        metadata_path = Path(dataset["local_metadata"])
        if not metadata_path.is_absolute():
            metadata_path = Path.cwd() / metadata_path
        metadata = read_local_metadata(metadata_path)
        metadata["dataset_id"] = dataset.get("id") or accession or "inhouse"
        if "title" not in metadata.columns:
            metadata["title"] = metadata["sample_id"].astype(str)
    else:
        matrix_path = directory / f"{accession}_series_matrix.txt.gz"
        header = read_series_header(matrix_path)
        from bioumbrella.geo import metadata_frame

        metadata = metadata_frame(header, accession or dataset.get("id"))
    metadata = assign_labels(metadata, section(cfg, "outcome"))
    metadata = assign_patients(metadata, dataset.get("patient_regex"))

    if assay in {"counts", "rnaseq", "rnaseq_counts", "smallrna"}:
        path = _count_path(cfg, dataset)
        if path is None or not path.exists():
            raise FileNotFoundError(f"No count matrix for {accession or dataset.get('id')}")
        counts = align_count_matrix(read_delimited(path), metadata)
        counts = counts.T.fillna(0).clip(lower=0)
        counts = counts.loc[counts.index.intersection(metadata.index)]
        metadata = metadata.loc[counts.index]
        try:
            expression = _vst_blind(counts)
            how = "pydeseq2_vst"
        except Exception as exc:
            LOGGER.warning("pydeseq2 VST failed (%s); using median-of-ratios log2", exc)
            expression = median_ratio_log(counts)
            how = "median_ratio_log2"
        return expression, counts, metadata, how

    if dataset.get("local_matrix"):
        path = Path(dataset["local_matrix"])
        if not path.is_absolute():
            path = Path.cwd() / path
        matrix = read_delimited(path)
        sample_ids = set(metadata["sample_id"].astype(str))
        column_hits = len(sample_ids.intersection(map(str, matrix.columns)))
        index_hits = len(sample_ids.intersection(map(str, matrix.index)))
        expression = matrix.T if column_hits >= index_hits else matrix
        expression.index = expression.index.astype(str)
        expression = expression.loc[expression.index.intersection(metadata.index)]
        metadata = metadata.loc[expression.index]
        expression, how = log2_normalise(expression)
        return expression, None, metadata, how

    matrix_path = directory / f"{accession}_series_matrix.txt.gz"
    probes = read_series_expression(matrix_path)
    if probes is None or probes.empty:
        raise ValueError(
            f"{accession} has no expression matrix in the series matrix. "
            "If the measurements are in a supplementary file, set assay: counts and a counts URL."
        )
    if not _looks_like_symbols(probes.index):
        platform = dataset.get("platform") or read_series_header(matrix_path).platform
        gene_map_path = raw_dir(cfg) / "platforms" / f"{platform}_genes.tsv"
        if not gene_map_path.exists():
            from bioumbrella.geo import download_platform_map

            download_platform_map(platform, gene_map_path)
        mapping = load_platform_map(gene_map_path)
        probes = collapse_probes(probes, mapping)
    else:
        identity = {
            str(gene): str(gene)
            for gene in probes.index
            if is_usable_gene_symbol(str(gene))
        }
        probes = collapse_probes(probes, identity)
    expression = probes.T
    expression.index = expression.index.astype(str)
    expression = expression.loc[expression.index.intersection(metadata.index.astype(str))]
    metadata = metadata.loc[expression.index]
    expression, how = log2_normalise(expression)
    return expression, None, metadata, how


def _combine(pieces: list[tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame, str]]):
    expressions = []
    counts = []
    metadatas = []
    how = pieces[0][3]
    for expression, count, metadata, normalisation in pieces:
        expressions.append(expression)
        metadatas.append(metadata)
        if count is not None:
            counts.append(count)
        how = normalisation
    if len(expressions) == 1:
        combined_counts = counts[0] if counts else None
        return expressions[0], combined_counts, metadatas[0], how
    shared = set(expressions[0].columns)
    for expression in expressions[1:]:
        shared &= set(expression.columns)
    if len(shared) < 10:
        raise ValueError("Datasets share fewer than 10 genes after probe mapping; refusing to concatenate")
    shared_list = sorted(shared)
    expression = pd.concat([item.loc[:, shared_list] for item in expressions], axis=0)
    metadata = pd.concat(metadatas, axis=0)
    expression = expression.loc[metadata.index]
    combined_counts = None
    if counts and len(counts) == len(expressions):
        combined_counts = pd.concat([item.reindex(columns=shared_list).fillna(0) for item in counts], axis=0)
        combined_counts = combined_counts.loc[metadata.index]
    return expression, combined_counts, metadata, how


def run_preprocess(cfg: dict) -> dict:
    datasets = [dataset for dataset in cfg["datasets"] if not dataset.get("optional") or _inputs_present(cfg, dataset)]
    if not datasets:
        raise ValueError("No datasets to preprocess")
    pieces = []
    for dataset in datasets:
        if dataset.get("optional") and not _inputs_present(cfg, dataset):
            continue
        LOGGER.info("preprocessing %s", dataset.get("accession") or dataset.get("id"))
        pieces.append(_load_one(cfg, dataset))
    expression, counts, metadata, how = _combine(pieces)
    expression = impute_genes(expression)
    logged = how != "pydeseq2_vst"
    metadata = metadata.copy()
    metadata["library_size"] = library_size(expression, logged=how.startswith("log") or how == "already_log_scale")
    batch = metadata["dataset_id"].astype(str)
    expression, batch_note = combat_correct(expression, batch)
    coordinates, _, outliers = run_qc(
        expression,
        outlier_z=float(section(cfg, "preprocess").get("outlier_z", 3.5)),
    )
    metadata["outlier"] = metadata.index.isin(outliers)
    labeled = metadata["label"]
    qc = {
        "n_samples": int(expression.shape[0]),
        "n_genes": int(expression.shape[1]),
        "n_outliers": int(len(outliers)),
        "outlier_ids": outliers,
        "batch_correction": batch_note,
        "normalisation": how,
        "n_labeled_positive": int((labeled == 1).sum()),
        "n_labeled_negative": int((labeled == 0).sum()),
        "n_unlabeled": int(labeled.isna().sum()),
        "pca_variance_ratio": coordinates.attrs.get("variance_ratio", []),
        "labs": lab_matrix(metadata).columns.astype(str).tolist(),
    }
    out = results_dir(cfg)
    save_matrix(out / "expression.npz", expression)
    if counts is not None:
        save_matrix(out / "counts.npz", counts.reindex(index=expression.index))
    metadata.to_csv(out / "metadata.csv", index=False)
    coordinates.to_csv(out / "pca.csv")
    write_json(out / "qc.json", qc)
    LOGGER.info(
        "preprocess: %d samples, %d genes, %d positive / %d negative",
        qc["n_samples"],
        qc["n_genes"],
        qc["n_labeled_positive"],
        qc["n_labeled_negative"],
    )
    return qc


def _inputs_present(cfg: dict, dataset: dict) -> bool:
    if dataset.get("local_matrix"):
        path = Path(dataset["local_matrix"])
        path = path if path.is_absolute() else Path.cwd() / path
        return path.exists()
    accession = dataset.get("accession")
    if not accession:
        return False
    return (_dataset_directory(cfg, dataset) / f"{accession}_series_matrix.txt.gz").exists()


def run_de(cfg: dict) -> pd.DataFrame:
    out = results_dir(cfg)
    expression = load_matrix(out / "expression.npz")
    metadata = pd.read_csv(out / "metadata.csv").set_index("sample_id", drop=False)
    counts = load_matrix(out / "counts.npz") if (out / "counts.npz").exists() else None
    table, _transformed = differential_expression(expression, metadata["label"], counts=counts)
    table.to_csv(out / "de.csv", index=False)
    libraries = ensure_genesets(
        raw_dir(cfg) / "genesets",
        list((cfg.get("pathways") or {}).get("libraries") or ["hallmark", "reactome"]),
    )
    pathway_cfg = section(cfg, "pathways")
    gsea, ora = run_pathways(
        table,
        libraries,
        fdr=float(pathway_cfg.get("fdr", 0.1)),
        permutations=int(pathway_cfg.get("permutations", 200)),
        seed=int(cfg.get("seed", 7)),
    )
    if not gsea.empty:
        gsea.to_csv(out / "pathways_gsea.csv", index=False)
    if not ora.empty:
        ora.to_csv(out / "pathways_ora.csv", index=False)
    LOGGER.info("DE method %s; genes tested %d", table["de_method"].iloc[0] if len(table) else "none", len(table))
    return table


def _biomarkers(result, de: pd.DataFrame) -> pd.DataFrame:
    table = result.stability.merge(result.coefficients, on="gene", how="outer")
    if result.shap is not None and not result.shap.empty:
        table = table.merge(result.shap, on="gene", how="left")
    keep = [column for column in ("gene", "log2_fold_change", "fdr", "pvalue") if column in de.columns]
    table = table.merge(de.loc[:, keep], on="gene", how="left")
    table["stability_frequency"] = table["stability_frequency"].fillna(0)
    table["sort_coef"] = table["mean_coefficient"].abs().fillna(table.get("coefficient", 0)).fillna(0)
    if "coefficient" in table.columns:
        table["sort_coef"] = table["mean_coefficient"].abs().fillna(table["coefficient"].abs()).fillna(0)
    table = table.sort_values(["stability_frequency", "sort_coef"], ascending=False, kind="mergesort")
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table.drop(columns=["sort_coef"])


def run_train(cfg: dict):
    out = results_dir(cfg)
    expression = load_matrix(out / "expression.npz")
    metadata = pd.read_csv(out / "metadata.csv").set_index("sample_id", drop=False)
    labeled = metadata.dropna(subset=["label"]).copy()
    labeled["label"] = labeled["label"].astype(int)
    discovery = labeled if "role" not in labeled.columns else labeled
    # role lives on the dataset, not the sample. External samples are those whose dataset_id is external.
    external_ids = {
        (dataset.get("accession") or dataset.get("id"))
        for dataset in cfg["datasets"]
        if str(dataset.get("role", "discovery")).lower() == "external"
    }
    if external_ids and "dataset_id" in labeled.columns:
        external = labeled.loc[labeled["dataset_id"].astype(str).isin(external_ids)]
        discovery = labeled.loc[~labeled["dataset_id"].astype(str).isin(external_ids)]
    else:
        external = labeled.iloc[0:0]
    if discovery["label"].nunique() < 2:
        raise ValueError("Training needs both outcome classes in the discovery samples")
    max_genes = int(section(cfg, "train").get("max_genes", 1500))
    model_expression = top_variable_genes(expression.loc[discovery.index], max_genes)
    labs = lab_matrix(metadata).reindex(model_expression.index)
    config = train_config_from(cfg)
    LOGGER.info(
        "training on %d samples x %d genes (%d with labs: %s)",
        model_expression.shape[0],
        model_expression.shape[1],
        int(labs.notna().any(axis=1).sum()) if not labs.empty else 0,
        ", ".join(labs.columns) if not labs.empty else "none",
    )
    result = run_training(
        model_expression,
        discovery.loc[model_expression.index, "label"],
        discovery.loc[model_expression.index, "patient_id"],
        labs,
        config,
    )
    result.oof.to_csv(out / "oof_predictions.csv", index=False)
    if result.elastic_net is not None:
        joblib.dump(result.elastic_net, out / "elastic_net.joblib")
    if result.gradient_boosting is not None:
        joblib.dump(result.gradient_boosting, out / "gradient_boosting.joblib")
    if result.torch_state is not None:
        torch.save(result.torch_state, out / "multimodal.pt")
    de_path = out / "de.csv"
    de = pd.read_csv(de_path) if de_path.exists() else pd.DataFrame(columns=["gene"])
    biomarkers = _biomarkers(result, de)
    biomarkers.to_csv(out / "biomarkers.csv", index=False)
    result.shap.to_csv(out / "shap.csv", index=False)
    write_json(
        out / "train_summary.json",
        {
            "device": result.device,
            "labs_used": result.labs_used,
            "n_genes": len(result.gene_names),
            "chosen_params": result.chosen_params,
            "gb_genes": result.gb_genes[:50],
            "torch_genes": result.torch_genes,
        },
    )
    external_scores = None
    if len(external):
        external_expression = expression.reindex(index=external.index)
        external_labs = lab_matrix(metadata).reindex(external.index)
        external_scores = predict_trained(result, external_expression, external_labs)
        external_scores["label"] = external.loc[external_scores.index, "label"].to_numpy()
        external_scores["patient_id"] = external.loc[external_scores.index, "patient_id"].astype(str).to_numpy()
        external_scores.to_csv(out / "external_predictions.csv", index=False)
    return result, external_scores


def run_evaluate(cfg: dict) -> dict:
    out = results_dir(cfg)
    oof = pd.read_csv(out / "oof_predictions.csv")
    n_boot = int(section(cfg, "train").get("bootstrap", 400))
    metrics = evaluate_oof(oof, n_boot=n_boot, seed=int(cfg.get("seed", 7)))
    external_path = out / "external_predictions.csv"
    external_metrics = None
    if external_path.exists():
        external = pd.read_csv(external_path)
        external_metrics = {}
        for column in external.columns:
            if column.startswith("p_"):
                external_metrics[column[2:]] = bootstrap_auc(
                    external["label"].to_numpy(),
                    external[column].to_numpy(),
                    external["patient_id"].to_numpy(),
                    n_boot=n_boot,
                    seed=int(cfg.get("seed", 7)),
                )
    payload = {"oof": metrics, "external": external_metrics}
    summary_path = out / "train_summary.json"
    if summary_path.exists():
        import json

        payload["training"] = json.loads(summary_path.read_text())
    write_json(out / "evaluation.json", payload)
    for name, values in metrics.items():
        LOGGER.info(
            "%s OOF AUC %.3f (95%% CI %.3f–%.3f)",
            name,
            values.get("auc") or float("nan"),
            values.get("ci_low") or float("nan"),
            values.get("ci_high") or float("nan"),
        )
    return payload


def run_report(cfg: dict) -> Path:
    out = results_dir(cfg)
    expression = load_matrix(out / "expression.npz")
    metadata = pd.read_csv(out / "metadata.csv").set_index("sample_id", drop=False)
    pca = pd.read_csv(out / "pca.csv").set_index("sample_id")
    de = pd.read_csv(out / "de.csv") if (out / "de.csv").exists() else pd.DataFrame()
    oof = pd.read_csv(out / "oof_predictions.csv") if (out / "oof_predictions.csv").exists() else pd.DataFrame()
    shap = pd.read_csv(out / "shap.csv") if (out / "shap.csv").exists() else pd.DataFrame()
    biomarkers = pd.read_csv(out / "biomarkers.csv") if (out / "biomarkers.csv").exists() else pd.DataFrame()
    gsea = pd.read_csv(out / "pathways_gsea.csv") if (out / "pathways_gsea.csv").exists() else pd.DataFrame()
    ora = pd.read_csv(out / "pathways_ora.csv") if (out / "pathways_ora.csv").exists() else pd.DataFrame()
    import json

    qc = json.loads((out / "qc.json").read_text()) if (out / "qc.json").exists() else {}
    evaluation = json.loads((out / "evaluation.json").read_text()) if (out / "evaluation.json").exists() else {}
    device = (evaluation.get("training") or {}).get("device", "cpu")
    figures = make_figures(expression, metadata, pca, de, oof, shap, out / "figures")
    title = cfg.get("title") or cfg.get("name") or "Bio Umbrella report"
    note = cfg.get("cohort_note") or "Research cohort defined by the YAML config."
    return render_report(
        out / "report.html",
        title=title,
        cohort_note=note,
        qc=qc,
        metrics=evaluation.get("oof") or {},
        biomarkers=biomarkers,
        gsea=gsea,
        ora=ora,
        figures=figures,
        device=device,
    )


def run_all(cfg: dict) -> dict:
    if cfg.get("kind") == "catalog":
        raise ValueError("This config is a fetch catalog. Use a workflow config such as config/liver_transplant.yaml")
    fetch_all(cfg)
    run_preprocess(cfg)
    run_de(cfg)
    run_train(cfg)
    evaluation = run_evaluate(cfg)
    report = run_report(cfg)
    LOGGER.info("report written to %s", report)
    return evaluation
