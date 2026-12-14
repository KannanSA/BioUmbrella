"""Probe collapse, normalisation, QC, and patient-aware batch correction."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from bioumbrella.geo import clean_gene_symbol, is_usable_gene_symbol

LOGGER = logging.getLogger("bioumbrella.preprocess")

LAB_ALIASES: dict[str, tuple[str, ...]] = {
    "alt": ("alt", "alanine transaminase (u/l)", "alanine aminotransferase"),
    "ast": ("ast", "aspartate transaminase (u/l)", "aspartate aminotransferase"),
    "alp": ("alp", "alkaline phosphatase (u/l)", "alkaline phosphatase"),
    "ggt": ("ggt", "gamma-glutamyl transferase"),
    "bilirubin": ("bilirubin", "total bilirubin", "tbil"),
    "inr": ("inr",),
    "creatinine": ("creatinine", "creatinine (mg/dl)"),
    "tacrolimus_trough": ("tacrolimus_trough", "tacrolimus", "tacrolimus trough"),
    "albumin": ("albumin",),
    "platelets": ("platelets", "platelet count"),
    "bmi": ("bmi", "body mass index (kg/m2)", "body mass index"),
    "hba1c": ("hba1c", "hemoglobin a1c", "hba1c (%)"),
    "triglycerides": ("triglycerides", "triglycerides (mmol/l)"),
    "total_cholesterol": ("total_cholesterol", "total cholesterol (mmol/l)", "cholesterol"),
    "ldl": ("ldl", "ldl cholesterol (mmol/l)"),
    "hdl": ("hdl", "hdl cholesterol (mmol/l)"),
}


def collapse_probes(expression: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Collapse a probes-by-samples matrix to genes, keeping the highest-variance probe."""
    symbols = []
    keep_positions = []
    for position, probe in enumerate(expression.index.astype(str)):
        symbol = mapping.get(probe, "")
        symbol = clean_gene_symbol(symbol)
        if is_usable_gene_symbol(symbol):
            symbols.append(symbol)
            keep_positions.append(position)
    if not keep_positions:
        raise ValueError("Probe-to-gene map did not match any expression ids")
    subset = expression.iloc[keep_positions].copy()
    values = subset.to_numpy(dtype=float)
    variance = np.nanvar(values, axis=1)
    order = np.argsort(-variance, kind="mergesort")
    chosen: dict[str, int] = {}
    for position in order:
        gene = symbols[position]
        if gene not in chosen:
            chosen[gene] = position
    rows = [chosen[gene] for gene in chosen]
    collapsed = pd.DataFrame(values[rows], index=list(chosen.keys()), columns=subset.columns)
    collapsed.index.name = "gene"
    return collapsed


def looks_like_log_scale(values: np.ndarray) -> bool:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return True
    upper = float(np.quantile(finite, 0.98))
    lower = float(np.nanmin(finite))
    return lower >= -5 and upper < 40


def log2_normalise(expression: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Log2-transform raw intensities. Leave matrices that are already on a log scale."""
    values = expression.to_numpy(dtype=float)
    if looks_like_log_scale(values):
        return expression.astype(float), "already_log_scale"
    logged = np.log2(np.clip(values, a_min=0, a_max=None) + 1.0)
    frame = pd.DataFrame(logged, index=expression.index, columns=expression.columns)
    return frame, "log2_plus_one"


def median_ratio_log(counts: pd.DataFrame) -> pd.DataFrame:
    """log2 median-of-ratios normalisation. ``counts`` is samples x genes."""
    values = np.clip(counts.to_numpy(dtype=float), 0, None)
    logged = np.log(values)
    logged[values == 0] = np.nan
    gene_mean = np.nanmean(logged, axis=0)
    log_size = np.nanmedian(logged - gene_mean, axis=1)
    size = np.exp(log_size)
    size = np.where(np.isfinite(size) & (size > 0), size, 1.0)
    normalised = np.log2(values / size[:, None] + 1.0)
    return pd.DataFrame(normalised, index=counts.index, columns=counts.columns)


def impute_genes(expression: pd.DataFrame, max_missing: float = 0.3) -> pd.DataFrame:
    """Drop genes with too many missing values and fill the rest with the gene median.

    ``expression`` is samples x genes.
    """
    missing = expression.isna().mean(axis=0)
    kept = expression.loc[:, missing <= max_missing].copy()
    medians = kept.median(axis=0, skipna=True)
    return kept.fillna(medians)


def combat_correct(expression: pd.DataFrame, batch: pd.Series) -> tuple[pd.DataFrame, str]:
    """ComBat via inmoose. ``expression`` is samples x genes.

    Outcome labels are not passed in. A single batch is returned unchanged.
    """
    batch = batch.loc[expression.index].astype(str)
    counts = batch.value_counts()
    usable = counts[counts >= 2]
    if len(usable) < 2:
        return expression, "skipped_single_batch"
    keep = batch.isin(usable.index)
    subset = expression.loc[keep]
    batch = batch.loc[keep]
    # ComBat expects genes x samples and fails on zero-variance genes.
    varying = subset.var(axis=0) > 0
    genes = subset.loc[:, varying].T
    from inmoose.pycombat import pycombat_norm

    corrected = pycombat_norm(genes, batch.tolist())
    if not isinstance(corrected, pd.DataFrame):
        corrected = pd.DataFrame(np.asarray(corrected), index=genes.index, columns=genes.columns)
    corrected = corrected.T
    corrected = corrected.reindex(columns=subset.columns)
    # Put single-sample batches back uncorrected, then restore the original order.
    output = expression.copy()
    output.loc[corrected.index, corrected.columns] = corrected
    return output, f"inmoose.pycombat_norm:{len(usable)}_batches"


def library_size(expression: pd.DataFrame, logged: bool) -> pd.Series:
    values = expression.to_numpy(dtype=float)
    if logged:
        values = np.power(2.0, np.clip(values, -5, 40))
    totals = np.nansum(values, axis=1)
    return pd.Series(totals, index=expression.index, name="library_size")


def run_qc(
    expression: pd.DataFrame,
    outlier_z: float = 3.5,
    n_genes: int = 1500,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """PCA and robust-z outlier flags. Returns PCA coordinates, scaled input info, outlier ids.

    Outliers are flagged, not removed. ``expression`` is samples x genes.
    """
    variances = expression.var(axis=0).sort_values(ascending=False)
    chosen = variances.head(min(n_genes, expression.shape[1])).index
    matrix = expression.loc[:, chosen].to_numpy(dtype=float)
    matrix = np.nan_to_num(matrix, nan=0.0)
    scaled = StandardScaler().fit_transform(matrix)
    n_components = 2 if scaled.shape[0] > 2 and scaled.shape[1] > 2 else 1
    pca = PCA(n_components=n_components, random_state=0)
    scores = pca.fit_transform(scaled)
    if scores.shape[1] == 1:
        scores = np.column_stack([scores[:, 0], np.zeros(len(scores))])
    center = np.median(scores, axis=0)
    distance = np.sqrt(((scores - center) ** 2).sum(axis=1))
    median_distance = np.median(distance)
    mad = np.median(np.abs(distance - median_distance))
    scale = mad if mad > 1e-8 else (np.std(distance) + 1e-8)
    robust_z = 0.6745 * (distance - median_distance) / scale
    outliers = [sample for sample, flag in zip(expression.index, robust_z > outlier_z) if flag]
    coordinates = pd.DataFrame(
        {
            "sample_id": expression.index.astype(str),
            "pc1": scores[:, 0],
            "pc2": scores[:, 1],
            "robust_z": robust_z,
            "outlier": robust_z > outlier_z,
        }
    ).set_index("sample_id")
    variance = list(pca.explained_variance_ratio_)
    if len(variance) == 1:
        variance.append(0.0)
    coordinates.attrs["variance_ratio"] = variance
    return coordinates, pd.DataFrame({"pc_variance_ratio": variance}), outliers


def assign_labels(metadata: pd.DataFrame, outcome: dict) -> pd.DataFrame:
    """Add ``outcome_value`` and binary ``label`` from a characteristic or a column."""
    frame = metadata.copy()
    if outcome.get("from_column"):
        source = outcome["from_column"]
        if source not in frame.columns:
            raise KeyError(f"Outcome column {source!r} is not in the metadata")
        raw = frame[source]
    else:
        key = str(outcome.get("from_characteristic", "")).casefold()
        match = None
        for column in frame.columns:
            if str(column).strip().casefold() == key:
                match = column
                break
        if match is None:
            raise KeyError(
                f"Characteristic {outcome.get('from_characteristic')!r} was not found. "
                f"Available fields include: {list(frame.columns)[:25]}"
            )
        raw = frame[match]
    frame["outcome_value"] = raw.astype(str).str.strip()
    positive = {str(item).strip().casefold() for item in outcome.get("positive", [])}
    negative = {str(item).strip().casefold() for item in outcome.get("negative", [])}
    exclude = {str(item).strip().casefold() for item in outcome.get("exclude", [])}
    labels = []
    for value in frame["outcome_value"]:
        key = value.casefold()
        if key in exclude or key in {"", "nan", "none"}:
            labels.append(np.nan)
        elif key in positive:
            labels.append(1.0)
        elif key in negative:
            labels.append(0.0)
        else:
            labels.append(np.nan)
    frame["label"] = labels
    return frame


def assign_patients(metadata: pd.DataFrame, patient_regex: str | None) -> pd.DataFrame:
    frame = metadata.copy()
    if "patient_id" in frame.columns and frame["patient_id"].notna().any():
        frame["patient_id"] = frame["patient_id"].astype(str).where(
            ~frame["patient_id"].astype(str).str.lower().isin(["", "nan", "none"]),
            frame["sample_id"].astype(str),
        )
    else:
        frame["patient_id"] = frame["sample_id"].astype(str)
    if patient_regex:
        extracted = frame.get("title", pd.Series("", index=frame.index)).astype(str).str.extract(
            patient_regex, expand=False
        )
        frame["patient_id"] = extracted.fillna(frame["patient_id"]).astype(str)
    # A patient with both classes cannot be used as a single grouped label.
    conflicted = []
    for patient, group in frame.groupby("patient_id"):
        present = set(group["label"].dropna().astype(float).round().astype(int))
        if present == {0, 1}:
            conflicted.append(patient)
    if conflicted:
        LOGGER.warning(
            "Clearing labels for %d patients with conflicting outcomes: %s",
            len(conflicted),
            ", ".join(map(str, conflicted[:8])),
        )
        frame.loc[frame["patient_id"].isin(conflicted), "label"] = np.nan
    return frame


def lab_matrix(metadata: pd.DataFrame) -> pd.DataFrame:
    """Numeric clinical labs, one canonical column per analyte, indexed by sample id."""
    lowered = {str(column).strip().casefold(): column for column in metadata.columns}
    columns = {}
    for canonical, aliases in LAB_ALIASES.items():
        source = None
        for alias in aliases:
            if alias.casefold() in lowered:
                source = lowered[alias.casefold()]
                break
        if source is None:
            continue
        numeric = pd.to_numeric(metadata[source], errors="coerce")
        if numeric.notna().any():
            columns[canonical] = numeric
    if not columns:
        return pd.DataFrame(index=metadata.index)
    frame = pd.DataFrame(columns, index=metadata.index)
    frame.index.name = "sample_id"
    return frame


def top_variable_genes(expression: pd.DataFrame, n_genes: int) -> pd.DataFrame:
    if n_genes <= 0 or n_genes >= expression.shape[1]:
        return expression
    order = expression.var(axis=0).sort_values(ascending=False).head(n_genes).index
    return expression.loc[:, order]


def patient_level_mean(expression: pd.DataFrame, metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average samples that share a patient and a label. Used only when configured."""
    meta = metadata.loc[expression.index].copy()
    meta["_row"] = np.arange(len(meta))
    labeled = meta.dropna(subset=["label"])
    frames = []
    rows = []
    for (patient, label), group in labeled.groupby(["patient_id", "label"], sort=False):
        block = expression.loc[group.index]
        mean = block.mean(axis=0)
        sample_id = str(group.index[0]) if len(group) == 1 else f"{patient}__mean"
        frames.append(mean)
        row = group.iloc[0].copy()
        row["sample_id"] = sample_id
        row["n_collapsed"] = len(group)
        rows.append(row)
        frames[-1].name = sample_id
    if not frames:
        return expression, metadata
    collapsed = pd.DataFrame(frames)
    collapsed.index.name = "sample_id"
    new_meta = pd.DataFrame(rows).set_index("sample_id", drop=False)
    return collapsed, new_meta

