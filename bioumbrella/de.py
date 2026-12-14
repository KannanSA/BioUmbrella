"""Differential expression: pydeseq2 for counts, limma-like moderated t and Welch for arrays."""

from __future__ import annotations

import logging
import os
import warnings

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma
from scipy.stats import t as student_t
from scipy.stats import ttest_ind

LOGGER = logging.getLogger("bioumbrella.de")


def _worker_count() -> int:
    """Use all logical CPUs when the host reports them; fall back to 1."""
    return max(1, int(os.cpu_count() or 1))


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR. Non-finite p-values are treated as 1."""
    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.ones_like(pvalues)
    finite = np.isfinite(pvalues)
    if finite.sum() == 0:
        return adjusted
    values = np.clip(pvalues[finite], 0, 1)
    order = np.argsort(values)
    ranked = values[order]
    n_tests = len(ranked)
    running = 1.0
    corrected = np.empty(n_tests, dtype=float)
    for index in range(n_tests - 1, -1, -1):
        running = min(running, ranked[index] * n_tests / (index + 1))
        corrected[index] = running
    out = np.empty(n_tests, dtype=float)
    out[order] = np.clip(corrected, 0, 1)
    adjusted[finite] = out
    return adjusted


def _fit_variance_prior(variances: np.ndarray, degrees: np.ndarray) -> tuple[float, float]:
    """Smyth-style prior degrees of freedom and prior variance for residual variances.

    This is the limma-like piece: residual variances are squeezed toward a
    common prior. ``d0`` solves trigamma(d0/2) = var(log variance corrected
    for the residual degrees of freedom).
    """
    variances = np.asarray(variances, dtype=float)
    degrees = np.asarray(degrees, dtype=float)
    keep = np.isfinite(variances) & (variances > 0) & (degrees > 1)
    variances = variances[keep]
    degrees = degrees[keep]
    if len(variances) < 5:
        return 10.0, float(np.nanmedian(variances)) if len(variances) else 1.0
    corrected = np.log(variances) - digamma(degrees / 2) + np.log(degrees / 2)
    target = float(np.var(corrected, ddof=1))
    d0 = 10.0
    if target <= 0:
        d0 = 100.0
    else:
        for _ in range(40):
            trigamma = float(polygamma(1, d0 / 2))
            derivative = 0.5 * float(polygamma(2, d0 / 2))
            if abs(derivative) < 1e-12:
                break
            step = (trigamma - target) / derivative
            d0 = float(np.clip(d0 - step, 0.5, 1e6))
            if abs(step) < 1e-3:
                break
    v0 = float(np.exp(np.mean(corrected) + digamma(d0 / 2) - np.log(d0 / 2)))
    if not np.isfinite(v0) or v0 <= 0:
        v0 = float(np.median(variances))
    return float(d0), float(v0)


def array_differential_expression(expression: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Welch t-test plus a limma-like moderated t on a log-scale expression matrix.

    ``expression`` is samples x genes. ``labels`` is 1 for the positive class
    and 0 for the negative class, aligned to the sample index.
    """
    labels = labels.loc[expression.index].astype(float)
    positive = expression.loc[labels == 1]
    negative = expression.loc[labels == 0]
    if len(positive) < 2 or len(negative) < 2:
        raise ValueError("Differential expression needs at least 2 samples in each class")
    positive_values = positive.to_numpy(dtype=float).T
    negative_values = negative.to_numpy(dtype=float).T
    welch = ttest_ind(
        positive_values,
        negative_values,
        axis=1,
        equal_var=False,
        nan_policy="omit",
    )
    welch_stat = np.asarray(welch.statistic, dtype=float)
    welch_p = np.asarray(welch.pvalue, dtype=float)

    n1 = np.sum(np.isfinite(positive_values), axis=1).astype(float)
    n2 = np.sum(np.isfinite(negative_values), axis=1).astype(float)
    mean1 = np.nanmean(positive_values, axis=1)
    mean2 = np.nanmean(negative_values, axis=1)
    var1 = np.nanvar(positive_values, axis=1, ddof=1)
    var2 = np.nanvar(negative_values, axis=1, ddof=1)
    degrees = n1 + n2 - 2
    pooled = ((n1 - 1) * var1 + (n2 - 1) * var2) / np.maximum(degrees, 1)
    pooled = np.where(degrees >= 1, pooled, np.nan)
    d0, v0 = _fit_variance_prior(pooled, degrees)
    moderated = (d0 * v0 + degrees * pooled) / (d0 + degrees)
    se = np.sqrt(moderated * (1.0 / n1 + 1.0 / n2))
    moderated_t = (mean1 - mean2) / se
    moderated_p = 2 * student_t.sf(np.abs(moderated_t), d0 + degrees)
    log2_fc = mean1 - mean2

    frame = pd.DataFrame(
        {
            "gene": expression.columns.astype(str),
            "log2_fold_change": log2_fc,
            "stat": moderated_t,
            "pvalue": moderated_p,
            "fdr": benjamini_hochberg(moderated_p),
            "welch_stat": welch_stat,
            "welch_pvalue": welch_p,
            "welch_fdr": benjamini_hochberg(welch_p),
            "mean_positive": mean1,
            "mean_negative": mean2,
            "prior_df": d0,
            "de_method": "limma-like moderated t + Welch",
        }
    )
    return frame.replace([np.inf, -np.inf], np.nan).sort_values("pvalue", kind="mergesort")


def _vst_blind(counts: pd.DataFrame) -> pd.DataFrame:
    """pydeseq2 VST with an intercept-only design so the outcome is not used."""
    from pydeseq2.dds import DeseqDataSet

    metadata = pd.DataFrame({"intercept": 1}, index=counts.index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = DeseqDataSet(
            counts=counts,
            metadata=metadata,
            design="~1",
            refit_cooks=False,
            quiet=True,
            n_cpus=_worker_count(),
            min_replicates=1,
        )
        dataset.deseq2()
        dataset.vst()
    transformed = np.asarray(dataset.layers["vst_counts"], dtype=float)
    return pd.DataFrame(transformed, index=counts.index, columns=counts.columns)


def counts_differential_expression(
    counts: pd.DataFrame, labels: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """pydeseq2 Wald test. ``counts`` is samples x genes of non-negative counts.

    Returns the DE table and a blind VST matrix for downstream models.
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    labels = labels.loc[counts.index].astype(int)
    matrix = counts.clip(lower=0).round().astype(int)
    keep = matrix.sum(axis=0) >= 10
    matrix = matrix.loc[:, keep]
    if matrix.shape[1] < 2:
        raise ValueError("Too few genes with counts remaining for pydeseq2")
    metadata = pd.DataFrame(
        {"condition": np.where(labels.to_numpy() == 1, "positive", "negative")},
        index=matrix.index,
    )
    LOGGER.info("pydeseq2 on %d samples x %d genes", *matrix.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dataset = DeseqDataSet(
            counts=matrix,
            metadata=metadata,
            design="~condition",
            refit_cooks=True,
            quiet=True,
            n_cpus=_worker_count(),
            min_replicates=1,
        )
        dataset.deseq2()
        stats = DeseqStats(
            dataset,
            contrast=["condition", "positive", "negative"],
            quiet=True,
            n_cpus=_worker_count(),
        )
        stats.summary()
    results = stats.results_df.copy()
    results.index = results.index.astype(str)
    table = pd.DataFrame(
        {
            "gene": results.index,
            "log2_fold_change": results["log2FoldChange"].to_numpy(),
            "stat": results["stat"].to_numpy(),
            "pvalue": results["pvalue"].to_numpy(),
            "fdr": results["padj"].to_numpy(),
            "welch_stat": np.nan,
            "welch_pvalue": np.nan,
            "welch_fdr": np.nan,
            "mean_positive": np.nan,
            "mean_negative": np.nan,
            "base_mean": results["baseMean"].to_numpy(),
            "prior_df": np.nan,
            "de_method": "pydeseq2",
        }
    )
    table = table.replace([np.inf, -np.inf], np.nan).sort_values("pvalue", kind="mergesort")
    transformed = _vst_blind(matrix)
    return table, transformed


def differential_expression(
    expression: pd.DataFrame,
    labels: pd.Series,
    counts: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Run the assay-appropriate test. Counts take priority when provided."""
    labeled = labels.dropna()
    labeled = labeled.loc[labeled.isin([0, 1, 0.0, 1.0])]
    if counts is not None:
        shared = counts.index.intersection(labeled.index)
        table, transformed = counts_differential_expression(counts.loc[shared], labeled.loc[shared])
        return table, transformed
    shared = expression.index.intersection(labeled.index)
    return array_differential_expression(expression.loc[shared], labeled.loc[shared]), None
