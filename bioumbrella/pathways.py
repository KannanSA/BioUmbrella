"""ORA and preranked GSEA with cached Hallmark and Reactome gene sets."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from bioumbrella.geo import download


def _worker_count() -> int:
    return max(1, int(os.cpu_count() or 1))

LOGGER = logging.getLogger("bioumbrella.pathways")

GENESET_URLS = {
    "hallmark": (
        "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020"
    ),
    "reactome": (
        "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022"
    ),
}


def read_gmt(path: Path) -> dict[str, list[str]]:
    library: dict[str, list[str]] = {}
    with path.open() as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            genes = [gene for gene in parts[2:] if gene]
            if genes:
                library[parts[0]] = genes
    return library


def ensure_genesets(directory: Path, names: list[str]) -> dict[str, dict[str, list[str]]]:
    directory.mkdir(parents=True, exist_ok=True)
    libraries = {}
    for name in names:
        key = name.strip().lower()
        if key not in GENESET_URLS:
            LOGGER.warning("Unknown gene-set library %s", name)
            continue
        dest = directory / f"{key}.gmt"
        if not dest.exists():
            try:
                download(GENESET_URLS[key], dest)
            except Exception as exc:
                LOGGER.warning("Could not download %s gene sets: %s", key, exc)
                continue
        libraries[key] = read_gmt(dest)
    return libraries


def _rank_frame(de: pd.DataFrame) -> pd.DataFrame:
    frame = de.dropna(subset=["pvalue", "log2_fold_change"]).copy()
    pvalues = frame["pvalue"].clip(lower=1e-300)
    frame["score"] = np_sign(frame["log2_fold_change"]) * (-np_log10(pvalues))
    ranked = frame[["gene", "score"]].drop_duplicates("gene")
    return ranked.sort_values("score", ascending=False)


def np_sign(series: pd.Series) -> pd.Series:
    import numpy as np

    return pd.Series(np.sign(series.to_numpy(dtype=float)), index=series.index)


def np_log10(series: pd.Series) -> pd.Series:
    import numpy as np

    return pd.Series(np.log10(series.to_numpy(dtype=float)), index=series.index)


def run_pathways(
    de: pd.DataFrame,
    libraries: dict[str, dict[str, list[str]]],
    fdr: float = 0.1,
    permutations: int = 200,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preranked GSEA and over-representation on the DE table."""
    import gseapy as gp

    empty_gsea = pd.DataFrame()
    empty_ora = pd.DataFrame()
    if de.empty or not libraries:
        return empty_gsea, empty_ora
    ranked = _rank_frame(de)
    background = ranked["gene"].astype(str).tolist()
    gsea_frames = []
    ora_frames = []
    significant = de.loc[de["fdr"].fillna(1) <= fdr, "gene"].astype(str).tolist()
    if len(significant) < 5:
        significant = de.nsmallest(min(100, len(de)), "pvalue")["gene"].astype(str).tolist()
    for name, gene_sets in libraries.items():
        try:
            prerank = gp.prerank(
                rnk=ranked,
                gene_sets=gene_sets,
                outdir=None,
                permutation_num=permutations,
                min_size=5,
                max_size=500,
                threads=_worker_count(),
                no_plot=True,
                seed=seed,
                verbose=False,
            )
            table = prerank.res2d.copy()
            table.insert(0, "library", name)
            gsea_frames.append(table)
        except Exception as exc:
            LOGGER.warning("GSEA failed for %s: %s", name, exc)
        try:
            ora = gp.enrich(
                gene_list=significant,
                gene_sets=gene_sets,
                background=background,
                outdir=None,
                cutoff=1,
                no_plot=True,
                verbose=False,
            )
            table = ora.res2d.copy()
            table.insert(0, "library", name)
            ora_frames.append(table)
        except Exception as exc:
            LOGGER.warning("ORA failed for %s: %s", name, exc)
    gsea = pd.concat(gsea_frames, ignore_index=True) if gsea_frames else empty_gsea
    ora_table = pd.concat(ora_frames, ignore_index=True) if ora_frames else empty_ora
    return gsea, ora_table
