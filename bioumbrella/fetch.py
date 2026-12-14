"""Download GEO series matrices, small supplementary tables, and platform maps."""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import urlparse

from bioumbrella.config import raw_dir
from bioumbrella.geo import (
    download,
    download_platform_map,
    fetch_with_geoparse,
    metadata_frame,
    read_series_header,
    series_matrix_url,
    write_json,
)
from bioumbrella.pathways import GENESET_URLS, ensure_genesets

LOGGER = logging.getLogger("bioumbrella.fetch")


def _dataset_dir(cfg: dict, dataset: dict) -> Path:
    name = dataset.get("accession") or dataset.get("id") or "local"
    return raw_dir(cfg) / str(name)


def _filename(url: str) -> str:
    return Path(urlparse(url).path).name


def fetch_dataset(cfg: dict, dataset: dict) -> dict:
    """Cache one dataset. Large RAW archives are recorded and skipped."""
    accession = dataset.get("accession")
    directory = _dataset_dir(cfg, dataset)
    directory.mkdir(parents=True, exist_ok=True)
    record: dict = {
        "id": dataset.get("id") or accession,
        "accession": accession,
        "files": [],
        "skipped": [],
    }
    if dataset.get("backend") == "geoparse" and accession:
        fetch_with_geoparse(accession, directory)
        record["files"].append({"path": str(directory), "backend": "geoparse"})
        return record

    matrix_path = None
    if accession and dataset.get("series_matrix", True):
        matrix_path = directory / f"{accession}_series_matrix.txt.gz"
        download(series_matrix_url(accession), matrix_path)
        record["files"].append({"path": str(matrix_path), "url": series_matrix_url(accession)})
        header = read_series_header(matrix_path)
        metadata = metadata_frame(header, accession)
        metadata_path = directory / "sample_metadata.csv"
        metadata.to_csv(metadata_path, index=False)
        record["files"].append({"path": str(metadata_path), "kind": "metadata"})
        record["n_samples"] = int(len(header.sample_ids))
        record["platform"] = header.platform
        record["title"] = header.title
        assay = str(dataset.get("assay", "")).lower()
        if assay == "microarray" and header.platform:
            gene_map = raw_dir(cfg) / "platforms" / f"{header.platform}_genes.tsv"
            download_platform_map(header.platform, gene_map)
            record["files"].append({"path": str(gene_map), "kind": "platform"})

    max_mb = float(dataset.get("max_download_mb", cfg.get("max_download_mb", 80)))
    for item in dataset.get("supplementary") or []:
        url = item["url"] if isinstance(item, dict) else str(item)
        dest = directory / _filename(url)
        # Size is not known until the download starts. Config can set bytes.
        declared = None
        if isinstance(item, dict) and item.get("bytes"):
            declared = float(item["bytes"])
        if declared is not None and declared > max_mb * 1_000_000:
            record["skipped"].append({"url": url, "reason": f"larger than {max_mb} MB"})
            continue
        download(url, dest)
        record["files"].append({"path": str(dest), "url": url, "role": item.get("role") if isinstance(item, dict) else "supplementary"})

    raw_archive = dataset.get("raw_archive") or {}
    if raw_archive.get("url"):
        if raw_archive.get("download"):
            download(raw_archive["url"], directory / _filename(raw_archive["url"]))
        else:
            record["skipped"].append(
                {
                    "url": raw_archive["url"],
                    "reason": "RAW archive is not downloaded unless raw_archive.download is true",
                    "bytes": raw_archive.get("bytes"),
                }
            )

    local_matrix = dataset.get("local_matrix")
    local_metadata = dataset.get("local_metadata")
    if local_matrix or local_metadata:
        for label, value in (("matrix", local_matrix), ("metadata", local_metadata)):
            if not value:
                continue
            path = Path(value)
            if not path.is_absolute():
                path = Path.cwd() / path
            if path.exists():
                record["files"].append({"path": str(path), "kind": label})
            elif dataset.get("optional"):
                record["skipped"].append({"path": str(path), "reason": "optional local file is missing"})
            else:
                raise FileNotFoundError(
                    f"Local {label} for {record['id']} was not found at {path}. "
                    "See templates/sample_metadata.csv and the README."
                )
    return record


def fetch_all(cfg: dict) -> dict:
    records = [fetch_dataset(cfg, dataset) for dataset in cfg.get("datasets", [])]
    libraries = (cfg.get("pathways") or {}).get("libraries") or ["hallmark", "reactome"]
    if cfg.get("kind") != "catalog":
        ensure_genesets(raw_dir(cfg) / "genesets", list(libraries))
    manifest = {"name": cfg.get("name"), "datasets": records, "geneset_libraries": list(GENESET_URLS)}
    write_json(raw_dir(cfg) / "fetch_manifest.json", manifest)
    return manifest
