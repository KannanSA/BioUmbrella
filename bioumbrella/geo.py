"""GEO series-matrix and platform-table IO over HTTPS, with a local cache.

Direct NCBI FTP/HTTPS is the default. GEOparse is available as an optional
backend for callers that want the full SOFT family file.
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import re
import shutil
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger("bioumbrella.geo")
USER_AGENT = "bioumbrella/0.1 (research; local transcriptomics pipeline)"

_SYMBOL_COLUMNS = (
    "Gene Symbol",
    "Symbol",
    "ILMN_Gene",
    "GENE_SYMBOL",
    "gene_assignment",
    "Gene symbol",
)


def geo_group(accession: str) -> str:
    """GEO FTP directory for an accession, e.g. GSE277334 -> GSE277nnn."""
    match = re.fullmatch(r"([A-Z]+)(\d+)", accession.strip())
    if not match:
        raise ValueError(f"Not a GEO accession: {accession}")
    prefix, digits = match.group(1), int(match.group(2))
    if digits < 1000:
        return f"{prefix}nnn"
    return f"{prefix}{digits // 1000}nnn"


def series_matrix_url(accession: str) -> str:
    group = geo_group(accession)
    return (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/"
        f"{group}/{accession}/matrix/{accession}_series_matrix.txt.gz"
    )


def platform_soft_url(platform: str) -> str:
    group = geo_group(platform)
    return (
        "https://ftp.ncbi.nlm.nih.gov/geo/platforms/"
        f"{group}/{platform}/soft/{platform}_family.soft.gz"
    )


def download(url: str, dest: Path, timeout: int = 180) -> Path:
    """Download ``url`` to ``dest`` unless a non-empty file is already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        LOGGER.info("cache hit %s", dest)
        return dest
    tmp = dest.with_name(dest.name + ".part")
    if tmp.exists():
        tmp.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    LOGGER.info("downloading %s", url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1 << 20)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    tmp.replace(dest)
    LOGGER.info("saved %s (%d bytes)", dest.name, dest.stat().st_size)
    return dest


def fetch_with_geoparse(accession: str, dest: Path):
    """Optional GEOparse download of the full SOFT family into ``dest``.

    The default pipeline uses series matrices instead. This helper exists so a
    config can opt into GEOparse, and so tests can mock the import boundary.
    """
    import GEOparse

    dest.mkdir(parents=True, exist_ok=True)
    return GEOparse.get_GEO(geo=accession, destdir=str(dest), silent=True)


@dataclass
class SeriesHeader:
    accession: str
    title: str = ""
    summary: str = ""
    platform: str = ""
    series_type: str = ""
    sample_ids: list[str] = field(default_factory=list)
    titles: list[str] = field(default_factory=list)
    characteristics: list[dict[str, str]] = field(default_factory=list)


def _split_geo_line(line: str) -> list[str]:
    return [cell.strip().strip('"') for cell in line.rstrip("\r\n").split("\t")]


def _parse_characteristics(rows: list[list[str]], n_samples: int) -> list[dict[str, str]]:
    """Regroup characteristic cells by key inside each sample.

    Series matrices line characteristics up by order, so a sample that lacks
    one field shifts every later field. Parsing ``key: value`` per sample
    keeps ALT attached to ALT even when the rows are misaligned.
    """
    parsed: list[dict[str, str]] = [{} for _ in range(n_samples)]
    for row in rows:
        for index in range(n_samples):
            cell = row[index] if index < len(row) else ""
            if not cell or ":" not in cell:
                continue
            key, value = cell.split(":", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            bucket = parsed[index]
            if key in bucket:
                bucket[key] = bucket[key] + "|" + value
            else:
                bucket[key] = value
    return parsed


def read_series_header(path: Path) -> SeriesHeader:
    """Read GEO metadata, stopping before the expression table."""
    header = SeriesHeader(accession=path.name.split("_")[0])
    char_rows: list[list[str]] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as handle:
        for line in handle:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Series_title") and not header.title:
                header.title = _split_geo_line(line)[-1]
            elif line.startswith("!Series_summary"):
                text = _split_geo_line(line)[-1]
                header.summary = (header.summary + " " + text).strip()
            elif line.startswith("!Series_platform_id") and not header.platform:
                header.platform = _split_geo_line(line)[-1]
            elif line.startswith("!Series_type") and not header.series_type:
                header.series_type = _split_geo_line(line)[-1]
            elif line.startswith("!Sample_geo_accession"):
                header.sample_ids = _split_geo_line(line)[1:]
            elif line.startswith("!Sample_title"):
                header.titles = _split_geo_line(line)[1:]
            elif line.startswith("!Sample_characteristics"):
                char_rows.append(_split_geo_line(line)[1:])
    n_samples = len(header.sample_ids)
    header.characteristics = _parse_characteristics(char_rows, n_samples)
    if len(header.titles) < n_samples:
        header.titles = header.titles + [""] * (n_samples - len(header.titles))
    return header


def read_series_expression(path: Path) -> pd.DataFrame | None:
    """Return the series-matrix table as probes x samples, or None if it is empty."""
    opener = gzip.open if str(path).endswith(".gz") else open
    header: list[str] | None = None
    data: dict[str, list[float]] = {}
    ids: list[str] = []
    with opener(path, "rt", errors="replace") as handle:
        started = False
        for line in handle:
            if line.startswith("!series_matrix_table_begin"):
                started = True
                continue
            if not started:
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            cells = _split_geo_line(line)
            if header is None:
                header = cells
                continue
            probe = cells[0]
            if not probe or probe == "ID_REF":
                continue
            width = max(len(header) - 1, 0)
            values: list[float] = []
            for raw in cells[1 : width + 1]:
                if raw in {"", "null", "NA", "NaN", "nan"}:
                    values.append(float("nan"))
                else:
                    try:
                        values.append(float(raw))
                    except ValueError:
                        values.append(float("nan"))
            if len(values) < width:
                values.extend([float("nan")] * (width - len(values)))
            ids.append(probe)
            data[probe] = values
    if header is None or not ids:
        return None
    columns = header[1:]
    frame = pd.DataFrame.from_dict(data, orient="index", columns=columns)
    frame.index.name = "probe_id"
    # Duplicate probe ids: keep the first occurrence's row position via groupby.
    if frame.index.has_duplicates:
        frame = frame.groupby(level=0).first()
    return frame


def metadata_frame(header: SeriesHeader, dataset_id: str) -> pd.DataFrame:
    rows = []
    for index, sample_id in enumerate(header.sample_ids):
        row: dict[str, str] = {
            "sample_id": sample_id,
            "geo_accession": sample_id,
            "title": header.titles[index] if index < len(header.titles) else "",
            "dataset_id": dataset_id,
        }
        row.update(header.characteristics[index] if index < len(header.characteristics) else {})
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.set_index("sample_id", drop=False)


def _choose_symbol_column(header: list[str]) -> int:
    lookup = {name.strip(): index for index, name in enumerate(header)}
    for name in _SYMBOL_COLUMNS:
        if name in lookup:
            return lookup[name]
    lowered = {name.strip().casefold(): index for index, name in enumerate(header)}
    for name in _SYMBOL_COLUMNS:
        if name.casefold() in lowered:
            return lowered[name.casefold()]
    raise ValueError(
        "Platform table has no gene-symbol column. Header starts: " + ", ".join(header[:12])
    )


def clean_gene_symbol(symbol: str) -> str:
    text = str(symbol).strip()
    if "///" in text:
        text = text.split("///")[0].strip()
    if "//" in text:
        text = text.split("//")[0].strip()
    return text


def is_usable_gene_symbol(symbol: str) -> bool:
    text = clean_gene_symbol(symbol)
    if not text or text.lower() in {"---", "na", "nan", "null", "none"}:
        return False
    lowered = text.lower()
    if lowered.startswith(("ercc", "affx", "norm_")) or "control" in lowered:
        return False
    return re.fullmatch(r"[A-Za-z][A-Za-z0-9.\-]*", text) is not None


def parse_platform_table(text: str) -> dict[str, str]:
    """Parse a GPL SOFT fragment into probe id -> gene symbol."""
    mapping: dict[str, str] = {}
    started = False
    symbol_index: int | None = None
    for line in text.splitlines():
        line = line.rstrip("\r")
        if line.startswith("!platform_table_begin"):
            started = True
            continue
        if line.startswith("!platform_table_end"):
            break
        if not started or not line or line.startswith("!"):
            continue
        cells = line.split("\t")
        if symbol_index is None:
            if cells[0].strip() not in {"ID", '"ID"'}:
                continue
            symbol_index = _choose_symbol_column([cell.strip().strip('"') for cell in cells])
            continue
        probe = cells[0].strip().strip('"')
        if symbol_index >= len(cells):
            continue
        symbol = clean_gene_symbol(cells[symbol_index])
        if probe and is_usable_gene_symbol(symbol):
            mapping[probe] = symbol
    return mapping


def download_platform_map(platform: str, dest: Path, max_bytes: int = 400_000_000) -> Path:
    """Stream a GPL family SOFT file and stop at the end of the platform table.

    Family SOFT files also contain every sample ever submitted to the platform
    and can be several gigabytes. The annotation table is at the front, so the
    download is aborted once ``!platform_table_end`` is seen.
    """
    if dest.exists() and dest.stat().st_size > 0:
        LOGGER.info("cache hit %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = platform_soft_url(platform)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    decoder = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    pending = ""
    raw = 0
    started = False
    symbol_index: int | None = None
    tmp = dest.with_name(dest.name + ".part")
    LOGGER.info("streaming platform annotation %s", platform)
    try:
        with urllib.request.urlopen(request, timeout=180) as response, tmp.open("w") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["probe_id", "gene_symbol"])
            seen: set[str] = set()
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                raw += len(chunk)
                if raw // (5 << 20) != (raw - len(chunk)) // (5 << 20):
                    LOGGER.info("platform %s: read %d MB", platform, raw // (1 << 20))
                pending += decoder.decompress(chunk).decode("utf-8", "replace")
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    line = line.rstrip("\r")
                    if line.startswith("!platform_table_begin"):
                        started = True
                        continue
                    if line.startswith("!platform_table_end"):
                        tmp.replace(dest)
                        LOGGER.info("platform %s: %d probe mappings", platform, len(seen))
                        return dest
                    if not started or not line or line.startswith("!"):
                        continue
                    cells = line.split("\t")
                    if symbol_index is None:
                        if cells[0].strip().strip('"') != "ID":
                            continue
                        symbol_index = _choose_symbol_column(
                            [cell.strip().strip('"') for cell in cells]
                        )
                        continue
                    probe = cells[0].strip().strip('"')
                    if symbol_index >= len(cells) or probe in seen:
                        continue
                    symbol = clean_gene_symbol(cells[symbol_index])
                    if is_usable_gene_symbol(symbol):
                        writer.writerow([probe, symbol])
                        seen.add(probe)
                if raw > max_bytes:
                    raise RuntimeError(
                        f"Platform table for {platform} exceeded {max_bytes} bytes "
                        "before !platform_table_end"
                    )
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    if tmp.exists():
        tmp.unlink()
    raise RuntimeError(f"Platform SOFT for {platform} ended before the annotation table")


def load_platform_map(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path, sep="\t", dtype=str)
    mapping = {}
    for probe, symbol in zip(frame["probe_id"], frame["gene_symbol"]):
        if isinstance(probe, str) and isinstance(symbol, str) and is_usable_gene_symbol(symbol):
            mapping[probe] = clean_gene_symbol(symbol)
    return mapping


def read_delimited(path: Path) -> pd.DataFrame:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as handle:
        first = handle.readline()
    separator = "\t" if first.count("\t") >= first.count(",") else ","
    frame = pd.read_csv(path, sep=separator, index_col=0)
    frame.index = frame.index.astype(str)
    frame.columns = frame.columns.astype(str)
    return frame


def _alnum(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(value)).upper()


def _sample_keys(sample_id: str, title: str) -> set[str]:
    keys = {str(sample_id), str(title), _alnum(sample_id), _alnum(title)}
    stripped = {_strip_outcome(key) for key in keys}
    return {key for key in keys | stripped if key}


def _strip_outcome(value: str) -> str:
    return re.sub(r"(EAD|NF)$", "", value)


def align_count_matrix(counts: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Orient a count table to genes x samples and rename columns to sample ids.

    GEO supplementary counts often use library names (``LUT005L1``) while the
    series matrix uses titles (``LUT005_L1_EAD``). Matching ignores punctuation
    and a trailing outcome token.
    """
    sample_ids = metadata["sample_id"].astype(str).tolist()
    titles = metadata["title"].astype(str).tolist() if "title" in metadata.columns else [""] * len(sample_ids)
    key_to_sample: dict[str, str] = {}
    for sample_id, title in zip(sample_ids, titles):
        for key in _sample_keys(sample_id, title):
            key_to_sample.setdefault(key, sample_id)

    def hits(labels: list[str]) -> int:
        found = 0
        for label in labels:
            if label in key_to_sample or _alnum(label) in key_to_sample or _strip_outcome(_alnum(label)) in key_to_sample:
                found += 1
        return found

    if hits(list(counts.columns)) < hits(list(counts.index.astype(str))):
        counts = counts.T

    rename: dict[str, str] = {}
    for column in counts.columns:
        sample = (
            key_to_sample.get(str(column))
            or key_to_sample.get(_alnum(column))
            or key_to_sample.get(_strip_outcome(_alnum(column)))
        )
        if sample is not None:
            rename[column] = sample
    matched = counts.rename(columns=rename)
    matched = matched.loc[:, [column for column in matched.columns if column in set(sample_ids)]]
    matched = matched.loc[:, ~matched.columns.duplicated()]
    if matched.shape[1] == 0:
        raise ValueError("Count matrix columns did not match any sample ids or titles")
    return matched


def read_local_metadata(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "sample_id" not in frame.columns:
        raise ValueError(f"{path} is missing sample_id")
    frame["sample_id"] = frame["sample_id"].astype(str)
    mask = ~frame["sample_id"].str.startswith("EXAMPLE")
    dropped = int((~mask).sum())
    if dropped:
        LOGGER.info("dropped %d EXAMPLE template rows from %s", dropped, path.name)
    frame = frame.loc[mask].copy()
    if "patient_id" not in frame.columns:
        frame["patient_id"] = frame["sample_id"]
    frame["patient_id"] = frame["patient_id"].astype(str)
    return frame.set_index("sample_id", drop=False)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
