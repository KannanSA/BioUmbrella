"""YAML config loading. Paths are relative to the working directory (the repo root)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open() as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} must be a YAML mapping")
    cfg["_config_path"] = str(path.resolve())
    cfg.setdefault("name", path.stem)
    cfg.setdefault("kind", "workflow")
    cfg.setdefault("seed", 7)
    cfg.setdefault("raw_dir", "data/raw")
    cfg.setdefault("results_dir", f"results/{cfg['name']}")
    cfg.setdefault("max_download_mb", 80)
    cfg.setdefault("research_use_only", True)
    cfg.setdefault("datasets", [])
    return cfg


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def raw_dir(cfg: dict[str, Any]) -> Path:
    return resolve_path(cfg["raw_dir"])


def results_dir(cfg: dict[str, Any]) -> Path:
    path = resolve_path(cfg["results_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def section(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    value = cfg.get(name) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Config section {name!r} must be a mapping")
    return value
