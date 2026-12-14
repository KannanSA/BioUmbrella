"""Command line: bioumbrella fetch|preprocess|de|train|evaluate|report|run."""

from __future__ import annotations

import argparse
import logging

from bioumbrella import DISCLAIMER, __version__
from bioumbrella.config import load_config
from bioumbrella.fetch import fetch_all
from bioumbrella.pipeline import run_all, run_de, run_evaluate, run_preprocess, run_report, run_train


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        prog="bioumbrella",
        description="Bio Umbrella local transcriptomics pipeline. " + DISCLAIMER,
    )
    parser.add_argument("--version", action="version", version=f"bioumbrella {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("fetch", "Download series matrices and small supplementary files into data/raw"),
        ("preprocess", "Map probes, normalise, run QC, and correct batch"),
        ("de", "Differential expression and gene-set enrichment"),
        ("train", "Grouped nested cross-validation and model artefacts"),
        ("evaluate", "AUC with a patient-level bootstrap confidence interval"),
        ("report", "Write a self-contained HTML report"),
        ("run", "Run fetch, preprocess, de, train, evaluate, and report"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", required=True, help="Path to a YAML config")
    args = parser.parse_args(argv)
    print(DISCLAIMER)
    cfg = load_config(args.config)
    if args.command == "fetch":
        fetch_all(cfg)
    elif args.command == "preprocess":
        run_preprocess(cfg)
    elif args.command == "de":
        run_de(cfg)
    elif args.command == "train":
        run_train(cfg)
    elif args.command == "evaluate":
        run_evaluate(cfg)
    elif args.command == "report":
        run_report(cfg)
    elif args.command == "run":
        run_all(cfg)
    else:
        parser.error(f"Unknown command {args.command}")
    return 0
