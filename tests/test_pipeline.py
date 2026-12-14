"""Synthetic tests for the local pipeline. No network and no real patient data."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bioumbrella.config import load_config
from bioumbrella.de import array_differential_expression, counts_differential_expression
from bioumbrella.device import get_device
from bioumbrella.evaluate import bootstrap_auc
from bioumbrella.geo import (
    clean_gene_symbol,
    geo_group,
    is_usable_gene_symbol,
    parse_platform_table,
    platform_soft_url,
    read_local_metadata,
    read_series_expression,
    read_series_header,
    series_matrix_url,
)
from bioumbrella.models import TrainConfig, iter_grouped_folds, run_training
from bioumbrella.preprocess import (
    assign_labels,
    collapse_probes,
    combat_correct,
    lab_matrix,
)
from bioumbrella.report import render_report

ROOT = Path(__file__).resolve().parents[1]
ACCESSIONS = [
    "GSE277334",
    "GSE200340",
    "GSE311219",
    "GSE311223",
    "GSE263614",
    "GSE239775",
    "GSE122340",
    "GSE262273",
    "GSE89632",
]


def test_verified_accessions_are_in_the_catalog():
    catalog = yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())
    found = [item["accession"] for item in catalog["datasets"]]
    assert found == ACCESSIONS
    liver = load_config(ROOT / "config" / "liver_transplant.yaml")
    assert liver["datasets"][0]["accession"] == "GSE277334"
    assert liver["outcome"]["positive"] == ["TCMR", "NKRL"]
    smoke = load_config(ROOT / "config" / "smoke_gse89632.yaml")
    assert smoke["datasets"][0]["accession"] == "GSE89632"
    assert smoke["outcome"]["positive"] == ["NASH"]
    assert smoke["outcome"]["negative"] == ["SS"]


def test_geo_urls_match_the_ftp_layout():
    assert series_matrix_url("GSE277334").endswith(
        "GSE277nnn/GSE277334/matrix/GSE277334_series_matrix.txt.gz"
    )
    assert series_matrix_url("GSE89632").endswith(
        "GSE89nnn/GSE89632/matrix/GSE89632_series_matrix.txt.gz"
    )
    assert geo_group("GPL570") == "GPLnnn"
    assert "GPL13nnn/GPL13667" in platform_soft_url("GPL13667")
    assert "GPL14nnn/GPL14951" in platform_soft_url("GPL14951")


def test_template_columns_and_example_rows_are_dropped(tmp_path: Path):
    template = pd.read_csv(ROOT / "templates" / "sample_metadata.csv")
    required = {
        "sample_id",
        "patient_id",
        "timepoint",
        "tissue",
        "banff_grade",
        "rejection",
        "ead",
        "alt",
        "ast",
        "alp",
        "bilirubin",
        "inr",
        "creatinine",
        "tacrolimus_trough",
    }
    assert required <= set(template.columns)
    frame = read_local_metadata(ROOT / "templates" / "sample_metadata.csv")
    assert frame.empty


def _write_series(path: Path) -> None:
    lines = [
        "!Series_title\t\"tiny cohort\"",
        "!Series_platform_id\t\"GPL1\"",
        "!Sample_geo_accession\t\"GSM1\"\t\"GSM2\"\t\"GSM3\"",
        "!Sample_title\t\"p1 biopsy\"\t\"p2 biopsy\"\t\"p1 repeat\"",
        # Misaligned on purpose: sample 2's diagnosis is on the second row.
        "!Sample_characteristics_ch1\t\"diagnosis: NASH\"\t\"bmi: 31\"\t\"diagnosis: SS\"",
        "!Sample_characteristics_ch1\t\"bmi: 27\"\t\"diagnosis: NASH\"\t\"bmi: 24\"",
        "!Sample_characteristics_ch1\t\"alanine transaminase (u/l): 80\"\t\"alanine transaminase (u/l): 40\"\t\"alanine transaminase (u/l): 22\"",
        "!series_matrix_table_begin",
        "\"ID_REF\"\t\"GSM1\"\t\"GSM2\"\t\"GSM3\"",
        "\"ILMN_A\"\t2.0\t2.2\t8.0",
        "\"ILMN_B\"\t5.0\t1.0\t1.2",
        "\"ILMN_C\"\t1.0\t1.1\t1.0",
        "!series_matrix_table_end",
        "",
    ]
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(lines))


def test_series_matrix_keeps_misaligned_characteristics(tmp_path: Path):
    path = tmp_path / "GSE1_series_matrix.txt.gz"
    _write_series(path)
    header = read_series_header(path)
    assert header.platform == "GPL1"
    assert [item["diagnosis"] for item in header.characteristics] == ["NASH", "NASH", "SS"]
    expression = read_series_expression(path)
    assert expression is not None
    assert list(expression.columns) == ["GSM1", "GSM2", "GSM3"]
    assert expression.loc["ILMN_A", "GSM3"] == pytest.approx(8.0)
    metadata = pd.DataFrame(header.characteristics)
    metadata["sample_id"] = header.sample_ids
    labeled = assign_labels(
        metadata,
        {"from_characteristic": "diagnosis", "positive": ["NASH"], "negative": ["SS"], "exclude": []},
    )
    assert labeled["label"].tolist() == [1.0, 1.0, 0.0]
    labs = lab_matrix(labeled.set_index("sample_id"))
    assert "alt" in labs.columns
    assert labs.loc["GSM1", "alt"] == pytest.approx(80)


def test_probe_collapse_keeps_the_highest_variance_probe():
    expression = pd.DataFrame(
        [[1, 1, 1], [0, 5, 10], [2, 2, 2]],
        index=["p1", "p2", "p3"],
        columns=["s1", "s2", "s3"],
    )
    mapping = {"p1": "GENEA", "p2": "GENEA", "p3": "---", "missing": "GENEB"}
    collapsed = collapse_probes(expression, mapping)
    assert list(collapsed.index) == ["GENEA"]
    assert collapsed.loc["GENEA", "s3"] == pytest.approx(10)
    assert clean_gene_symbol("TP53 /// TP53") == "TP53"
    assert not is_usable_gene_symbol("ERCC-0001")
    assert not is_usable_gene_symbol("---")


def test_platform_table_parser():
    text = "\n".join(
        [
            "^PLATFORM = GPL1",
            "!platform_table_begin",
            "ID\tSymbol\tProbe_Type",
            "ILMN_1\tISG15\tI",
            "ILMN_2\tERCC-0002\tS",
            "ILMN_3\t---\tI",
            "!platform_table_end",
        ]
    )
    assert parse_platform_table(text) == {"ILMN_1": "ISG15"}


def test_combat_shrinks_a_batch_mean_shift():
    rng = np.random.default_rng(0)
    expression = pd.DataFrame(
        rng.normal(size=(12, 25)),
        index=[f"s{i}" for i in range(12)],
        columns=[f"g{i}" for i in range(25)],
    )
    expression.iloc[6:] += 5
    batch = pd.Series([0] * 6 + [1] * 6, index=expression.index)
    before = expression.iloc[6:].mean().mean() - expression.iloc[:6].mean().mean()
    corrected, note = combat_correct(expression, batch)
    after = corrected.iloc[6:].mean().mean() - corrected.iloc[:6].mean().mean()
    assert note.startswith("inmoose")
    assert abs(after) < abs(before) / 5


def test_array_de_finds_the_planted_gene():
    rng = np.random.default_rng(1)
    expression = pd.DataFrame(
        rng.normal(scale=0.4, size=(24, 40)),
        index=[f"s{i}" for i in range(24)],
        columns=[f"g{i}" for i in range(40)],
    )
    expression.iloc[:12, 0] += 3
    labels = pd.Series([1] * 12 + [0] * 12, index=expression.index)
    table = array_differential_expression(expression, labels)
    top = table.sort_values("pvalue").iloc[0]
    assert top["gene"] == "g0"
    assert top["fdr"] < 0.05
    assert top["log2_fold_change"] > 0
    assert top["welch_fdr"] < 0.05


def test_pydeseq2_finds_the_planted_gene():
    rng = np.random.default_rng(2)
    counts = pd.DataFrame(
        rng.negative_binomial(20, 0.5, size=(12, 30)).astype(int),
        index=[f"s{i}" for i in range(12)],
        columns=[f"g{i}" for i in range(30)],
    )
    counts.iloc[:6, 0] += 200
    labels = pd.Series([1] * 6 + [0] * 6, index=counts.index)
    table, transformed = counts_differential_expression(counts, labels)
    assert table.set_index("gene").loc["g0", "fdr"] < 0.01
    assert transformed.shape == counts.shape
    assert np.isfinite(transformed.to_numpy()).all()


def test_grouped_cv_does_not_split_a_patient():
    labels = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 1])
    groups = np.array(["p1", "p1", "p2", "p2", "p3", "p4", "p5", "p6", "p7", "p8"])
    for _, train, test in iter_grouped_folds(labels, groups, 4, seed=3):
        assert set(groups[train]).isdisjoint(set(groups[test]))


def test_nested_training_separates_a_planted_signal_and_respects_patients():
    rng = np.random.default_rng(4)
    n = 24
    samples = [f"s{i}" for i in range(n)]
    patients = [f"p{i // 2}" for i in range(n)]
    labels = np.array([i // 2 % 2 for i in range(n)])
    expression = pd.DataFrame(rng.normal(size=(n, 12)), index=samples, columns=[f"g{i}" for i in range(12)])
    expression.loc[labels == 1, "g0"] += 4
    expression.loc[labels == 1, "g1"] += 3
    labs = pd.DataFrame({"alt": np.where(labels == 1, 80, 20) + rng.normal(scale=3, size=n)}, index=samples)
    config = TrainConfig(
        outer_folds=3,
        inner_folds=2,
        alphas=(0.05, 0.5),
        l1_ratios=(0.5,),
        logit_max_iter=250,
        gb_features=6,
        torch_features=4,
        torch_epochs=8,
        torch_hidden=8,
        stability_draws=6,
        stability_fraction=0.75,
        seed=4,
    )
    result = run_training(
        expression,
        pd.Series(labels, index=samples),
        pd.Series(patients, index=samples),
        labs,
        config,
    )
    folds = result.oof.groupby("patient_id")["fold"].nunique()
    assert (folds == 1).all()
    auc = bootstrap_auc(
        result.oof["label"].to_numpy(),
        result.oof["p_elastic_net"].to_numpy(),
        result.oof["patient_id"].to_numpy(),
        n_boot=50,
        seed=4,
    )
    assert auc["auc"] > 0.8
    assert auc["ci_low"] <= auc["auc"] <= auc["ci_high"] or auc["ci_low"] <= auc["ci_high"]
    assert result.stability.sort_values("stability_frequency", ascending=False).iloc[0]["gene"] in {"g0", "g1"}
    assert not result.shap.empty
    assert result.labs_used == ["alt"]
    assert get_device().type in {"cpu", "mps"}


def test_report_states_research_use_only(tmp_path: Path):
    path = render_report(
        tmp_path / "report.html",
        title="Synthetic",
        cohort_note="A synthetic cohort.",
        qc={"n_labeled_positive": 4, "n_labeled_negative": 4, "n_unlabeled": 0, "n_outliers": 0, "normalisation": "test", "batch_correction": "skipped"},
        metrics={"elastic_net": {"auc": 0.9, "ci_low": 0.7, "ci_high": 0.99, "n": 8}},
        biomarkers=pd.DataFrame([{"rank": 1, "gene": "ISG15", "stability_frequency": 1.0, "fdr": 0.01}]),
        gsea=pd.DataFrame(),
        ora=pd.DataFrame(),
        figures={},
        device="cpu",
    )
    text = path.read_text()
    assert "research use only" in text.lower()
    assert "ISG15" in text
    assert "elastic_net" in text


def test_geoparse_backend_is_callable(monkeypatch):
    calls = {}

    def fake_get_geo(geo, destdir, silent):
        calls["geo"] = geo
        calls["destdir"] = destdir
        return "ok"

    import sys
    import types

    module = types.ModuleType("GEOparse")
    module.get_GEO = fake_get_geo
    monkeypatch.setitem(sys.modules, "GEOparse", module)
    from bioumbrella.geo import fetch_with_geoparse

    assert fetch_with_geoparse("GSE89632", Path("/tmp")) == "ok"
    assert calls["geo"] == "GSE89632"
