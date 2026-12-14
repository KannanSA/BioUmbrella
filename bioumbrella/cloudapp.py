"""Website for the public-data demo, plus an authenticated Cloud Run rerun hook.

Aggregate results are baked into web/demo. Sample matrices stay out of the image.
A rerun executes only the two checked-in workflow configs, and only when
BIOUMBRELLA_RUN_TOKEN is set. Apple MPS is not available on Cloud Run; the
deployed job uses the vCPUs configured in deploy/gcp/deploy.sh.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from bioumbrella import DISCLAIMER
from bioumbrella import billing as billing_mod
from bioumbrella.customer_analyze import start_analysis_async
from bioumbrella.customer_store import (
    MAX_REQUEST_BYTES,
    auth_job,
    job_dir,
    price_pence,
    public_job,
    read_status,
    save_upload,
    validate_job_id,
)
from bioumbrella.online import learn as online_learn
from bioumbrella.online import score as online_score

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
DEMO = WEB / "demo"
STATIC = WEB / "static"

COHORTS = {
    "liver": ROOT / "config" / "liver_transplant.yaml",
    "smoke": ROOT / "config" / "smoke_gse89632.yaml",
}

# Mirrored from config/datasets.yaml so the slim web image needs no YAML parser.
PUBLIC_CATALOG = (
    ("GSE277334", "liver biopsy", "763", "Rejection archetypes NR / TCMR / Injury / NKRL"),
    ("GSE200340", "whole blood", "185", "Paediatric LT time-points (no public rejection label)"),
    ("GSE311219", "liver tissue", "96", "EAD 36 vs NF 60 small RNA"),
    ("GSE311223", "perfusate", "161", "EAD 49 vs NF 112 small RNA"),
    ("GSE263614", "liver", "206", "Normothermic machine perfusion time course"),
    ("GSE239775", "whole blood", "1,177", "Cirrhosis / ACLF gene score cohort"),
    ("GSE122340", "liver", "178", "Biliary atresia vs normal"),
    ("GSE262273", "serum/plasma", "130", "cfDNA methylation (expression models skip)"),
    ("GSE89632", "liver biopsy", "63", "NASH vs steatosis with labs in matrix"),
)

_job_lock = threading.Lock()
_job = {"state": "idle", "cohort": None, "detail": ""}


def load_cohort(cohort_id: str) -> dict:
    path = DEMO / f"{cohort_id}.json"
    if cohort_id not in COHORTS or not path.is_file():
        raise KeyError(cohort_id)
    return json.loads(path.read_text())


def list_cohorts() -> list[dict]:
    summaries = []
    for cohort_id in COHORTS:
        payload = load_cohort(cohort_id)
        summaries.append(
            {
                "id": payload["id"],
                "title": payload["title"],
                "accession": payload["accession"],
                "endpoint": payload["endpoint"],
            }
        )
    return summaries


def _fmt(value, digits=3) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if value is None:
        return "—"
    return str(value)


def _esc(value) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _metric_block(name: str, values: dict) -> str:
    return (
        "<article><span class='label'>{name}</span><strong>{auc}</strong>"
        "<small>95% CI {low}–{high}</small></article>"
    ).format(
        name=_esc(name.replace("_", " ")),
        auc=_esc(_fmt(values.get("auc"))),
        low=_esc(_fmt(values.get("ci_low"))),
        high=_esc(_fmt(values.get("ci_high"))),
    )


def _gene_rows(cohort: dict, limit: int = 12) -> str:
    rows = []
    for row in (cohort.get("biomarkers") or [])[:limit]:
        rows.append(
            "<tr><td>{gene}</td><td>{freq}</td><td>{coef}</td><td>{lfc}</td><td>{fdr}</td></tr>".format(
                gene=_esc(row.get("gene")),
                freq=_esc(_fmt(row.get("stability_frequency"), 2)),
                coef=_esc(_fmt(row.get("mean_coefficient"), 3)),
                lfc=_esc(_fmt(row.get("log2_fold_change"), 2)),
                fdr=_esc(_fmt(row.get("fdr"), 3)),
            )
        )
    return "".join(rows)


def _pathway_rows(cohort: dict, limit: int = 6) -> str:
    rows = []
    for row in (cohort.get("pathways") or [])[:limit]:
        rows.append(
            "<tr><td>{lib}</td><td>{term}</td><td>{nes}</td><td>{fdr}</td></tr>".format(
                lib=_esc(row.get("library")),
                term=_esc(row.get("Term")),
                nes=_esc(_fmt(row.get("NES"), 2)),
                fdr=_esc(_fmt(row.get("FDR q-val"), 3)),
            )
        )
    return "".join(rows)


def _catalog_rows() -> str:
    rows = []
    for accession, tissue, n_samples, phenotype in PUBLIC_CATALOG:
        rows.append(
            "<tr><td><code>{acc}</code></td><td>{tissue}</td><td>{n}</td><td>{pheno}</td></tr>".format(
                acc=_esc(accession),
                tissue=_esc(tissue),
                n=_esc(n_samples),
                pheno=_esc(phenotype),
            )
        )
    return "".join(rows)


def _figure_strip(cohort_id: str, cohort: dict, preferred: tuple[str, ...]) -> str:
    available = set(cohort.get("figures") or [])
    chosen = [name for name in preferred if name in available][:4]
    if not chosen:
        chosen = list(available)[:4]
    parts = []
    for name in chosen:
        label = name.replace("_", " ").removesuffix(".png")
        parts.append(
            "<figure><img src='/static/{cid}/{name}' alt='{label}' loading='lazy'/>"
            "<figcaption>{label}</figcaption></figure>".format(
                cid=_esc(cohort_id),
                name=_esc(name),
                label=_esc(label),
            )
        )
    return f"<div class='figure-strip'>{''.join(parts)}</div>"


def _cohort_panel(cohort_id: str) -> str:
    cohort = load_cohort(cohort_id)
    qc = cohort.get("qc") or {}
    metrics = cohort.get("metrics") or {}
    lead = metrics.get("gradient_boosting") or metrics.get("elastic_net") or {}
    preferred = ("roc.png", "volcano.png", "shap.png", "heatmap.png")
    labs = qc.get("labs") or []
    labs_line = ", ".join(_esc(lab) for lab in labs) if labs else "none in public matrix"
    pathway_body = _pathway_rows(cohort)
    pathway_block = ""
    if pathway_body:
        pathway_block = f"""
      <h4>Pathways</h4>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Library</th><th>Term</th><th>NES</th><th>FDR</th></tr></thead>
          <tbody>{pathway_body}</tbody>
        </table>
      </div>
        """
    return f"""
    <article class="cohort reveal" id="{_esc(cohort_id)}">
      <p class="kicker">{_esc(cohort['accession'])}</p>
      <h3>{_esc(cohort['title'])}</h3>
      <p>{_esc(cohort['endpoint'])} {_esc(cohort['note'])}</p>
      <ul class="cohort-meta">
        <li>{_esc(qc.get('n_samples'))} samples</li>
        <li>{_esc(qc.get('n_genes'))} genes</li>
        <li>{_esc(qc.get('n_labeled_positive'))} / {_esc(qc.get('n_labeled_negative'))} labeled</li>
        <li>lead AUC {_esc(_fmt(lead.get('auc')))}</li>
        <li>labs: {labs_line}</li>
        <li>normalisation: {_esc(qc.get('normalisation'))}</li>
      </ul>
      {_figure_strip(cohort_id, cohort, preferred)}
      <h4>Biomarkers</h4>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Gene</th><th>Stability</th><th>Coefficient</th><th>log2 FC</th><th>FDR</th></tr></thead>
          <tbody>{_gene_rows(cohort)}</tbody>
        </table>
      </div>
      {pathway_block}
    </article>
    """


def render_page() -> str:
    liver = load_cohort("liver")
    smoke = load_cohort("smoke")
    liver_metrics = liver.get("metrics") or {}
    smoke_metrics = smoke.get("metrics") or {}
    metric_html = "".join(
        _metric_block(name, values)
        for name, values in liver_metrics.items()
        if isinstance(values, dict)
    )
    smoke_metric_html = "".join(
        _metric_block(name, values)
        for name, values in smoke_metrics.items()
        if isinstance(values, dict)
    )
    lead_genes = ", ".join(
        _esc(row.get("gene")) for row in (liver.get("biomarkers") or [])[:7]
    )
    top_pathway = (liver.get("pathways") or [{}])[0]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<meta name="description" content="Bio Umbrella is a research platform for transcriptomics-first biomarkers in liver transplantation. Research use only."/>
<title>Bio Umbrella</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@280;320;400;420;550&display=swap" rel="stylesheet"/>
<link rel="stylesheet" href="/static/css/site.css"/>
</head>
<body>
<!--
THESIS: Prove that graft fate can be read from expression before clinical labels catch up — refuse the generic AI-drug-discovery collage and the cream biotech brochure.
OWN-WORLD: Soft mint-to-ice laboratory wash, thin Hanken Grotesk, ink ghost buttons, square particle mesh, teal accent; no purple, no cream terracotta, no card-grid hero.
STORY: Visitor understands Bio Umbrella as a transcriptomics engine for liver transplant, believes the public GEO evidence, and moves to the Evidence section.
FIRST VIEWPORT: Full-bleed network hero; brand wordmark as the largest signal; one headline; one supporting sentence; one CTA pair.
FORM: Competitor craft bar (Isomorphic Labs + Delta4) executed as a research-demo landing; seed key n/a (user-pinned references).
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, and DESIGN.md
-->
<a class="skip" href="#evidence">Skip to evidence</a>
<header class="site-nav">
  <div class="shell">
    <a class="brand-mark" href="/" aria-label="Bio Umbrella home"><span>Bio</span><span>Umbrella</span></a>
    <ul class="nav-links">
      <li><a href="#approach">Approach</a></li>
      <li><a href="#platform">Platform</a></li>
      <li><a href="#catalog">Catalog</a></li>
      <li><a href="#evidence">Evidence</a></li>
      <li><a href="#analyze">Analyze</a></li>
      <li><a href="#partner">Partner</a></li>
    </ul>
    <a class="nav-cta" href="#analyze"><span>Analyze data</span><i>→</i></a>
  </div>
</header>

<section class="hero">
  <div class="hero-media" aria-hidden="true">
    <img src="/static/brand/hero-network.jpg" alt=""/>
    <canvas class="hero-particles"></canvas>
  </div>
  <div class="shell">
    <p class="hero-brand">Bio Umbrella</p>
    <h1>Read the graft before rejection writes the chart.</h1>
    <p class="hero-lead">
      We combine transcriptomics, clinical labs, and patient-aware models to surface
      biomarkers for liver transplantation — starting with acute rejection and early allograft dysfunction.
    </p>
    <div class="hero-actions">
      <a class="btn btn-solid" href="#evidence"><span>Explore the evidence</span><i>→</i></a>
      <a class="btn" href="#approach"><span>Our approach</span><i>→</i></a>
    </div>
  </div>
</section>

<section class="band band-tight">
  <div class="shell">
    <p class="disclaimer">{_esc(DISCLAIMER)}</p>
  </div>
</section>

<section class="band" id="problem">
  <div class="shell split">
    <div class="reveal">
      <p class="kicker">Problem</p>
      <h2 class="section-title">Graft fate is written in tissue long before the clinic catches up.</h2>
      <p class="lede">
        Acute rejection and early allograft dysfunction remain hard to anticipate from labs alone.
        Histology arrives late, Banff grades are sparse in public data, and the same patient can
        contribute multiple biopsies that quietly inflate naive cross-validation.
      </p>
    </div>
    <div class="reveal info-stack">
      <div>
        <strong>Rejection signal</strong>
        <p>INTERLIVER molecular archetypes (TCMR, NKRL, Injury, NR) show that expression already partitions graft states — even when Banff grade is absent from the matrix.</p>
      </div>
      <div>
        <strong>EAD and perfusion</strong>
        <p>Day-1 AST thresholds, tissue and perfusate small RNA, and normothermic machine-perfusion time courses give orthogonal views of early graft stress.</p>
      </div>
      <div>
        <strong>Research use only</strong>
        <p>Bio Umbrella is an offline discovery engine and public proof surface. It is not a medical device and must not guide diagnosis or treatment.</p>
      </div>
    </div>
  </div>
</section>

<section class="band band-muted" id="approach">
  <div class="shell split">
    <div class="reveal">
      <p class="kicker">Approach</p>
      <h2 class="section-title">Biology first. Models that stay honest.</h2>
      <p class="lede">
        Living grafts are noisy systems. Bio Umbrella treats expression matrices and labs as
        one measurement stack, then insists on patient-grouped validation so performance
        cannot leak across biopsies from the same person.
      </p>
    </div>
    <blockquote class="quote reveal">
      “There is a person at the other end of every matrix we score — someone waiting for a clearer signal from the graft.”
      <cite>Bio Umbrella · research use only</cite>
    </blockquote>
  </div>
</section>

<section class="band" id="measure">
  <div class="shell">
    <div class="reveal">
      <p class="kicker">What we measure</p>
      <h2 class="section-title">Endpoints the models are allowed to see.</h2>
      <p class="lede">
        Supervised steps only use labels that exist in the public matrix. Injury archetypes are
        held out of rejection models. Patients with conflicting labels are dropped from grouped CV.
      </p>
    </div>
    <div class="measure-grid reveal">
      <article>
        <p class="kicker">GSE277334</p>
        <h3>Rejection-like vs NR</h3>
        <p>Positive = TCMR or NKRL. Negative = NR. Injury excluded. No Banff grade, patient id, or labs in the public series matrix, so grouped CV is sample-level and the lab branch has nothing to fit.</p>
      </article>
      <article>
        <p class="kicker">GSE89632</p>
        <h3>NASH vs steatosis</h3>
        <p>Healthy controls excluded. Expression plus ALT, AST, ALP, HbA1c, lipids, and BMI travel in the series matrix, so the multimodal branch can use labs.</p>
      </article>
      <article>
        <p class="kicker">Clinical labs</p>
        <h3>When the table exists</h3>
        <p>ALT, AST, ALP, GGT, bilirubin, INR, creatinine, tacrolimus trough, albumin, platelets — joined by sample id, never invented when missing.</p>
      </article>
    </div>
  </div>
</section>

<section class="band band-muted" id="platform">
  <div class="shell split">
    <div class="reveal">
      <p class="kicker">Platform</p>
      <h2 class="section-title">A local engine. A public proof surface.</h2>
      <p class="lede">
        The offline pipeline fetches GEO cohorts, maps probes, normalises, runs differential
        expression and pathway analysis, then trains elastic-net, gradient boosting, and a
        small multimodal network. The website serves aggregate public results — never raw
        sample tables.
      </p>
    </div>
    <ol class="method-list reveal">
      <li><strong>01 Fetch</strong><div><p>Series matrices and compact count tables from GEO, with large RAW archives held at arm’s length.</p></div></li>
      <li><strong>02 Preprocess</strong><div><p>Probe-to-gene mapping, VST or log checks, QC, and patient-aware ComBat when batches exist.</p></div></li>
      <li><strong>03 Discover</strong><div><p>Moderated tests, Hallmark/Reactome GSEA, stability-selected biomarkers, SHAP explanations.</p></div></li>
      <li><strong>04 Validate</strong><div><p>Grouped nested cross-validation and patient-level bootstrap intervals on out-of-fold AUC.</p></div></li>
    </ol>
  </div>
</section>

<section class="band" id="models">
  <div class="shell">
    <div class="reveal">
      <p class="kicker">Models</p>
      <h2 class="section-title">Three learners. One grouped CV contract.</h2>
      <p class="lede">
        Outer folds never split a patient. Inner folds tune penalties. Out-of-fold AUC is what the
        site reports; biomarker tables are a full-cohort refit for discovery ranking.
      </p>
    </div>
    <div class="model-rail reveal">
      <article>
        <p class="kicker">01</p>
        <h3>Elastic net</h3>
        <p>SAGA logistic regression with L1/L2 mix, class-balanced, stability selection across subsampled draws to rank genes that keep being chosen.</p>
      </article>
      <article>
        <p class="kicker">02</p>
        <h3>Gradient boosting</h3>
        <p>HistGradientBoosting on a variance-filtered gene panel, with SHAP values explaining which transcripts move the score.</p>
      </article>
      <article>
        <p class="kicker">03</p>
        <h3>Multimodal net</h3>
        <p>Small PyTorch expression + labs branches joined before a logit. Apple Silicon uses MPS on the founder laptop; Cloud Run stays on CPU.</p>
      </article>
    </div>
  </div>
</section>

<section class="band band-muted" id="catalog">
  <div class="shell">
    <div class="reveal">
      <p class="kicker">Public catalog</p>
      <h2 class="section-title">GEO series the engine already knows.</h2>
      <p class="lede">
        Verified on NCBI FTP. Series matrices and small supplementary tables are cached;
        multi-gigabyte RAW archives stay listed, not downloaded, unless you flip the flag.
      </p>
    </div>
    <div class="table-wrap catalog-table reveal">
      <table>
        <thead><tr><th>Accession</th><th>Tissue</th><th>n</th><th>Phenotype</th></tr></thead>
        <tbody>{_catalog_rows()}</tbody>
      </table>
    </div>
  </div>
</section>

<section class="band" id="evidence">
  <div class="shell">
    <div class="reveal">
      <p class="kicker">Evidence · GSE277334</p>
      <h2 class="section-title">INTERLIVER rejection archetypes, recovered from expression.</h2>
      <p class="lede">
        TCMR or NKRL versus no rejection on 763 liver-transplant biopsies. Leading genes include
        {lead_genes}. Top Hallmark/Reactome hit in the baked demo:
        {_esc(top_pathway.get("Term", "—"))}
        (NES {_esc(_fmt(top_pathway.get("NES")))}).
        Injury archetypes are held out of the supervised models.
      </p>
    </div>
    <div class="metric-rail reveal" style="margin-top:2.2rem">{metric_html}</div>
    <div class="reveal" style="margin-top:2.8rem">
      <p class="kicker">Evidence · GSE89632</p>
      <h2 class="section-title" style="max-width:18ch">NASH versus steatosis, with labs in the matrix.</h2>
      <p class="lede">Sixty-three liver biopsies. Healthy controls excluded. Elastic-net lead AUC
      {_esc(_fmt((smoke_metrics.get("elastic_net") or {}).get("auc")))}.</p>
    </div>
    <div class="metric-rail reveal" style="margin-top:1.6rem">{smoke_metric_html}</div>
    <div class="cohort-grid">
      {_cohort_panel("liver")}
      {_cohort_panel("smoke")}
    </div>
  </div>
</section>

<section class="band band-muted" id="analyze">
  <div class="shell">
    <div class="reveal">
      <p class="kicker">Analyze · £{price_pence() // 100}</p>
      <h2 class="section-title">Upload a cohort. Get a research report and online scoring.</h2>
      <p class="lede">
        Pay once, upload an expression matrix (genes × samples) and sample metadata with a
        <code>rejection</code> column, then receive biomarkers, a report, and APIs to score or
        incrementally learn on new rows. Customer-scoped only — we never mix your data into a
        shared global model. {_esc(DISCLAIMER)}
      </p>
    </div>
    <div class="measure-grid reveal">
      <article>
        <p class="kicker">01</p>
        <h3>Checkout</h3>
            <p>£{price_pence() // 100} GBP via Stripe (test mode until live keys are set). Demo mode works without keys for local checks.</p>
      </article>
      <article>
        <p class="kicker">02</p>
        <h3>Upload</h3>
        <p>CSV/TSV matrix plus metadata matching the in-house template. Max 80 MB. EXAMPLE_ rows are dropped.</p>
      </article>
      <article>
        <p class="kicker">03</p>
        <h3>Online ML</h3>
        <p>After analysis, <code>/api/analyze/score</code> and <code>/api/analyze/learn</code> (SGD partial_fit) stay on your job token.</p>
      </article>
    </div>
    <div class="hero-actions reveal" style="margin-top:2rem">
      <button class="btn btn-solid" id="analyze-checkout" type="button"><span>Start paid analysis</span><i>→</i></button>
      <a class="btn" href="/templates/sample_metadata.csv"><span>Metadata template</span><i>→</i></a>
    </div>
    <p id="analyze-status" class="lede" style="margin-top:1rem"></p>
  </div>
</section>

<section class="band band-dark" id="partner">
  <div class="shell cta-panel reveal">
    <div>
      <p class="kicker">Partner · How to run</p>
      <h2 class="section-title" style="max-width:18ch">Build the next indication with us.</h2>
      <p>
        On the founder laptop: <code>bioumbrella run --config config/liver_transplant.yaml</code>
        (MPS when available). Paid uploads run a customer-scoped elastic-net analysis with online
        scoring. Bring an in-house cohort — matrices stay private to your job.
      </p>
    </div>
    <div>
      <a class="btn" href="mailto:root@kannanindustrials.com" style="border-color:#eef7f2;color:#eef7f2">
        <span>Start a conversation</span><i>→</i>
      </a>
    </div>
  </div>
</section>

<footer class="site-footer">
  <div class="shell">
    <p class="disclaimer">{_esc(DISCLAIMER)}</p>
    <div class="foot-row">
      <span>Bio Umbrella · Kannan Industrials</span>
      <span>Public GEO demo · Cloud Run</span>
    </div>
  </div>
</footer>
<script src="/static/js/site.js" defer></script>
<script src="/static/js/analyze.js" defer></script>
</body>
</html>
"""


def render_success_page(job_id: str, token: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Upload cohort · Bio Umbrella</title>
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@280;320;400;420;550&display=swap" rel="stylesheet"/>
<link rel="stylesheet" href="/static/css/site.css"/>
</head><body>
<header class="site-nav"><div class="shell">
  <a class="brand-mark" href="/"><span>Bio</span><span>Umbrella</span></a>
  <a class="nav-cta" href="/analyze/results/{_esc(job_id)}?token={_esc(token)}"><span>Results</span><i>→</i></a>
</div></header>
<section class="band"><div class="shell">
  <p class="disclaimer">{_esc(DISCLAIMER)}</p>
  <p class="kicker">Paid · upload</p>
  <h1 class="section-title">Send matrix and metadata</h1>
  <p class="lede">Job <code>{_esc(job_id)}</code>. Genes as rows, samples as columns. Metadata needs <code>sample_id</code> and <code>rejection</code> (yes/no).</p>
  <form id="upload-form" class="reveal is-in" style="margin-top:1.5rem;display:grid;gap:1rem;max-width:32rem">
    <label>Expression matrix (CSV/TSV)<br/><input type="file" name="matrix" accept=".csv,.tsv,.txt" required/></label>
    <label>Sample metadata (CSV/TSV)<br/><input type="file" name="metadata" accept=".csv,.tsv,.txt" required/></label>
    <input type="hidden" name="job_id" value="{_esc(job_id)}"/>
    <input type="hidden" name="token" value="{_esc(token)}"/>
    <button class="btn btn-solid" type="submit"><span>Upload and analyze</span><i>→</i></button>
  </form>
  <p id="upload-status" class="lede"></p>
</div></section>
<script src="/static/js/analyze.js" defer></script>
</body></html>
"""


def render_results_page(job_id: str, token: str) -> str:
    try:
        status = auth_job(job_id, token)
    except (KeyError, PermissionError):
        return "<!DOCTYPE html><html><body><p>Unauthorized or unknown job.</p></body></html>"
    report_link = f"/analyze/results/{_esc(job_id)}/report?token={_esc(token)}"
    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Results · Bio Umbrella</title>
<link href="https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@280;320;400;420;550&display=swap" rel="stylesheet"/>
<link rel="stylesheet" href="/static/css/site.css"/>
</head><body>
<header class="site-nav"><div class="shell">
  <a class="brand-mark" href="/"><span>Bio</span><span>Umbrella</span></a>
</div></header>
<section class="band"><div class="shell">
  <p class="disclaimer">{_esc(DISCLAIMER)}</p>
  <p class="kicker">Results</p>
  <h1 class="section-title">Job {_esc(job_id)}</h1>
  <p class="lede">Status: <strong>{_esc(status.get('status'))}</strong> · analysis: {_esc(status.get('analysis'))}
  · AUC: {_esc(status.get('auc'))}</p>
  <div class="hero-actions" style="margin-top:1.2rem">
    <a class="btn btn-solid" href="{report_link}"><span>Open report</span><i>→</i></a>
    <a class="btn" href="/analyze/success?job_id={_esc(job_id)}&token={_esc(token)}"><span>Upload again</span><i>→</i></a>
  </div>
  <div class="measure-grid" style="margin-top:2rem">
    <article>
      <p class="kicker">Online score</p>
      <h3>POST /api/analyze/score</h3>
      <p>Header <code>Authorization: Bearer {_esc(token)}</code>. Body JSON with job_id and rows (sample → gene values).</p>
    </article>
    <article>
      <p class="kicker">Online learn</p>
      <h3>POST /api/analyze/learn</h3>
      <p>Same auth. Body JSON with expression rows and 0/1 labels for SGD partial_fit.</p>
    </article>
    <article>
      <p class="kicker">Privacy</p>
      <h3>Customer-scoped</h3>
      <p>Models stay under this job id. Nothing is merged into a global model.</p>
    </article>
  </div>
</div></section>
</body></html>
"""


def static_file(url_path: str) -> tuple[int, str, bytes] | None:
    if not url_path.startswith("/static/"):
        return None
    relative = url_path.removeprefix("/static/").lstrip("/")
    if not relative or ".." in relative.split("/"):
        return 404, "text/plain; charset=utf-8", b"Not found"
    path = (STATIC / relative).resolve()
    if not path.is_relative_to(STATIC.resolve()) or not path.is_file():
        return 404, "text/plain; charset=utf-8", b"Not found"
    guessed, _ = mimetypes.guess_type(str(path))
    kind = guessed or "application/octet-stream"
    if path.suffix == ".css":
        kind = "text/css; charset=utf-8"
    elif path.suffix == ".js":
        kind = "text/javascript; charset=utf-8"
    elif path.suffix == ".png":
        kind = "image/png"
    elif path.suffix in {".jpg", ".jpeg"}:
        kind = "image/jpeg"
    return 200, kind, path.read_bytes()


def start_job(cohort_id: str, token: str | None) -> tuple[int, dict]:
    expected = os.environ.get("BIOUMBRELLA_RUN_TOKEN", "")
    if not expected:
        return 403, {"error": "Cloud reruns are disabled until BIOUMBRELLA_RUN_TOKEN is set."}
    if token != expected:
        return 401, {"error": "Unauthorized"}
    if cohort_id not in COHORTS:
        return 404, {"error": "Unknown cohort"}
    with _job_lock:
        if _job["state"] == "running":
            return 409, {"error": "A run is already in progress", "job": dict(_job)}
        _job.update(state="running", cohort=cohort_id, detail="")

    def _run() -> None:
        config = COHORTS[cohort_id]
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "bioumbrella", "run", "--config", str(config)],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=int(os.environ.get("BIOUMBRELLA_RUN_TIMEOUT", "3600")),
            )
            detail = (completed.stderr or completed.stdout or "")[-2000:]
            state = "finished" if completed.returncode == 0 else "failed"
        except Exception as exc:
            state = "failed"
            detail = str(exc)
        with _job_lock:
            _job.update(state=state, detail=detail)

    threading.Thread(target=_run, daemon=True).start()
    return 202, {"job": {"state": "running", "cohort": cohort_id}}


def _bearer(headers: dict) -> str:
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    if auth.startswith("Bearer "):
        return auth.removeprefix("Bearer ").strip()
    return ""


def _pack(
    status: int,
    content_type: str,
    payload: bytes,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str, bytes, dict[str, str] | None]:
    return status, content_type, payload, extra_headers


def handle(
    method: str, path: str, headers: dict | None = None, body: bytes = b""
) -> tuple[int, str, bytes, dict[str, str] | None]:
    headers = headers or {}
    parsed = urlparse(path)
    route = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)

    if method == "GET" and route == "/":
        return _pack(200, "text/html; charset=utf-8", render_page().encode())
    if method == "GET" and route == "/health":
        return _pack(200, "application/json", json.dumps({"ok": True, "research_use_only": True}).encode())
    if method == "GET" and route == "/api/cohorts":
        return _pack(
            200,
            "application/json",
            json.dumps({"cohorts": list_cohorts(), "disclaimer": DISCLAIMER}).encode(),
        )
    if method == "GET" and route.startswith("/api/cohorts/"):
        cohort_id = route.removeprefix("/api/cohorts/")
        try:
            payload = load_cohort(cohort_id)
        except KeyError:
            return _pack(404, "application/json", b'{"error":"Unknown cohort"}')
        return _pack(200, "application/json", json.dumps(payload).encode())
    if method == "GET" and route == "/api/jobs":
        with _job_lock:
            snapshot = {"state": _job.get("state"), "cohort": _job.get("cohort")}
        return _pack(200, "application/json", json.dumps(snapshot).encode())
    if method == "POST" and route == "/api/jobs":
        try:
            payload = json.loads(body.decode() or "{}")
        except json.JSONDecodeError:
            return _pack(400, "application/json", b'{"error":"Expected JSON"}')
        status, response = start_job(str(payload.get("cohort", "")), _bearer(headers))
        return _pack(status, "application/json", json.dumps(response).encode())

    if method == "POST" and route == "/api/analyze/checkout":
        try:
            session, set_cookie = billing_mod.create_checkout_session()
        except PermissionError as exc:
            return _pack(403, "application/json", json.dumps({"error": str(exc)}).encode())
        except Exception as exc:
            return _pack(500, "application/json", json.dumps({"error": str(exc)}).encode())
        extras = {"Set-Cookie": set_cookie} if set_cookie else None
        return _pack(200, "application/json", json.dumps(session).encode(), extras)

    if method == "POST" and route in {"/api/analyze/webhook", "/api/billing/webhook"}:
        try:
            event = billing_mod.construct_webhook_event(
                body, headers.get("Stripe-Signature") or headers.get("stripe-signature")
            )
        except PermissionError as exc:
            return _pack(401, "application/json", json.dumps({"error": str(exc)}).encode())
        except Exception as exc:
            return _pack(400, "application/json", json.dumps({"error": str(exc)}).encode())
        event_type = getattr(event, "type", None) or (event.get("type") if isinstance(event, dict) else None)
        data_object = getattr(getattr(event, "data", None), "object", None)
        if data_object is None and isinstance(event, dict):
            data_object = (event.get("data") or {}).get("object")
        if event_type in {"checkout.session.completed", "checkout.session.async_payment_succeeded"}:
            payload = data_object.to_dict() if hasattr(data_object, "to_dict") else dict(data_object or {})
            if event_type.endswith("async_payment_succeeded") or payload.get("payment_status") in {
                "paid",
                "no_payment_required",
            }:
                try:
                    job = billing_mod.fulfill_checkout_session(payload)
                    return _pack(
                        200,
                        "application/json",
                        json.dumps({"ok": True, "job_id": job["job_id"]}).encode(),
                    )
                except Exception as exc:
                    return _pack(400, "application/json", json.dumps({"error": str(exc)}).encode())
        return _pack(200, "application/json", json.dumps({"ok": True}).encode())

    if method == "GET" and route == "/analyze/success":
        session_id = (query.get("session_id") or [""])[0]
        job_id = (query.get("job_id") or [""])[0]
        token = (query.get("token") or [""])[0]
        try:
            job = billing_mod.unlock_success_page(
                session_id=session_id,
                job_id=job_id,
                token=token,
                cookie_header=headers.get("Cookie") or headers.get("cookie"),
            )
        except PermissionError as exc:
            return _pack(401, "text/plain; charset=utf-8", str(exc).encode())
        except Exception as exc:
            return _pack(400, "text/plain; charset=utf-8", str(exc).encode())
        return _pack(
            200,
            "text/html; charset=utf-8",
            render_success_page(job["job_id"], job["token"]).encode(),
        )

    if method == "GET" and route.startswith("/analyze/results/") and route.endswith("/report"):
        job_id = route.removeprefix("/analyze/results/").removesuffix("/report").strip("/")
        token = (query.get("token") or [""])[0]
        try:
            validate_job_id(job_id)
            auth_job(job_id, token)
        except (KeyError, PermissionError, ValueError):
            return _pack(401, "text/plain; charset=utf-8", b"Unauthorized")
        report = job_dir(job_id) / "results" / "report.html"
        if not report.is_file():
            return _pack(404, "text/plain; charset=utf-8", b"Report not ready")
        return _pack(200, "text/html; charset=utf-8", report.read_bytes())

    if method == "GET" and route.startswith("/analyze/results/"):
        job_id = route.removeprefix("/analyze/results/").strip("/")
        token = (query.get("token") or [""])[0]
        try:
            validate_job_id(job_id)
            auth_job(job_id, token)
        except (KeyError, PermissionError, ValueError):
            return _pack(401, "text/plain; charset=utf-8", b"Unauthorized")
        return _pack(200, "text/html; charset=utf-8", render_results_page(job_id, token).encode())

    if method == "POST" and route == "/api/analyze/upload":
        try:
            payload = json.loads(body.decode() or "{}")
        except json.JSONDecodeError:
            return _pack(400, "application/json", json.dumps({"error": "Expected JSON"}).encode())
        job_id = str(payload.get("job_id") or "")
        token = str(payload.get("token") or "")
        try:
            auth_job(job_id, token)
            matrix = base64.b64decode(payload["matrix_b64"])
            metadata = base64.b64decode(payload["metadata_b64"])
            save_upload(job_id, "matrix", matrix, str(payload.get("matrix_name") or "matrix.csv"))
            status = save_upload(
                job_id, "metadata", metadata, str(payload.get("metadata_name") or "metadata.csv")
            )
            start_analysis_async(job_id)
            return _pack(
                202,
                "application/json",
                json.dumps(
                    {
                        "ok": True,
                        "status": status.get("status"),
                        "results_url": f"/analyze/results/{job_id}?token={token}",
                    }
                ).encode(),
            )
        except PermissionError:
            return _pack(401, "application/json", json.dumps({"error": "Unauthorized"}).encode())
        except KeyError:
            return _pack(404, "application/json", json.dumps({"error": "Unknown job"}).encode())
        except Exception as exc:
            return _pack(400, "application/json", json.dumps({"error": str(exc)}).encode())

    if method == "POST" and route == "/api/analyze/score":
        try:
            payload = json.loads(body.decode() or "{}")
            job_id = str(payload.get("job_id") or "")
            auth_job(job_id, _bearer(headers) or str(payload.get("token") or ""))
            frame = pd.DataFrame(payload.get("rows") or payload.get("expression") or {})
            if frame.empty:
                raise ValueError("Provide rows as sample→gene mapping")
            return _pack(200, "application/json", json.dumps(online_score(job_id, frame)).encode())
        except PermissionError:
            return _pack(401, "application/json", json.dumps({"error": "Unauthorized"}).encode())
        except Exception as exc:
            return _pack(400, "application/json", json.dumps({"error": str(exc)}).encode())

    if method == "POST" and route == "/api/analyze/learn":
        try:
            import numpy as np

            payload = json.loads(body.decode() or "{}")
            job_id = str(payload.get("job_id") or "")
            auth_job(job_id, _bearer(headers) or str(payload.get("token") or ""))
            frame = pd.DataFrame(payload.get("rows") or payload.get("expression") or {})
            labels = np.asarray(payload.get("labels") or [], dtype=int)
            return _pack(200, "application/json", json.dumps(online_learn(job_id, frame, labels)).encode())
        except PermissionError:
            return _pack(401, "application/json", json.dumps({"error": "Unauthorized"}).encode())
        except Exception as exc:
            return _pack(400, "application/json", json.dumps({"error": str(exc)}).encode())

    if method == "GET" and route == "/api/analyze/status":
        job_id = (query.get("job_id") or [""])[0]
        token = (query.get("token") or [""])[0]
        try:
            status = public_job(auth_job(job_id, token), include_token=False)
            return _pack(200, "application/json", json.dumps(status).encode())
        except PermissionError:
            return _pack(401, "application/json", json.dumps({"error": "Unauthorized"}).encode())
        except (KeyError, ValueError):
            return _pack(404, "application/json", json.dumps({"error": "Unknown job"}).encode())

    if method == "GET" and route == "/templates/sample_metadata.csv":
        path = ROOT / "templates" / "sample_metadata.csv"
        return _pack(200, "text/csv; charset=utf-8", path.read_bytes())

    static = static_file(route)
    if static is not None and method == "GET":
        return _pack(*static)
    return _pack(404, "application/json", b'{"error":"Not found"}')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self._respond("GET")

    def do_POST(self) -> None:
        self._respond("POST")

    def _respond(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length < 0 or length > MAX_REQUEST_BYTES:
            self.send_response(413)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", "14")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(b"Payload too large")
            return
        body = self.rfile.read(length) if length else b""
        status, content_type, payload, extra = handle(method, self.path, dict(self.headers), body)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt: str, *args) -> None:
        # Never log raw query strings (may contain job tokens / session ids).
        try:
            request_line = args[0] if args else ""
            if isinstance(request_line, str) and "?" in request_line:
                request_line = request_line.split("?", 1)[0] + "?[redacted]"
                args = (request_line, *args[1:])
        except Exception:
            pass
        sys.stderr.write("cloudapp " + (fmt % args) + "\n")


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(DISCLAIMER)
    print(f"listening on {port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
