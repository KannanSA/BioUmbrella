"""Website for the public-data demo, plus an authenticated Cloud Run rerun hook.

Aggregate results are baked into web/demo. Sample matrices stay out of the image.
A rerun executes only the two checked-in workflow configs, and only when
BIOUMBRELLA_RUN_TOKEN is set. Apple MPS is not available on Cloud Run; the
deployed job uses the vCPUs configured in deploy/gcp/deploy.sh.
"""

from __future__ import annotations

import json
import mimetypes
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from bioumbrella import DISCLAIMER

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
DEMO = WEB / "demo"
STATIC = WEB / "static"

COHORTS = {
    "liver": ROOT / "config" / "liver_transplant.yaml",
    "smoke": ROOT / "config" / "smoke_gse89632.yaml",
}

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


def _gene_rows(cohort: dict) -> str:
    rows = []
    for row in (cohort.get("biomarkers") or [])[:8]:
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
      </ul>
      {_figure_strip(cohort_id, cohort, preferred)}
      <div class="table-wrap">
        <table>
          <thead><tr><th>Gene</th><th>Stability</th><th>Coefficient</th><th>log2 FC</th><th>FDR</th></tr></thead>
          <tbody>{_gene_rows(cohort)}</tbody>
        </table>
      </div>
    </article>
    """


def render_page() -> str:
    liver = load_cohort("liver")
    liver_metrics = liver.get("metrics") or {}
    metric_html = "".join(
        _metric_block(name, values)
        for name, values in liver_metrics.items()
        if isinstance(values, dict)
    )
    lead_genes = ", ".join(
        _esc(row.get("gene")) for row in (liver.get("biomarkers") or [])[:5]
    )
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
      <li><a href="#evidence">Evidence</a></li>
      <li><a href="#partner">Partner</a></li>
    </ul>
    <a class="nav-cta" href="#evidence"><span>See evidence</span><i>→</i></a>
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

<section class="band" id="platform">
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

<section class="band band-muted" id="evidence">
  <div class="shell">
    <div class="reveal">
      <p class="kicker">Evidence · GSE277334</p>
      <h2 class="section-title">INTERLIVER rejection archetypes, recovered from expression.</h2>
      <p class="lede">
        TCMR or NKRL versus no rejection on 763 liver-transplant biopsies. Leading genes include
        {lead_genes}. Injury archetypes are held out of the supervised models.
      </p>
    </div>
    <div class="metric-rail reveal" style="margin-top:2.2rem">{metric_html}</div>
    <div class="cohort-grid">
      {_cohort_panel("liver")}
      {_cohort_panel("smoke")}
    </div>
  </div>
</section>

<section class="band band-dark" id="partner">
  <div class="shell cta-panel reveal">
    <div>
      <p class="kicker">Partner</p>
      <h2 class="section-title" style="max-width:18ch">Build the next indication with us.</h2>
      <p>
        Bio Umbrella is the research data engine for transplant transcriptomics. Bring an in-house
        cohort, an external validation set, or a new clinical question — we keep matrices offline
        and publish only the proofs that should be public.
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
</body>
</html>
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


def handle(method: str, path: str, headers: dict | None = None, body: bytes = b"") -> tuple[int, str, bytes]:
    headers = headers or {}
    parsed = urlparse(path)
    route = parsed.path.rstrip("/") or "/"
    if method == "GET" and route == "/":
        return 200, "text/html; charset=utf-8", render_page().encode()
    if method == "GET" and route == "/health":
        return 200, "application/json", json.dumps({"ok": True, "research_use_only": True}).encode()
    if method == "GET" and route == "/api/cohorts":
        return 200, "application/json", json.dumps({"cohorts": list_cohorts(), "disclaimer": DISCLAIMER}).encode()
    if method == "GET" and route.startswith("/api/cohorts/"):
        cohort_id = route.removeprefix("/api/cohorts/")
        try:
            payload = load_cohort(cohort_id)
        except KeyError:
            return 404, "application/json", b'{"error":"Unknown cohort"}'
        return 200, "application/json", json.dumps(payload).encode()
    if method == "GET" and route == "/api/jobs":
        with _job_lock:
            snapshot = dict(_job)
        return 200, "application/json", json.dumps(snapshot).encode()
    if method == "POST" and route == "/api/jobs":
        try:
            payload = json.loads(body.decode() or "{}")
        except json.JSONDecodeError:
            return 400, "application/json", b'{"error":"Expected JSON"}'
        auth = headers.get("Authorization") or headers.get("authorization") or ""
        token = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
        status, response = start_job(str(payload.get("cohort", "")), token)
        return status, "application/json", json.dumps(response).encode()
    static = static_file(route)
    if static is not None and method == "GET":
        return static
    return 404, "application/json", b'{"error":"Not found"}'


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self._respond("GET")

    def do_POST(self) -> None:
        self._respond("POST")

    def _respond(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length else b""
        status, content_type, payload = handle(method, self.path, dict(self.headers), body)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("cloudapp " + (fmt % args) + "\n")


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(DISCLAIMER)
    print(f"listening on {port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
