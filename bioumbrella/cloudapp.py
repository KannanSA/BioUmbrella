"""Website for the public-data demo, plus an authenticated Cloud Run rerun hook.

Aggregate results are baked into web/demo. Sample matrices stay out of the image.
A rerun executes only the two checked-in workflow configs, and only when
BIOUMBRELLA_RUN_TOKEN is set. Apple MPS is not available on Cloud Run; the
deployed job uses the vCPUs configured in deploy/gcp/deploy.sh.
"""

from __future__ import annotations

import json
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


def render_page() -> str:
    sections = []
    for cohort_id in COHORTS:
        cohort = load_cohort(cohort_id)
        metrics = []
        for name, values in (cohort.get("metrics") or {}).items():
            if not isinstance(values, dict):
                continue
            metrics.append(
                "<div class='metric'><span>{name}</span><strong>{auc}</strong>"
                "<small>95% CI {low}–{high}</small></div>".format(
                    name=_esc(name.replace("_", " ")),
                    auc=_esc(_fmt(values.get("auc"))),
                    low=_esc(_fmt(values.get("ci_low"))),
                    high=_esc(_fmt(values.get("ci_high"))),
                )
            )
        gene_rows = []
        for row in cohort.get("biomarkers") or []:
            gene_rows.append(
                "<tr><td>{gene}</td><td>{freq}</td><td>{coef}</td><td>{lfc}</td><td>{fdr}</td></tr>".format(
                    gene=_esc(row.get("gene")),
                    freq=_esc(_fmt(row.get("stability_frequency"), 2)),
                    coef=_esc(_fmt(row.get("mean_coefficient"), 3)),
                    lfc=_esc(_fmt(row.get("log2_fold_change"), 2)),
                    fdr=_esc(_fmt(row.get("fdr"), 3)),
                )
            )
        pathway_rows = []
        for row in cohort.get("pathways") or []:
            pathway_rows.append(
                "<tr><td>{lib}</td><td>{term}</td><td>{nes}</td></tr>".format(
                    lib=_esc(row.get("library")),
                    term=_esc(row.get("Term")),
                    nes=_esc(_fmt(row.get("NES"), 2)),
                )
            )
        figures = []
        for name in cohort.get("figures") or []:
            figures.append(
                f"<figure><img src='/static/{_esc(cohort_id)}/{_esc(name)}' alt='{_esc(name)}'/>"
                f"<figcaption>{_esc(name.replace('_', ' ').replace('.png', ''))}</figcaption></figure>"
            )
        qc = cohort.get("qc") or {}
        sections.append(
            f"""
            <section id="{_esc(cohort_id)}">
              <p class="kicker">{_esc(cohort['accession'])}</p>
              <h2>{_esc(cohort['title'])}</h2>
              <p>{_esc(cohort['endpoint'])} {_esc(cohort['note'])}</p>
              <p class="meta">{_esc(qc.get('n_samples'))} samples, {_esc(qc.get('n_genes'))} genes,
              {_esc(qc.get('n_labeled_positive'))} positive / {_esc(qc.get('n_labeled_negative'))} negative.
              Normalisation: {_esc(qc.get('normalisation'))}.</p>
              <div class="metrics">{''.join(metrics)}</div>
              <h3>Biomarkers</h3>
              <table><thead><tr><th>Gene</th><th>Stability</th><th>Coefficient</th><th>log2 FC</th><th>FDR</th></tr></thead>
              <tbody>{''.join(gene_rows)}</tbody></table>
              <h3>Pathways</h3>
              <table><thead><tr><th>Library</th><th>Term</th><th>NES</th></tr></thead>
              <tbody>{''.join(pathway_rows)}</tbody></table>
              <div class="figures">{''.join(figures)}</div>
            </section>
            """
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Bio Umbrella</title>
<style>
:root {{ color-scheme: light; }}
body {{ margin: 0 auto; max-width: 980px; padding: 2rem 1.25rem 4rem; background: #f3efe6; color: #1c2421;
  font-family: "Iowan Old Style", Palatino, Georgia, serif; line-height: 1.45; }}
h1, h2, h3 {{ font-family: "Avenir Next", "Segoe UI", sans-serif; font-weight: 650; letter-spacing: -0.02em; }}
.banner {{ border: 1px solid #8d3b32; background: #f8e6e1; padding: 0.85rem 1rem; }}
.kicker {{ letter-spacing: 0.08em; text-transform: uppercase; font-size: 0.78rem; color: #5c675f;
  font-family: "Avenir Next", "Segoe UI", sans-serif; }}
.metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; }}
.metric {{ background: white; padding: 0.8rem 1rem; }}
.metric span, .metric small {{ display: block; font-family: "Avenir Next", "Segoe UI", sans-serif; }}
.metric strong {{ font-size: 1.8rem; }}
table {{ width: 100%; border-collapse: collapse; background: white; font-size: 0.95rem; }}
th, td {{ text-align: left; padding: 0.35rem 0.5rem; border-bottom: 1px solid #e4e0d6; }}
.figures {{ display: grid; grid-template-columns: 1fr; gap: 1rem; }}
img {{ width: 100%; height: auto; background: white; }}
figcaption {{ font-family: "Avenir Next", "Segoe UI", sans-serif; font-size: 0.85rem; color: #5c675f; }}
</style>
</head>
<body>
<p class="banner">{_esc(DISCLAIMER)}</p>
<h1>Bio Umbrella</h1>
<p>Transcriptomics-first biomarkers for liver transplant. This page serves the public GEO
cohorts already analysed for the website. A Cloud Run job can rerun those same two workflows
on GCP CPUs. The Apple GPU path stays on the founder laptop; Cloud Run has no Metal device.</p>
{''.join(sections)}
<p class="banner">{_esc(DISCLAIMER)}</p>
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
    kind = "image/png" if path.suffix == ".png" else "application/octet-stream"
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
