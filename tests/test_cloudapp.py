"""The website serves aggregate public results and refuses anonymous reruns."""

from bioumbrella import DISCLAIMER
from bioumbrella.cloudapp import handle, load_cohort


def test_home_and_api_serve_the_liver_cohort():
    status, content_type, body, _ = handle("GET", "/")
    page = body.decode()
    assert status == 200
    assert "text/html" in content_type
    assert "research use only" in page.lower()
    assert "GSE277334" in page
    assert "GNLY" in page
    assert 'id="problem"' in page
    assert 'id="catalog"' in page
    assert 'id="models"' in page
    assert "GSE311219" in page
    assert "HistGradientBoosting" in page or "Gradient boosting" in page
    assert "Interferon Gamma Response" in page or "Hallmark" in page.lower() or "pathways" in page.lower()

    status, _, body, _ = handle("GET", "/api/cohorts/liver")
    payload = __import__("json").loads(body)
    assert status == 200
    assert payload["accession"] == "GSE277334"
    assert payload["metrics"]["elastic_net"]["auc"] > 0.9
    assert payload["qc"]["n_samples"] == 763
    assert "outlier_ids" not in payload["qc"]

    smoke = load_cohort("smoke")
    assert smoke["metrics"]["elastic_net"]["auc"] > 0.9
    assert smoke["accession"] == "GSE89632"


def test_rerun_is_closed_without_a_token(monkeypatch):
    monkeypatch.delenv("BIOUMBRELLA_RUN_TOKEN", raising=False)
    status, _, body, _ = handle("POST", "/api/jobs", {}, b'{"cohort":"liver"}')
    assert status == 403
    assert b"BIOUMBRELLA_RUN_TOKEN" in body


def test_static_path_cannot_escape(tmp_path, monkeypatch):
    status, _, _, _ = handle("GET", "/static/../bioumbrella/cloudapp.py")
    assert status == 404
    status, content_type, body, _ = handle("GET", "/static/liver/roc.png")
    assert status == 200
    assert content_type == "image/png"
    assert body.startswith(b"\x89PNG")


def test_disclaimer_constant_is_on_the_health_route():
    status, _, body, _ = handle("GET", "/health")
    assert status == 200
    assert b"research_use_only" in body
    assert "research use only" in DISCLAIMER.lower()


def test_jobs_status_omits_run_detail(monkeypatch):
    from bioumbrella import cloudapp

    with cloudapp._job_lock:
        cloudapp._job.update(state="failed", cohort="liver", detail="secret stderr")
    status, _, body, _ = handle("GET", "/api/jobs")
    assert status == 200
    payload = __import__("json").loads(body)
    assert payload["state"] == "failed"
    assert "detail" not in payload
