"""Paid analyze flow (demo checkout) and online score/learn."""

from __future__ import annotations

import base64
import json

import numpy as np
import pandas as pd

from bioumbrella.billing import checkout_cookie_value
from bioumbrella.cloudapp import handle
from bioumbrella.customer_analyze import run_analysis
from bioumbrella.customer_store import create_job_from_session
from bioumbrella.online import learn, score


def _tiny_cohort(tmp_path):
    genes = [f"G{i}" for i in range(20)]
    samples = [f"S{i}" for i in range(12)]
    rng = np.random.default_rng(0)
    matrix = pd.DataFrame(rng.normal(size=(20, 12)), index=genes, columns=samples)
    matrix.insert(0, "gene", genes)
    labels = ["yes"] * 6 + ["no"] * 6
    metadata = pd.DataFrame(
        {
            "sample_id": samples,
            "patient_id": [f"P{i}" for i in range(12)],
            "rejection": labels,
        }
    )
    return matrix, metadata


def test_demo_checkout_and_upload_analyze(tmp_path, monkeypatch):
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.setenv("BIOUMBRELLA_ALLOW_DEMO", "1")
    monkeypatch.setenv("BIOUMBRELLA_JOBS_DIR", str(tmp_path / "jobs"))

    status, _, body, extra = handle("POST", "/api/analyze/checkout", {}, b"{}")
    payload = json.loads(body)
    assert status == 200
    assert payload["demo"] is True
    assert "job" in payload
    assert extra and "Set-Cookie" in extra
    job_id = payload["job"]["job_id"]
    token = payload["job"]["token"]

    matrix, metadata = _tiny_cohort(tmp_path)
    matrix_bytes = matrix.to_csv(index=False).encode()
    meta_bytes = metadata.to_csv(index=False).encode()
    upload = {
        "job_id": job_id,
        "token": token,
        "matrix_name": "matrix.csv",
        "metadata_name": "metadata.csv",
        "matrix_b64": base64.b64encode(matrix_bytes).decode(),
        "metadata_b64": base64.b64encode(meta_bytes).decode(),
    }
    status, _, body, _ = handle("POST", "/api/analyze/upload", {}, json.dumps(upload).encode())
    assert status == 202, body
    # Run synchronously for the test
    result = run_analysis(job_id)
    assert result["status"] == "finished"
    assert result.get("auc") is None or result["auc"] >= 0.0

    expr = pd.DataFrame(np.random.default_rng(1).normal(size=(3, 20)), columns=[f"G{i}" for i in range(20)])
    scored = score(job_id, expr)
    assert len(scored["probabilities"]) == 3

    learned = learn(job_id, expr, np.array([1, 0, 1]))
    assert learned["n_updates"] >= 1


def test_checkout_requires_stripe_or_demo_flag(tmp_path, monkeypatch):
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("BIOUMBRELLA_ALLOW_DEMO", raising=False)
    monkeypatch.setenv("BIOUMBRELLA_JOBS_DIR", str(tmp_path / "jobs"))
    status, _, body, _ = handle("POST", "/api/analyze/checkout", {}, b"{}")
    assert status == 403
    assert b"Stripe" in body or b"BIOUMBRELLA_ALLOW_DEMO" in body


def test_success_rejects_bare_session_id(tmp_path, monkeypatch):
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.setenv("BIOUMBRELLA_ALLOW_DEMO", "1")
    monkeypatch.setenv("BIOUMBRELLA_JOBS_DIR", str(tmp_path / "jobs"))
    status, _, body, _ = handle("GET", "/analyze/success?session_id=demo_forged", {})
    assert status == 401
    assert b"cookie" in body.lower() or b"Missing" in body or b"Unauthorized" in body or b"checkout" in body.lower()


def test_success_with_session_requires_checkout_cookie(tmp_path, monkeypatch):
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.setenv("BIOUMBRELLA_ALLOW_DEMO", "1")
    monkeypatch.setenv("BIOUMBRELLA_JOBS_DIR", str(tmp_path / "jobs"))
    status, _, body, extra = handle("POST", "/api/analyze/checkout", {}, b"{}")
    payload = json.loads(body)
    assert status == 200
    session_id = payload["session_id"]
    cookie = checkout_cookie_value(session_id)
    status, content_type, page, _ = handle(
        "GET",
        f"/analyze/success?session_id={session_id}",
        {"Cookie": f"bu_checkout={cookie}"},
    )
    assert status == 200
    assert "text/html" in content_type
    assert payload["job"]["job_id"] in page.decode()


def test_upload_rejected_without_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("BIOUMBRELLA_JOBS_DIR", str(tmp_path / "jobs"))
    job = create_job_from_session("sess_x")
    payload = {
        "job_id": job["job_id"],
        "token": "wrong",
        "matrix_b64": base64.b64encode(b"a,b\n1,2\n").decode(),
        "metadata_b64": base64.b64encode(b"sample_id,rejection\nA,yes\n").decode(),
        "matrix_name": "m.csv",
        "metadata_name": "meta.csv",
    }
    status, _, body, _ = handle("POST", "/api/analyze/upload", {}, json.dumps(payload).encode())
    assert status == 401


def test_home_includes_analyze_section():
    status, _, body, _ = handle("GET", "/")
    page = body.decode()
    assert status == 200
    assert 'id="analyze"' in page
    assert "Start paid analysis" in page
