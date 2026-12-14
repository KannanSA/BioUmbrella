"""Local (and optional GCS) storage for paid customer analysis jobs."""

from __future__ import annotations

import json
import os
import re
import secrets
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = int(os.environ.get("BIOUMBRELLA_MAX_UPLOAD_BYTES", str(80 * 1024 * 1024)))
# Base64 JSON upload envelope is larger than raw CSV; reject before buffering forever.
MAX_REQUEST_BYTES = int(os.environ.get("BIOUMBRELLA_MAX_REQUEST_BYTES", str(MAX_UPLOAD_BYTES * 2 + 65536)))
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def price_pence() -> int:
    """Resolve one-shot price in pence from GBP or explicit pence env."""
    gbp = os.environ.get("BIOUMBRELLA_PRICE_GBP", "").strip()
    if gbp:
        return int(round(float(gbp) * 100))
    return int(os.environ.get("BIOUMBRELLA_PRICE_PENCE", "49900"))


# Legacy alias (default only). Prefer price_pence() so env overrides apply.
PRICE_PENCE = price_pence()


def _gcs_bucket_name() -> str:
    return os.environ.get("BIOUMBRELLA_GCS_BUCKET", "").strip()


def jobs_root() -> Path:
    root = Path(os.environ.get("BIOUMBRELLA_JOBS_DIR", str(ROOT / "data" / "customer_jobs")))
    root.mkdir(parents=True, exist_ok=True)
    return root


def validate_job_id(job_id: str) -> str:
    if not JOB_ID_RE.fullmatch(str(job_id or "")):
        raise ValueError("Invalid job id")
    return job_id


def job_dir(job_id: str) -> Path:
    job_id = validate_job_id(job_id)
    path = (jobs_root() / job_id).resolve()
    root = jobs_root().resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid job id")
    path.mkdir(parents=True, exist_ok=True)
    (path / "models").mkdir(exist_ok=True)
    (path / "results").mkdir(exist_ok=True)
    return path


def status_path(job_id: str) -> Path:
    return job_dir(job_id) / "status.json"


def read_status(job_id: str) -> dict[str, Any]:
    path = status_path(job_id)
    if not path.is_file():
        raise KeyError(job_id)
    return json.loads(path.read_text())


def write_status(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    path = status_path(job_id)
    payload = dict(payload)
    payload["updated_at"] = time.time()
    path.write_text(json.dumps(payload, indent=2) + "\n")
    _maybe_mirror_gcs(job_id, "status.json", path.read_bytes())
    return payload


def public_job(data: dict[str, Any], *, include_token: bool = False) -> dict[str, Any]:
    """Return a job record safe to send to a browser (token opt-in only)."""
    skip = set() if include_token else {"token"}
    return {key: value for key, value in data.items() if key not in skip}


def find_job_by_session(session_id: str) -> dict[str, Any] | None:
    if not session_id:
        return None
    for existing in jobs_root().iterdir():
        if not existing.is_dir():
            continue
        status_file = existing / "status.json"
        if not status_file.is_file():
            continue
        data = json.loads(status_file.read_text())
        if data.get("stripe_session_id") == session_id:
            return data
    return None


def create_job_from_session(session_id: str, customer_email: str | None = None) -> dict[str, Any]:
    """Idempotent: same Stripe session always maps to the same job.

    Callers that only know a session id must not receive the token unless they
    also prove payment (Stripe) and present the checkout cookie / claim.
    """
    existing = find_job_by_session(session_id)
    if existing is not None:
        return existing
    job_id = uuid.uuid4().hex
    token = secrets.token_urlsafe(24)
    payload = {
        "job_id": job_id,
        "token": token,
        "stripe_session_id": session_id,
        "customer_email": customer_email,
        "status": "paid",
        "price_pence": price_pence(),
        "currency": "gbp",
        "has_matrix": False,
        "has_metadata": False,
        "analysis": "pending",
        "created_at": time.time(),
        "research_use_only": True,
        "access_delivered": False,
    }
    return write_status(job_id, payload)


def reveal_job_token(job: dict[str, Any]) -> dict[str, Any]:
    """Return job including token and mark access as delivered (idempotent for holder)."""
    job_id = validate_job_id(str(job.get("job_id") or ""))
    current = read_status(job_id)
    current["access_delivered"] = True
    write_status(job_id, current)
    return public_job(current, include_token=True)


def auth_job(job_id: str, token: str | None) -> dict[str, Any]:
    data = read_status(validate_job_id(job_id))
    if not token or not secrets.compare_digest(str(data.get("token", "")), str(token)):
        raise PermissionError("Unauthorized")
    return data


def save_upload(job_id: str, kind: str, raw: bytes, filename: str) -> dict[str, Any]:
    if kind not in {"matrix", "metadata"}:
        raise ValueError("kind must be matrix or metadata")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Upload exceeds {MAX_UPLOAD_BYTES} bytes")
    lower = filename.lower()
    if not lower.endswith((".csv", ".tsv", ".txt")):
        raise ValueError("Only CSV/TSV uploads are accepted")
    directory = job_dir(job_id)
    target = directory / f"{kind}{Path(lower).suffix or '.csv'}"
    # Normalize to a stable name for the analyzer.
    stable = directory / ("matrix.csv" if kind == "matrix" else "metadata.csv")
    stable.write_bytes(raw)
    if target != stable:
        target.write_bytes(raw)
    _maybe_mirror_gcs(job_id, stable.name, raw)
    data = read_status(job_id)
    if kind == "matrix":
        data["has_matrix"] = True
    else:
        data["has_metadata"] = True
    data["status"] = "uploaded" if data.get("has_matrix") and data.get("has_metadata") else "paid"
    return write_status(job_id, data)


def _maybe_mirror_gcs(job_id: str, name: str, payload: bytes) -> None:
    bucket_name = _gcs_bucket_name()
    if not bucket_name:
        return
    try:
        from google.cloud import storage  # type: ignore

        client = storage.Client()
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(f"jobs/{job_id}/{name}")
        blob.upload_from_string(payload)
    except Exception:
        # Local store remains source of truth if GCS is unavailable.
        return
