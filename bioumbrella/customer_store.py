"""Local (and optional GCS) storage for paid customer analysis jobs."""

from __future__ import annotations

import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ROOT = Path(os.environ.get("BIOUMBRELLA_JOBS_DIR", str(ROOT / "data" / "customer_jobs")))
MAX_UPLOAD_BYTES = int(os.environ.get("BIOUMBRELLA_MAX_UPLOAD_BYTES", str(80 * 1024 * 1024)))


def price_pence() -> int:
    """Resolve one-shot price in pence from GBP or explicit pence env."""
    gbp = os.environ.get("BIOUMBRELLA_PRICE_GBP", "").strip()
    if gbp:
        return int(round(float(gbp) * 100))
    return int(os.environ.get("BIOUMBRELLA_PRICE_PENCE", "49900"))


# Back-compat alias for callers that read the constant once at import.
PRICE_PENCE = 49900


def _gcs_bucket_name() -> str:
    return os.environ.get("BIOUMBRELLA_GCS_BUCKET", "").strip()


def jobs_root() -> Path:
    LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    return LOCAL_ROOT


def job_dir(job_id: str) -> Path:
    path = jobs_root() / job_id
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


def create_job_from_session(session_id: str, customer_email: str | None = None) -> dict[str, Any]:
    """Idempotent: same Stripe session always maps to the same job."""
    for existing in jobs_root().iterdir():
        if not existing.is_dir():
            continue
        status_file = existing / "status.json"
        if not status_file.is_file():
            continue
        data = json.loads(status_file.read_text())
        if data.get("stripe_session_id") == session_id:
            return data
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
    }
    return write_status(job_id, payload)


def auth_job(job_id: str, token: str | None) -> dict[str, Any]:
    data = read_status(job_id)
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
    target = job_dir(job_id) / f"{kind}{Path(lower).suffix or '.csv'}"
    # Normalize to a stable name for the analyzer.
    stable = job_dir(job_id) / ("matrix.csv" if kind == "matrix" else "metadata.csv")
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
