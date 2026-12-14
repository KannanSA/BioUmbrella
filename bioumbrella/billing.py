"""Stripe Checkout for paid cohort analysis (research use only)."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Any

from bioumbrella.customer_store import (
    create_job_from_session,
    find_job_by_session,
    price_pence,
    public_job,
    reveal_job_token,
)

PRODUCT_NAME = "Bio Umbrella cohort analysis (research use only)"
CHECKOUT_COOKIE = "bu_checkout"
_DEMO_MAX_JOBS = int(os.environ.get("BIOUMBRELLA_MAX_DEMO_JOBS", "5"))


def stripe_configured() -> bool:
    return bool(os.environ.get("STRIPE_SECRET_KEY", "").strip())


def demo_allowed() -> bool:
    """Free unlock only when explicitly enabled (local/dev). Not the published default."""
    return os.environ.get("BIOUMBRELLA_ALLOW_DEMO", "").strip().lower() in {"1", "true", "yes"}


def public_url() -> str:
    return os.environ.get(
        "BIOUMBRELLA_PUBLIC_URL",
        "https://bio-umbrella.apps.grok.bot",
    ).rstrip("/")


def _signing_secret() -> bytes:
    configured = os.environ.get("BIOUMBRELLA_SIGNING_SECRET", "").strip()
    if configured:
        return configured.encode()
    # Process-local fallback so cookies work without an extra secret on one instance.
    global _EPHEMERAL_SECRET  # noqa: PLW0603
    try:
        return _EPHEMERAL_SECRET
    except NameError:
        _EPHEMERAL_SECRET = secrets.token_bytes(32)
        return _EPHEMERAL_SECRET


def sign_checkout_claim(session_id: str) -> str:
    digest = hmac.new(_signing_secret(), session_id.encode(), hashlib.sha256).hexdigest()
    return digest


def checkout_cookie_value(session_id: str) -> str:
    return f"{session_id}.{sign_checkout_claim(session_id)}"


def verify_checkout_cookie(cookie_header: str | None, session_id: str) -> bool:
    if not cookie_header or not session_id:
        return False
    expected = checkout_cookie_value(session_id)
    for part in cookie_header.split(";"):
        name, _, value = part.strip().partition("=")
        if name == CHECKOUT_COOKIE and secrets.compare_digest(value, expected):
            return True
    return False


def _client():
    from stripe import StripeClient

    key = os.environ.get("STRIPE_SECRET_KEY", "").strip()
    if not key:
        raise RuntimeError("STRIPE_SECRET_KEY is not set")
    return StripeClient(key)


def _count_demo_jobs() -> int:
    root = __import__("bioumbrella.customer_store", fromlist=["jobs_root"]).jobs_root()
    count = 0
    for path in root.iterdir():
        status = path / "status.json"
        if not status.is_file():
            continue
        try:
            data = __import__("json").loads(status.read_text())
        except Exception:
            continue
        if str(data.get("stripe_session_id") or "").startswith("demo_"):
            count += 1
    return count


def create_checkout_session() -> tuple[dict[str, Any], str | None]:
    """Create a GBP Checkout Session. Returns (payload, Set-Cookie value or None)."""
    if not stripe_configured():
        # Free unlock only when explicitly enabled (local/dev). Published default requires Stripe.
        if not demo_allowed():
            raise PermissionError(
                "Stripe is not configured. Add STRIPE_SECRET_KEY for paid Analyze, "
                "or set BIOUMBRELLA_ALLOW_DEMO=1 for local demo unlocks only."
            )
        if _count_demo_jobs() >= _DEMO_MAX_JOBS:
            raise PermissionError("Demo job limit reached for this instance.")
        session_id = f"demo_{secrets.token_hex(16)}"
        job = create_job_from_session(session_id=session_id, customer_email=None)
        cookie = checkout_cookie_value(session_id)
        revealed = reveal_job_token(job)
        return (
            {
                "demo": True,
                "url": (
                    f"{public_url()}/analyze/success"
                    f"?job_id={revealed['job_id']}&token={revealed['token']}"
                ),
                "session_id": session_id,
                "job": revealed,
            },
            f"{CHECKOUT_COOKIE}={cookie}; Path=/; HttpOnly; SameSite=Lax; Max-Age=86400",
        )

    client = _client()
    price_id = os.environ.get("STRIPE_PRICE_ID", "").strip()
    success = f"{public_url()}/analyze/success?session_id={{CHECKOUT_SESSION_ID}}"
    cancel = f"{public_url()}/#analyze"
    params: dict[str, Any] = {
        "mode": "payment",
        "success_url": success,
        "cancel_url": cancel,
    }
    if price_id:
        params["line_items"] = [{"price": price_id, "quantity": 1}]
    else:
        params["line_items"] = [
            {
                "quantity": 1,
                "price_data": {
                    "currency": "gbp",
                    "unit_amount": price_pence(),
                    "product_data": {
                        "name": PRODUCT_NAME,
                        "description": "Research use only. Not a medical device.",
                    },
                },
            }
        ]
    session = client.checkout.sessions.create(**params)
    cookie = checkout_cookie_value(session.id)
    return (
        {"demo": False, "url": session.url, "session_id": session.id},
        f"{CHECKOUT_COOKIE}={cookie}; Path=/; HttpOnly; SameSite=Lax; Secure; Max-Age=86400",
    )


def retrieve_paid_session(session_id: str) -> dict[str, Any]:
    """Load a Checkout Session from Stripe and require a paid status."""
    if not session_id or session_id.startswith("demo_"):
        raise PermissionError("Invalid session")
    if not stripe_configured():
        raise PermissionError("Stripe is not configured")
    client = _client()
    session = client.checkout.sessions.retrieve(session_id)
    payload = session.to_dict() if hasattr(session, "to_dict") else dict(session)
    payment_status = payload.get("payment_status")
    if payment_status not in {"paid", "no_payment_required"}:
        raise PermissionError("Session is not paid")
    return payload


def fulfill_checkout_session(session: dict[str, Any] | Any) -> dict[str, Any]:
    if hasattr(session, "to_dict"):
        session = session.to_dict()
    session_id = str(session.get("id") or "")
    if not session_id:
        raise ValueError("Missing session id")
    payment_status = session.get("payment_status")
    if payment_status not in {"paid", "no_payment_required"}:
        raise ValueError("Session is not paid")
    email = None
    customer_details = session.get("customer_details") or {}
    if isinstance(customer_details, dict):
        email = customer_details.get("email")
    return create_job_from_session(session_id=session_id, customer_email=email)


def unlock_success_page(
    *,
    session_id: str,
    job_id: str,
    token: str,
    cookie_header: str | None,
) -> dict[str, Any]:
    """Authorize the Analyze success page. Never trusts a bare session_id alone."""
    if job_id and token:
        from bioumbrella.customer_store import auth_job

        return public_job(auth_job(job_id, token), include_token=True)

    if not session_id:
        raise PermissionError("Missing session credentials")

    if session_id.startswith("demo_"):
        # Demo jobs are created only by POST /api/analyze/checkout, never here.
        if not verify_checkout_cookie(cookie_header, session_id):
            raise PermissionError("Missing checkout cookie")
        job = find_job_by_session(session_id)
        if job is None:
            raise PermissionError("Unknown demo session")
        return reveal_job_token(job)

    # Paid Stripe path: cookie from this browser's checkout + live Stripe payment check.
    if not verify_checkout_cookie(cookie_header, session_id):
        raise PermissionError("Missing checkout cookie")
    paid = retrieve_paid_session(session_id)
    job = fulfill_checkout_session(paid)
    return reveal_job_token(job)


def construct_webhook_event(payload: bytes, signature: str | None) -> Any:
    secret = os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip()
    if not secret:
        raise RuntimeError("STRIPE_WEBHOOK_SECRET is not set")
    if not signature:
        raise PermissionError("Missing Stripe-Signature")
    client = _client()
    return client.construct_event(payload, signature, secret)
