"""Stripe Checkout for paid cohort analysis (research use only)."""

from __future__ import annotations

import os
from typing import Any

from bioumbrella.customer_store import create_job_from_session, price_pence

PRODUCT_NAME = "Bio Umbrella cohort analysis (research use only)"


def stripe_configured() -> bool:
    return bool(os.environ.get("STRIPE_SECRET_KEY", "").strip())


def public_url() -> str:
    return os.environ.get(
        "BIOUMBRELLA_PUBLIC_URL",
        "https://bio-umbrella.apps.grok.bot",
    ).rstrip("/")


def _client():
    from stripe import StripeClient

    key = os.environ.get("STRIPE_SECRET_KEY", "").strip()
    if not key:
        raise RuntimeError("STRIPE_SECRET_KEY is not set")
    return StripeClient(key)


def create_checkout_session() -> dict[str, Any]:
    """Create a GBP Checkout Session. Uses Price ID when set, else inline price_data."""
    if not stripe_configured():
        job = create_job_from_session(session_id=f"demo_{os.urandom(8).hex()}", customer_email=None)
        return {
            "demo": True,
            "url": (
                f"{public_url()}/analyze/success"
                f"?session_id={job['stripe_session_id']}"
                f"&job_id={job['job_id']}&token={job['token']}"
            ),
            "session_id": job["stripe_session_id"],
            "job": job,
        }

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
    return {"demo": False, "url": session.url, "session_id": session.id}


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


def construct_webhook_event(payload: bytes, signature: str | None) -> Any:
    secret = os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip()
    if not secret:
        raise RuntimeError("STRIPE_WEBHOOK_SECRET is not set")
    if not signature:
        raise PermissionError("Missing Stripe-Signature")
    client = _client()
    return client.construct_event(payload, signature, secret)
