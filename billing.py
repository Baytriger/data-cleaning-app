"""Credit packs and the Paystack integration.

Paystack takes international cards as well as Nigerian cards, bank transfer and
USSD, so one provider covers both audiences. Prices are decided HERE, on the
server: the browser only names a pack, so nobody can pay less by editing a request.

The prices below are PLACEHOLDERS. Set the ones you want before going live.
"""
import hashlib
import hmac
import os
import re
import secrets
from urllib.parse import urlparse

import requests

API = "https://api.paystack.co"

# id -> credits (1 credit = 1 file run) and price per currency in MINOR units
# (cents for USD, kobo for NGN). PLACEHOLDER PRICES.
PACKS = {
    "pack_5":  {"label": "5 runs",  "credits": 5,  "minor": {"USD": 500,  "NGN": 750_000}},
    "pack_20": {"label": "20 runs", "credits": 20, "minor": {"USD": 1500, "NGN": 2_250_000}},
    "pack_50": {"label": "50 runs", "credits": 50, "minor": {"USD": 3000, "NGN": 4_500_000}},
}
SYMBOL = {"USD": "$", "NGN": "₦"}
REFERENCE_RE = re.compile(r"^cr-[0-9a-f]{32}$")


class PaystackError(Exception):
    """Paystack could not be reached or refused the request."""


def currencies():
    """Currencies offered at checkout. Drop USD (env PAYSTACK_CURRENCIES=NGN) if your
    Paystack account does not have USD enabled yet."""
    raw = os.environ.get("PAYSTACK_CURRENCIES", "USD,NGN")
    out = [c.strip().upper() for c in raw.split(",") if c.strip().upper() in SYMBOL]
    return out or ["USD"]


def money(minor: int, currency: str) -> str:
    return f"{SYMBOL[currency]}{minor / 100:,.2f}"


def public_packs():
    cur = currencies()
    return {
        "currencies": cur,
        "packs": [
            {"id": pid, "label": p["label"], "credits": p["credits"],
             "prices": {c: money(p["minor"][c], c) for c in cur}}
            for pid, p in PACKS.items()
        ],
    }


def new_reference() -> str:
    # Paystack allows only letters, digits, "-", "." and "=" in references.
    return "cr-" + secrets.token_hex(16)


def _secret() -> str:
    key = os.environ.get("PAYSTACK_SECRET_KEY", "").strip()
    if not key.startswith("sk_"):
        raise PaystackError("PAYSTACK_SECRET_KEY is not configured")
    return key


def _call(method, path, **kwargs):
    try:
        resp = requests.request(
            method, API + path, timeout=10,
            headers={"Authorization": f"Bearer {_secret()}", "Content-Type": "application/json"},
            **kwargs,
        )
        body = resp.json()
    except PaystackError:
        raise
    except (requests.RequestException, ValueError) as e:
        raise PaystackError(f"request failed: {type(e).__name__}") from e
    if resp.status_code >= 400 or not body.get("status"):
        raise PaystackError(f"paystack said no (HTTP {resp.status_code}): {str(body.get('message'))[:120]}")
    return body["data"]


def initialize(email: str, amount_minor: int, currency: str, reference: str, callback_url: str, pack_id: str) -> str:
    data = _call("POST", "/transaction/initialize", json={
        "email": email,
        "amount": amount_minor,
        "currency": currency,
        "reference": reference,
        "callback_url": callback_url,
        "metadata": {"pack": pack_id},
    })
    url = data.get("authorization_url", "")
    host = urlparse(url).hostname or ""
    if urlparse(url).scheme != "https" or not (host == "paystack.com" or host.endswith(".paystack.com")):
        raise PaystackError("unexpected checkout URL")
    return url


def verify(reference: str) -> dict:
    """Ask Paystack directly what happened. We never trust amounts or status
    from a webhook body or from the browser."""
    if not REFERENCE_RE.match(reference):
        raise PaystackError("bad reference")
    return _call("GET", f"/transaction/verify/{reference}")


def signature_ok(raw_body: bytes, header_value: str) -> bool:
    """Paystack signs the raw request body with HMAC-SHA512 using the secret key."""
    if not header_value:
        return False
    expected = hmac.new(_secret().encode(), raw_body, hashlib.sha512).hexdigest()
    return hmac.compare_digest(expected, header_value.strip().lower())
