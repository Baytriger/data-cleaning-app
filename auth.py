"""Verification of Supabase access tokens (Google sign-in only).

The browser signs in with Google through Supabase Auth and sends the resulting
access token (a JWT) with each request. This module decides whether to trust it.

Defences, and the attack each one stops:
  * Signature checked against Supabase's published public keys (JWKS), with the
    algorithm pinned to an allow-list     -> forged tokens, alg=none, and
                                             "algorithm confusion" (signing with the
                                             public key as an HMAC secret).
  * Issuer, audience, expiry and a maximum token age are all required.
  * Provider must be exactly Google       -> anyone can call Supabase's public
                                             sign-up API with the public anon key; if
                                             email/password or anonymous sign-ins are
                                             enabled they could mint endless accounts
                                             (and endless free trials).
  * Verified email required, disposable-mail domains refused, and the email is
    normalised                             -> cheap throwaway accounts.
  * JWKS refetches are rate limited       -> random "kid" values cannot be used to
                                             make the server hammer Supabase.
"""
import os
import re
import threading
import time
import uuid

import jwt
import requests

ASYMMETRIC_ALGS = ("ES256", "RS256")
LEGACY_ALG = "HS256"          # only used if SUPABASE_JWT_SECRET is configured
MAX_TOKEN_CHARS = 4096
MAX_TOKEN_AGE_SECONDS = 24 * 3600
JWKS_MIN_REFETCH_SECONDS = 60
JWKS_TTL_SECONDS = 3600


class AuthError(Exception):
    """The token is missing, invalid, or not acceptable. Message is safe to log, not to show."""


# A small, deliberately incomplete list. Google sign-in already makes throwaway
# accounts costly; this only catches the most common disposable providers.
DISPOSABLE_DOMAINS = {
    "mailinator.com", "guerrillamail.com", "guerrillamail.net", "10minutemail.com",
    "tempmail.com", "temp-mail.org", "throwawaymail.com", "yopmail.com", "sharklasers.com",
    "getnada.com", "trashmail.com", "maildrop.cc", "dispostable.com", "fakeinbox.com",
    "mohmal.com", "emailondeck.com", "tempail.com", "mintemail.com", "spamgourmet.com",
}


def normalise_email(email: str) -> str:
    """Canonical form used to recognise the same person: lower-case, and for Gmail
    ignore dots and +tags (which all deliver to the same mailbox)."""
    email = (email or "").strip().lower()
    if email.count("@") != 1:
        raise AuthError("bad email")
    local, domain = email.split("@")
    if domain == "googlemail.com":
        domain = "gmail.com"
    if domain == "gmail.com":
        local = local.split("+", 1)[0].replace(".", "")
    if not local or not re.fullmatch(r"[a-z0-9.\-_]+\.[a-z]{2,}", domain):
        raise AuthError("bad email")
    return f"{local}@{domain}"


# ------------------------------------------------------------------ JWKS ---

class _KeyStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._keys = {}          # kid -> PyJWK
        self._fetched_at = 0.0

    def _fetch(self, url):
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        return resp.json()

    def get(self, kid: str, url: str):
        now = time.time()
        with self._lock:
            fresh = now - self._fetched_at < JWKS_TTL_SECONDS
            if kid in self._keys and fresh:
                return self._keys[kid]
            # Unknown key (or stale cache): refetch, but never more than once a minute.
            if now - self._fetched_at < JWKS_MIN_REFETCH_SECONDS:
                if kid in self._keys:
                    return self._keys[kid]
                raise AuthError("unknown signing key")
            try:
                data = self._fetch(url)
                keys = {}
                for jwk in data.get("keys", []):
                    if jwk.get("kid") and jwk.get("kty") in ("EC", "RSA"):
                        keys[jwk["kid"]] = jwt.PyJWK(jwk)
            except Exception as e:
                self._fetched_at = now          # back off after a failure too
                raise AuthError("could not load signing keys") from e
            self._keys, self._fetched_at = keys, now
            if kid not in self._keys:
                raise AuthError("unknown signing key")
            return self._keys[kid]


_store = _KeyStore()


def reset_key_cache():
    """For tests."""
    global _store
    _store = _KeyStore()


def _settings():
    base = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    if not base.startswith("https://") and not base.startswith("http://127.0.0.1"):
        raise AuthError("SUPABASE_URL is not configured")
    return base, os.environ.get("SUPABASE_JWT_SECRET", "").strip()


# ----------------------------------------------------------- verification ---

def verify_token(token: str) -> dict:
    """Return a dict with user_id, email, email_norm if the token is acceptable."""
    if not token or len(token) > MAX_TOKEN_CHARS or token.count(".") != 2:
        raise AuthError("malformed token")
    base, legacy_secret = _settings()
    issuer = f"{base}/auth/v1"

    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as e:
        raise AuthError("malformed header") from e

    alg = header.get("alg")
    if alg in ASYMMETRIC_ALGS:
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise AuthError("missing kid")
        key = _store.get(kid, f"{issuer}/.well-known/jwks.json").key
    elif alg == LEGACY_ALG and legacy_secret:
        key = legacy_secret
    else:
        raise AuthError(f"algorithm not allowed: {alg!r}")

    try:
        claims = jwt.decode(
            token,
            key=key,
            algorithms=[alg],                 # pinned: only the one algorithm we chose above
            audience="authenticated",
            issuer=issuer,
            leeway=10,
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
    except jwt.PyJWTError as e:
        raise AuthError(f"invalid token: {type(e).__name__}") from e

    now = time.time()
    if now - claims["iat"] > MAX_TOKEN_AGE_SECONDS or claims["iat"] > now + 60:
        raise AuthError("token age not acceptable")
    if claims.get("role") != "authenticated":
        raise AuthError("wrong role")
    if claims.get("is_anonymous"):
        raise AuthError("anonymous users not allowed")

    app_meta = claims.get("app_metadata") or {}
    if app_meta.get("provider") != "google" or list(app_meta.get("providers") or ["google"]) != ["google"]:
        raise AuthError("sign-in provider not allowed")

    user_meta = claims.get("user_metadata") or {}
    if user_meta.get("email_verified") is not True:
        raise AuthError("email not verified")

    email = claims.get("email")
    if not isinstance(email, str):
        raise AuthError("no email")
    email_norm = normalise_email(email)
    if email_norm.split("@")[1] in DISPOSABLE_DOMAINS:
        raise AuthError("disposable email domain")

    try:
        user_id = uuid.UUID(str(claims["sub"]))
    except ValueError as e:
        raise AuthError("bad subject") from e

    return {"user_id": user_id, "email": email.strip(), "email_norm": email_norm}
