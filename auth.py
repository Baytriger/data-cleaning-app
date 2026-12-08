"""Verification of Supabase access tokens (Google, Microsoft, or email one-time code).

The browser signs in through Supabase Auth and sends the resulting access token
(a JWT) with each request. This module decides whether to trust it.

Sign-in methods are not equally trustworthy, so they are treated differently:
  * google  - strongest: Google verifies the address and a Google account is costly.
  * azure   - personal Microsoft accounts (Outlook/Hotmail/Live). Microsoft's email
              claim is not guaranteed verified for work/school tenants, so such an
              account may never take over an existing account by email (see "relink").
  * email   - one-time code to an inbox. Proves inbox ownership only; inboxes are
              free to create, so these get the strictest trial limits (see "weak").

Defences, and the attack each one stops:
  * Signature checked against Supabase's published public keys (JWKS), with the
    algorithm pinned to an allow-list     -> forged tokens, alg=none, and
                                             "algorithm confusion" (signing with the
                                             public key as an HMAC secret).
  * Issuer, audience, expiry and a maximum token age are all required.
  * Provider must be on an allow-list      -> anonymous and password sign-ups (and any
                                             provider we did not review) are refused.
                                             Passwords are disabled in Supabase; email
                                             sign-in is one-time-code only.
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
PROVIDERS = {"google", "azure", "email"}

DISPOSABLE_DOMAINS = {
    "mailinator.com", "guerrillamail.com", "guerrillamail.net", "10minutemail.com",
    "tempmail.com", "temp-mail.org", "throwawaymail.com", "yopmail.com", "sharklasers.com",
    "getnada.com", "trashmail.com", "maildrop.cc", "dispostable.com", "fakeinbox.com",
    "mohmal.com", "emailondeck.com", "tempail.com", "mintemail.com", "spamgourmet.com",
    "tempmailo.com", "burnermail.io", "mailnesia.com", "inboxkitten.com", "temp-mail.io",
    "tmpmail.org", "tmpmail.net", "moakt.com", "mailcatch.com", "spambox.us", "trbvm.com",
    "emailfake.com", "fakemail.net", "mytemp.email", "1secmail.com", "dropmail.me",
}


def _blocked_domains() -> set:
    """Built-in list plus anything in BLOCKED_EMAIL_DOMAINS (comma separated), so a
    newly abused domain can be blocked from the Vercel dashboard without a deploy."""
    extra = {d.strip().lower() for d in os.environ.get("BLOCKED_EMAIL_DOMAINS", "").split(",") if d.strip()}
    return DISPOSABLE_DOMAINS | extra


def normalise_email(email: str) -> str:
    """Canonical form used to recognise the same person: lower-case, "+tag" removed
    (name+1@x and name+2@x are the same mailbox almost everywhere), and for Gmail
    dots ignored too."""
    email = (email or "").strip().lower()
    if email.count("@") != 1:
        raise AuthError("bad email")
    local, domain = email.split("@")
    if domain == "googlemail.com":
        domain = "gmail.com"
    local = local.split("+", 1)[0]
    if domain == "gmail.com":
        local = local.replace(".", "")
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
    provider = app_meta.get("provider")
    providers = app_meta.get("providers", [provider])
    if (provider not in PROVIDERS or not isinstance(providers, list)
            or not providers or any(p not in PROVIDERS for p in providers)):
        raise AuthError("sign-in provider not allowed")
    # A Microsoft identity linked to another account is exactly how an unverified
    # email claim would be used to take someone else's account over. Refuse the mix.
    if "azure" in providers and set(providers) != {"azure"}:
        raise AuthError("microsoft identity linked to another provider")

    user_meta = claims.get("user_metadata") or {}
    verified = user_meta.get("email_verified")
    if provider == "google" and verified is not True:
        raise AuthError("email not verified")
    if verified is False:                      # email/azure: a code or Microsoft login proved it
        raise AuthError("email not verified")

    email = claims.get("email")
    if not isinstance(email, str):
        raise AuthError("no email")
    email_norm = normalise_email(email)
    if email_norm.split("@")[1] in _blocked_domains():
        raise AuthError("disposable email domain")

    try:
        user_id = uuid.UUID(str(claims["sub"]))
    except ValueError as e:
        raise AuthError("bad subject") from e

    return {
        "user_id": user_id, "email": email.strip(), "email_norm": email_norm,
        "provider": provider,
        "weak": "email" in providers,              # inboxes are free: strictest trial limits
        "relink": "azure" not in providers,        # may this login adopt an existing same-email account?
    }
