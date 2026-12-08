"""Request-level security: config, headers/CSP, client IP, and the login gate."""
import hashlib
import hmac
import ipaddress
import logging
import os
import secrets
from functools import wraps

from flask import g, jsonify, request

import auth
import store

log = logging.getLogger("app.security")


def _int(name, default, lo=0, hi=10_000):
    try:
        return max(lo, min(hi, int(os.environ.get(name, default))))
    except ValueError:
        return default


class Config:
    """Read lazily so tests (and Vercel env changes) are always picked up."""

    @property
    def supabase_url(self):  return os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    @property
    def supabase_anon_key(self):  return os.environ.get("SUPABASE_ANON_KEY", "").strip()
    @property
    def ip_hash_key(self):  return os.environ.get("IP_HASH_KEY", "").strip()
    @property
    def app_base_url(self):  return os.environ.get("APP_BASE_URL", "").strip().rstrip("/")
    @property
    def trial_credits(self):  return _int("TRIAL_CREDITS", 1, 0, 5)
    @property
    def max_trials_per_ip(self):  return _int("MAX_TRIALS_PER_IP", 3, 1, 1000)
    @property
    def max_email_trials_per_ip(self):  return _int("MAX_EMAIL_TRIALS_PER_IP", 1, 1, 1000)
    @property
    def max_email_trials_per_hour(self):  return _int("MAX_EMAIL_TRIALS_PER_HOUR", 40, 1, 100000)
    @property
    def turnstile_site_key(self):  return os.environ.get("TURNSTILE_SITE_KEY", "").strip()
    @property
    def trial_window_days(self):  return _int("TRIAL_WINDOW_DAYS", 30, 1, 365)
    @property
    def max_pending_checkouts(self):  return _int("MAX_PENDING_CHECKOUTS", 5, 1, 50)
    @property
    def max_rows(self):  return _int("MAX_ROWS", 15000, 100, 1_000_000)
    @property
    def max_cols(self):  return _int("MAX_COLS", 60, 2, 1000)
    @property
    def trusted_proxy_hops(self):  return _int("TRUSTED_PROXY_HOPS", 0, 0, 5)


cfg = Config()


# ------------------------------------------------------------- client IP ---

def client_ip() -> str:
    """The caller's IP address, without trusting headers an attacker could forge.

    * On Vercel, the platform overwrites x-real-ip, so it can be trusted.
    * Behind your own proxy (e.g. Render) set TRUSTED_PROXY_HOPS to the number of
      proxies in front of the app; the address that many entries from the right of
      X-Forwarded-For is used. Anything further left is client-supplied and ignored.
    * Otherwise the direct connection address is used.
    """
    candidate = None
    if os.environ.get("VERCEL"):
        candidate = request.headers.get("x-real-ip") or (request.headers.get("x-forwarded-for", "").split(",")[0].strip())
    elif cfg.trusted_proxy_hops:
        parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(parts) >= cfg.trusted_proxy_hops:
            candidate = parts[-cfg.trusted_proxy_hops]
    candidate = candidate or request.remote_addr or "0.0.0.0"
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return request.remote_addr or "0.0.0.0"


def hash_ip(ip: str) -> str:
    """Keyed hash of the IP, so the database never holds raw addresses. IPv6 is
    reduced to its /64 (a single household usually owns a whole /64)."""
    key = cfg.ip_hash_key
    if len(key) < 16:
        raise RuntimeError("IP_HASH_KEY is missing or too short")
    addr = ipaddress.ip_address(ip)
    if addr.version == 6:
        addr = ipaddress.ip_network(f"{addr}/64", strict=False).network_address
    return hmac.new(key.encode(), str(addr).encode(), hashlib.sha256).hexdigest()


# --------------------------------------------------------------- headers ---

def init_security(app):
    @app.before_request
    def _nonce():
        g.csp_nonce = secrets.token_urlsafe(18)

    @app.context_processor
    def _ctx():
        return {"csp_nonce": getattr(g, "csp_nonce", "")}

    @app.after_request
    def _headers(resp):
        nonce = getattr(g, "csp_nonce", "")
        connect = ["'self'"] + ([cfg.supabase_url] if cfg.supabase_url else [])
        ts = cfg.turnstile_site_key != ""          # Cloudflare Turnstile (bot check on email sign-in)
        script_extra = " https://challenges.cloudflare.com" if ts else ""
        csp = "; ".join([
            "default-src 'none'",
            f"script-src 'self' 'nonce-{nonce}'{script_extra}",
            f"style-src 'self' 'nonce-{nonce}' https://fonts.googleapis.com",
            "style-src-attr 'unsafe-inline'",
            "font-src https://fonts.gstatic.com",
            "img-src 'self' data:",
            "connect-src " + " ".join(connect),
            "frame-src https://challenges.cloudflare.com" if ts else "frame-src 'none'",
            "form-action 'self'",
            "frame-ancestors 'none'",
            "base-uri 'none'",
            "object-src 'none'",
            "manifest-src 'none'",
        ])
        resp.headers["Content-Security-Policy"] = csp
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.is_secure or request.headers.get("x-forwarded-proto") == "https":
            resp.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        if request.path.startswith("/api/") or request.path == "/run":
            resp.headers["Cache-Control"] = "no-store"
        return resp


# ------------------------------------------------------------ login gate ---

def _error(status, message, **extra):
    resp = jsonify({"error": message, **extra})
    resp.status_code = status
    if status == 401:
        resp.headers["WWW-Authenticate"] = 'Bearer realm="app"'
    return resp


error_response = _error


def login_required(fn):
    """Require a valid sign-in and load the caller's account into g.user / g.account."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        header = request.headers.get("Authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token:
            return _error(401, "Please sign in to continue.")
        try:
            user = auth.verify_token(token.strip())
        except auth.AuthError as e:
            log.info("auth rejected: %s", e)
            return _error(401, "Your session is not valid. Please sign in again.")

        try:
            account = store.ensure_account(
                user["user_id"], user["email"], user["email_norm"], hash_ip(client_ip()),
                trial_credits=cfg.trial_credits,
                max_trials_per_ip=cfg.max_email_trials_per_ip if user["weak"] else cfg.max_trials_per_ip,
                window_days=cfg.trial_window_days,
                weak=user["weak"], relink=user["relink"],
                weak_hourly=cfg.max_email_trials_per_hour,
            )
        except store.EmailConflict:
            return _error(409, "This email already has an account that was created another way. "
                               "Please sign in the way you did the first time.")
        except Exception:
            log.exception("account lookup failed")
            return _error(503, "The service is temporarily unavailable. Please try again shortly.")
        g.user, g.account = user, account
        return fn(*args, **kwargs)
    return wrapper
