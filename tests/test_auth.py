import base64
import json
import time
import uuid

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

import auth

BASE = "https://proj.supabase.co"
ISS = f"{BASE}/auth/v1"
SUB = str(uuid.uuid4())

_priv = ec.generate_private_key(ec.SECP256R1())
_other = ec.generate_private_key(ec.SECP256R1())
_pub_pem = _priv.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
)


def _jwk(key, kid):
    d = jwt.algorithms.ECAlgorithm.to_jwk(key.public_key(), as_dict=True)
    d["kid"] = kid
    return d


class FakeJWKS:
    def __init__(self):
        self.calls = 0
        self.data = {"keys": [_jwk(_priv, "k1")]}

    def __call__(self, url):
        self.calls += 1
        assert url == f"{ISS}/.well-known/jwks.json"
        return self.data


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", BASE)
    monkeypatch.delenv("SUPABASE_JWT_SECRET", raising=False)
    auth.reset_key_cache()
    fake = FakeJWKS()
    monkeypatch.setattr(auth._KeyStore, "_fetch", lambda _store, url: fake(url))
    return fake


def claims(**over):
    now = int(time.time())
    base = {
        "iss": ISS, "aud": "authenticated", "sub": SUB, "iat": now, "exp": now + 3600,
        "role": "authenticated", "email": "Some.Body@gmail.com",
        "app_metadata": {"provider": "google", "providers": ["google"]},
        "user_metadata": {"email_verified": True},
    }
    base.update(over)
    return {k: v for k, v in base.items() if v is not None}


def sign(payload, key=_priv, alg="ES256", kid="k1"):
    return jwt.encode(payload, key, algorithm=alg, headers={"kid": kid} if kid else {})


def b64(d):
    return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()


def rejects(token, fragment=None):
    with pytest.raises(auth.AuthError) as e:
        auth.verify_token(token)
    if fragment:
        assert fragment in str(e.value)


# ---------------------------------------------------------------- accepted ---

def test_valid_google_token_is_accepted():
    out = auth.verify_token(sign(claims()))
    assert str(out["user_id"]) == SUB
    assert out["email_norm"] == "somebody@gmail.com"


def test_legacy_hs256_accepted_only_when_secret_configured(monkeypatch):
    tok = jwt.encode(claims(), "s3cret-s3cret-s3cret-s3cret-123456", algorithm="HS256")
    rejects(tok, "algorithm not allowed")
    monkeypatch.setenv("SUPABASE_JWT_SECRET", "s3cret-s3cret-s3cret-s3cret-123456")
    assert auth.verify_token(tok)["email_norm"] == "somebody@gmail.com"


# ------------------------------------------------------------- forged tokens ---

def test_alg_none_is_rejected():
    forged = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64(claims())}."
    rejects(forged)
    rejects(f"{b64({'alg': 'none', 'kid': 'k1'})}.{b64(claims())}.AAAA", "algorithm not allowed")


def test_algorithm_confusion_public_key_as_hmac_secret_is_rejected(monkeypatch):
    # Classic attack: sign with HS256 using the (public) PEM key as the secret.
    # PyJWT itself refuses to do this, so build the token by hand like an attacker would.
    import hashlib
    import hmac
    head = b64({"alg": "HS256", "typ": "JWT", "kid": "k1"})
    body = b64(claims())
    sig = base64.urlsafe_b64encode(hmac.new(_pub_pem, f"{head}.{body}".encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
    forged = f"{head}.{body}.{sig}"
    rejects(forged, "algorithm not allowed")                  # no legacy secret configured
    monkeypatch.setenv("SUPABASE_JWT_SECRET", "a-completely-different-secret-value-1234")
    rejects(forged, "invalid token")                          # secret configured, signature still wrong


def test_token_signed_with_a_different_key_is_rejected():
    rejects(sign(claims(), key=_other), "invalid token")


def test_tampered_payload_is_rejected():
    good = sign(claims())
    h, _p, s = good.split(".")
    evil = b64(claims(sub=str(uuid.uuid4()), email="victim@gmail.com"))
    rejects(f"{h}.{evil}.{s}", "invalid token")


def test_unknown_kid_is_rejected_and_refetches_are_rate_limited(env):
    for i in range(10):
        rejects(sign(claims(), kid=f"random-{i}"), "unknown signing key")
    assert env.calls == 1                       # one fetch, not ten


def test_missing_kid_rejected():
    rejects(sign(claims(), kid=None), "missing kid")


# ------------------------------------------------------------- bad claims ---

@pytest.mark.parametrize("over,fragment", [
    ({"exp": int(time.time()) - 100}, "invalid token"),
    ({"exp": None}, "invalid token"),
    ({"iat": None}, "invalid token"),
    ({"aud": "something-else"}, "invalid token"),
    ({"iss": "https://evil.example/auth/v1"}, "invalid token"),
    ({"sub": None}, "invalid token"),
    ({"sub": "not-a-uuid"}, "bad subject"),
    ({"role": "anon"}, "wrong role"),
    ({"role": None}, "wrong role"),
    ({"is_anonymous": True}, "anonymous"),
    ({"iat": int(time.time()) - 3 * 24 * 3600, "exp": int(time.time()) + 3600}, "token age"),
    ({"iat": int(time.time()) + 3600, "exp": int(time.time()) + 7200}, "invalid token"),
    ({"app_metadata": {"provider": "github", "providers": ["github"]}}, "provider"),
    ({"app_metadata": {"provider": "google", "providers": ["google", "github"]}}, "provider"),
    ({"app_metadata": {"provider": "phone", "providers": ["phone"]}}, "provider"),
    ({"app_metadata": {"provider": "google", "providers": "google"}}, "provider"),
    ({"app_metadata": {"provider": "google", "providers": []}}, "provider"),
    # A Microsoft identity linked onto another account is the "unverified email" takeover path.
    ({"app_metadata": {"provider": "google", "providers": ["google", "azure"]}}, "microsoft"),
    ({"app_metadata": {"provider": "email", "providers": ["email", "azure"]}}, "microsoft"),
    ({"app_metadata": {"provider": "azure", "providers": ["azure"]}, "user_metadata": {"email_verified": False}}, "not verified"),
    ({"app_metadata": {"provider": "email", "providers": ["email"]}, "user_metadata": {"email_verified": False}}, "not verified"),
    ({"app_metadata": {}}, "provider"),
    ({"user_metadata": {"email_verified": False}}, "not verified"),
    ({"user_metadata": {"email_verified": "true"}}, "not verified"),
    ({"user_metadata": {}}, "not verified"),
    ({"email": None}, "no email"),
    ({"email": "x@mailinator.com"}, "disposable"),
    ({"email": "no-at-sign"}, "bad email"),
])
def test_bad_claims_rejected(over, fragment):
    rejects(sign(claims(**over)), fragment)


@pytest.mark.parametrize("tok", ["", None, "abc", "a.b", "a.b.c.d", "x" * 5000])
def test_malformed_tokens_rejected(tok):
    rejects(tok)


def test_missing_supabase_url_fails_closed(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL")
    rejects(sign(claims()), "not configured")


def test_non_https_supabase_url_fails_closed(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "http://attacker.example")
    rejects(sign(claims()), "not configured")


def test_jwks_outage_fails_closed(env, monkeypatch):
    def boom(_s, _u):
        raise OSError("network down")
    monkeypatch.setattr(auth._KeyStore, "_fetch", boom)
    rejects(sign(claims()), "could not load")


# ----------------------------------------------------------- email handling ---

@pytest.mark.parametrize("raw,norm", [
    ("A.B.C+promo@Gmail.com", "abc@gmail.com"),
    ("abc@googlemail.com", "abc@gmail.com"),
    ("  First.Last@Company.co.uk ", "first.last@company.co.uk"),
    ("user+tag@company.com", "user@company.com"),         # +tags are aliases of one mailbox
    ("First.Last+x@Outlook.com", "first.last@outlook.com"),  # dots still matter outside Gmail
])
def test_email_normalisation(raw, norm):
    assert auth.normalise_email(raw) == norm


@pytest.mark.parametrize("bad", ["", "a", "a@b", "a@@b.com", "@gmail.com", "x@ gmail.com"])
def test_bad_emails(bad):
    with pytest.raises(auth.AuthError):
        auth.normalise_email(bad)


# -------------------------------------------------------- sign-in methods ---

def test_google_is_strong_and_may_relink():
    u = auth.verify_token(sign(claims()))
    assert (u["provider"], u["weak"], u["relink"]) == ("google", False, True)


def test_email_code_login_is_weak_and_may_relink():
    tok = sign(claims(email="someone@proton.me", app_metadata={"provider": "email", "providers": ["email"]},
                      user_metadata={}))                      # no email_verified claim: the code proved it
    u = auth.verify_token(tok)
    assert (u["provider"], u["weak"], u["relink"]) == ("email", True, True)


def test_microsoft_login_never_relinks():
    tok = sign(claims(email="someone@outlook.com", app_metadata={"provider": "azure", "providers": ["azure"]},
                      user_metadata={}))
    u = auth.verify_token(tok)
    assert (u["provider"], u["weak"], u["relink"]) == ("azure", False, False)


def test_google_account_with_email_linked_counts_as_weak():
    tok = sign(claims(app_metadata={"provider": "google", "providers": ["google", "email"]}))
    assert auth.verify_token(tok)["weak"] is True


def test_extra_blocked_domains_from_env(monkeypatch):
    monkeypatch.setenv("BLOCKED_EMAIL_DOMAINS", "bad.example, Spam.Test")
    rejects(sign(claims(email="a@spam.test")), "disposable")
    assert auth.verify_token(sign(claims()))["provider"] == "google"
