"""End-to-end tests of the web app: real Postgres, real Flask, forged logins and
simulated Paystack. Set TEST_DATABASE_URL (database with db/schema.sql applied)."""
import hashlib
import hmac
import io
import json
import os
import threading
import time
import uuid

import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")

BASE = "https://proj.supabase.co"
ISS = f"{BASE}/auth/v1"
SECRET = "sk_test_abc123"
PRIV = ec.generate_private_key(ec.SECP256R1())


@pytest.fixture()
def env(monkeypatch):
    for k, v in {
        "SUPABASE_URL": BASE, "SUPABASE_ANON_KEY": "anon-public", "DATABASE_URL": URL,
        "IP_HASH_KEY": "x" * 32, "PAYSTACK_SECRET_KEY": SECRET, "APP_BASE_URL": "https://app.example",
        "MAX_ROWS": "400",
    }.items():
        monkeypatch.setenv(k, v)
    for k in ("VERCEL", "TRUSTED_PROXY_HOPS", "PAYSTACK_CURRENCIES", "SUPABASE_JWT_SECRET"):
        monkeypatch.delenv(k, raising=False)
    import auth
    auth.reset_key_cache()
    jwk = jwt.algorithms.ECAlgorithm.to_jwk(PRIV.public_key(), as_dict=True)
    jwk["kid"] = "k1"
    monkeypatch.setattr(auth._KeyStore, "_fetch", lambda _s, _u: {"keys": [jwk]})
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("truncate app.payments, app.credit_ledger, app.trial_grants, app.accounts restart identity cascade")


@pytest.fixture()
def client(env):
    import app as A
    A.app.testing = False           # exercise the real error handlers
    return A.app.test_client()


def token(email="user@gmail.com", sub=None, **over):
    now = int(time.time())
    c = {"iss": ISS, "aud": "authenticated", "sub": sub or str(uuid.uuid4()), "iat": now, "exp": now + 3600,
         "role": "authenticated", "email": email,
         "app_metadata": {"provider": "google", "providers": ["google"]},
         "user_metadata": {"email_verified": True}}
    c.update(over)
    return jwt.encode(c, PRIV, algorithm="ES256", headers={"kid": "k1"})


def H(tok=None, **extra):
    return {"Authorization": f"Bearer {tok or token()}", **extra}


def csv_upload(rows=30):
    body = "id,city,amount\n" + "\n".join(f"{i},{'Lagos' if i % 2 else 'Abuja'},{10 + i}" for i in range(rows)) + "\n"
    return {"file": (io.BytesIO(body.encode()), "t.csv")}


def balance(email_norm):
    with psycopg.connect(URL) as c:
        r = c.execute("select credits from app.accounts where email_norm=%s", (email_norm,)).fetchone()
    return r[0] if r else None


# ------------------------------------------------------------------- gate ---

def test_run_requires_login(client):
    assert client.post("/run", data=csv_upload()).status_code == 401
    assert client.post("/run", data=csv_upload(), headers={"Authorization": "Bearer junk.junk.junk"}).status_code == 401
    assert client.post("/run", data=csv_upload(), headers={"Authorization": "Basic abc"}).status_code == 401


def test_one_free_run_then_payment_required(client):
    tok = token("one@gmail.com")
    r1 = client.post("/run", data=csv_upload(), headers=H(tok), content_type="multipart/form-data")
    assert r1.status_code == 200, r1.get_data(as_text=True)
    j = r1.get_json()
    assert j["credits_left"] == 0 and set(j["files"]) == {"clean", "anomaly", "errors"}
    r2 = client.post("/run", data=csv_upload(), headers=H(tok), content_type="multipart/form-data")
    assert r2.status_code == 402 and r2.get_json()["code"] == "no_credits"
    assert "files" not in r2.get_json()


def test_second_account_cannot_reuse_the_first_accounts_trial(client):
    client.post("/run", data=csv_upload(), headers=H(token("same@gmail.com")), content_type="multipart/form-data")
    # same person, brand-new auth user id and a dotted/plus Gmail variant of the same address
    r = client.post("/run", data=csv_upload(), headers=H(token("s.a.m.e+x@gmail.com")), content_type="multipart/form-data")
    assert r.status_code == 402


def test_failed_run_is_refunded_and_leaks_nothing(client, monkeypatch):
    import app as A
    monkeypatch.setattr(A, "run_pipeline", lambda *a, **k: (_ for _ in ()).throw(ValueError("secret internal detail /srv/x.py")))
    tok = token("fail@gmail.com")
    r = client.post("/run", data=csv_upload(), headers=H(tok), content_type="multipart/form-data")
    assert r.status_code == 500
    body = r.get_data(as_text=True)
    assert "secret internal detail" not in body and "Traceback" not in body and ".py" not in body
    assert balance("fail@gmail.com") == 1                      # credit given back


def test_bad_input_never_costs_a_credit(client):
    tok = token("bad@gmail.com")
    h = H(tok)
    assert client.post("/run", data={}, headers=h, content_type="multipart/form-data").status_code == 400
    bad = {"file": (io.BytesIO(b"\xff\xfe\x00not utf8"), "x.csv")}
    assert client.post("/run", data=bad, headers=h, content_type="multipart/form-data").status_code == 400
    one_col = {"file": (io.BytesIO(b"a\n1\n2\n"), "x.csv")}
    assert client.post("/run", data=one_col, headers=h, content_type="multipart/form-data").status_code == 400
    big = client.post("/run", data=csv_upload(rows=500), headers=h, content_type="multipart/form-data")
    assert big.status_code == 413
    assert balance("bad@gmail.com") == 1


def test_concurrent_runs_on_one_credit_only_one_succeeds(client):
    tok = token("race@gmail.com")
    client.get("/api/me", headers=H(tok))                       # create the account first
    codes = []

    def go():
        codes.append(client.post("/run", data=csv_upload(), headers=H(tok), content_type="multipart/form-data").status_code)

    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(codes) == [200] + [402] * 7
    assert balance("race@gmail.com") == 0


def test_spoofed_forwarded_for_header_cannot_dodge_the_network_cap(client):
    results = []
    for i in range(5):
        r = client.get("/api/me", headers=H(token(f"farm{i}@gmail.com"), **{"X-Forwarded-For": f"203.0.113.{i}", "X-Real-IP": f"198.51.100.{i}"}))
        results.append(r.get_json()["credits"])
    assert results == [1, 1, 1, 0, 0]                           # default cap is 3 trials per network


def test_me_reports_balance(client):
    j = client.get("/api/me", headers=H(token("me@gmail.com"))).get_json()
    assert j["credits"] == 1 and j["trial_granted"] is True and j["email"] == "me@gmail.com"


# --------------------------------------------------------------- payments ---

def sign(raw: bytes) -> str:
    return hmac.new(SECRET.encode(), raw, hashlib.sha512).hexdigest()


def start_checkout(client, tok, pack="pack_5", currency="USD", monkeypatch=None):
    import billing
    captured = {}

    def fake_init(email, amount, cur, ref, cb, pack_id):
        captured.update(email=email, amount=amount, cur=cur, ref=ref, cb=cb, pack=pack_id)
        return "https://checkout.paystack.com/abc"

    monkeypatch.setattr(billing, "initialize", fake_init)
    r = client.post("/api/checkout", json={"pack": pack, "currency": currency}, headers=H(tok))
    return r, captured


def paystack_says(monkeypatch, status="success", amount=500, currency="USD"):
    import billing
    monkeypatch.setattr(billing, "verify", lambda ref: {"status": status, "reference": ref, "amount": amount, "currency": currency})


def post_webhook(client, ref, event="charge.success", sig=None):
    raw = json.dumps({"event": event, "data": {"reference": ref, "status": "success", "amount": 1}}).encode()
    return client.post("/api/paystack/webhook", data=raw, content_type="application/json",
                       headers={"x-paystack-signature": sig if sig is not None else sign(raw)})


def test_checkout_uses_server_side_price_not_client_price(client, monkeypatch):
    tok = token("buy@gmail.com")
    import billing
    seen = {}
    monkeypatch.setattr(billing, "initialize", lambda e, a, c, r, cb, p: seen.update(a=a, c=c) or "https://checkout.paystack.com/x")
    r = client.post("/api/checkout", json={"pack": "pack_20", "currency": "usd", "amount": 1, "price": 1, "credits": 9999}, headers=H(tok))
    assert r.status_code == 200
    assert seen == {"a": 1500, "c": "USD"}


@pytest.mark.parametrize("body", [{}, {"pack": "nope", "currency": "USD"}, {"pack": "pack_5", "currency": "EUR"},
                                  {"pack": ["pack_5"], "currency": "USD"}, {"pack": "pack_5"}])
def test_checkout_rejects_bad_requests(client, body):
    assert client.post("/api/checkout", json=body, headers=H()).status_code == 400


def test_checkout_requires_login(client):
    assert client.post("/api/checkout", json={"pack": "pack_5", "currency": "USD"}).status_code == 401


def test_checkout_pending_cap(client, monkeypatch):
    tok = token("spam@gmail.com")
    codes = [start_checkout(client, tok, monkeypatch=monkeypatch)[0].status_code for _ in range(7)]
    assert codes == [200] * 5 + [429] * 2


def test_webhook_credits_once_and_ignores_replays(client, monkeypatch):
    tok = token("pay@gmail.com")
    r, cap = start_checkout(client, tok, monkeypatch=monkeypatch)
    assert r.status_code == 200 and cap["amount"] == 500 and cap["cb"] == "https://app.example/"
    paystack_says(monkeypatch)
    assert post_webhook(client, cap["ref"]).get_json()["outcome"] == "fulfilled"
    assert balance("pay@gmail.com") == 1 + 5
    assert post_webhook(client, cap["ref"]).get_json()["outcome"] == "already_fulfilled"
    assert balance("pay@gmail.com") == 6


def test_webhook_with_bad_or_missing_signature_is_rejected(client, monkeypatch):
    tok = token("sig@gmail.com")
    _, cap = start_checkout(client, tok, monkeypatch=monkeypatch)
    paystack_says(monkeypatch)
    assert post_webhook(client, cap["ref"], sig="0" * 128).status_code == 401
    assert post_webhook(client, cap["ref"], sig="").status_code == 401
    raw = b'{"event":"charge.success","data":{"reference":"%s"}}' % cap["ref"].encode()
    assert client.post("/api/paystack/webhook", data=raw, content_type="application/json").status_code == 401
    # signature made with a different secret
    other = hmac.new(b"sk_test_other", raw, hashlib.sha512).hexdigest()
    assert client.post("/api/paystack/webhook", data=raw, content_type="application/json", headers={"x-paystack-signature": other}).status_code == 401
    assert balance("sig@gmail.com") == 1


def test_webhook_claiming_success_is_not_enough_paystack_must_confirm(client, monkeypatch):
    tok = token("liar@gmail.com")
    _, cap = start_checkout(client, tok, monkeypatch=monkeypatch)
    paystack_says(monkeypatch, status="abandoned")
    assert post_webhook(client, cap["ref"]).get_json()["outcome"] == "not_paid"
    assert balance("liar@gmail.com") == 1


def test_underpayment_or_wrong_currency_is_not_credited(client, monkeypatch):
    tok = token("cheap@gmail.com")
    _, cap = start_checkout(client, tok, monkeypatch=monkeypatch)
    paystack_says(monkeypatch, amount=100)
    assert post_webhook(client, cap["ref"]).get_json()["outcome"] == "mismatch"
    paystack_says(monkeypatch, amount=500, currency="NGN")
    assert post_webhook(client, cap["ref"]).get_json()["outcome"] == "mismatch"
    assert balance("cheap@gmail.com") == 1


def test_webhook_ignores_other_events_and_junk(client, monkeypatch):
    paystack_says(monkeypatch)
    assert post_webhook(client, "cr-" + "0" * 32, event="transfer.success").get_json()["ignored"] is True
    assert post_webhook(client, "not-a-reference").get_json()["ignored"] is True
    raw = b"not json"
    assert client.post("/api/paystack/webhook", data=raw, headers={"x-paystack-signature": sign(raw)}).status_code == 400
    assert post_webhook(client, "cr-" + "0" * 32).get_json()["outcome"] == "unknown"


def test_webhook_asks_paystack_to_retry_when_it_cannot_verify(client, monkeypatch):
    import billing
    tok = token("retry@gmail.com")
    _, cap = start_checkout(client, tok, monkeypatch=monkeypatch)
    monkeypatch.setattr(billing, "verify", lambda ref: (_ for _ in ()).throw(billing.PaystackError("down")))
    assert post_webhook(client, cap["ref"]).status_code == 502


def test_return_page_verification_works_and_is_private(client, monkeypatch):
    owner, thief = token("owner@gmail.com"), token("thief@gmail.com")
    _, cap = start_checkout(client, owner, monkeypatch=monkeypatch)
    paystack_says(monkeypatch)
    assert client.get(f"/api/payments/verify?reference={cap['ref']}", headers=H(thief)).status_code == 404
    assert client.get("/api/payments/verify?reference=cr-nonsense", headers=H(owner)).status_code == 400
    r = client.get(f"/api/payments/verify?reference={cap['ref']}", headers=H(owner))
    assert r.status_code == 200 and r.get_json() == {"status": "paid", "credits": 6}
    assert client.get(f"/api/payments/verify?reference={cap['ref']}", headers=H(owner)).get_json()["credits"] == 6


def test_packs_endpoint_is_public_and_complete(client):
    j = client.get("/api/packs").get_json()
    assert j["currencies"] == ["USD", "NGN"]
    assert [p["id"] for p in j["packs"]] == ["pack_5", "pack_20", "pack_50"]
    assert j["packs"][0]["prices"]["USD"] == "$5.00"


# ------------------------------------------------------- headers & hygiene ---

def test_security_headers_and_nonce_csp(client):
    r = client.get("/")
    assert r.status_code == 200
    csp = r.headers["Content-Security-Policy"]
    assert "script-src 'self' 'nonce-" in csp and "'unsafe-inline'" not in csp.split("style-src-attr")[0]
    assert "frame-ancestors 'none'" in csp and "object-src 'none'" in csp and "base-uri 'none'" in csp
    assert BASE in csp.split("connect-src")[1]
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["X-Frame-Options"] == "DENY"
    nonce = csp.split("'nonce-")[1].split("'")[0]
    html = r.get_data(as_text=True)
    assert f'nonce="{nonce}"' in html
    assert csp.split("'nonce-")[1].split("'")[0] != client.get("/").headers["Content-Security-Policy"].split("'nonce-")[1].split("'")[0]
    assert "Strict-Transport-Security" in client.get("/", headers={"X-Forwarded-Proto": "https"}).headers


def test_api_responses_are_not_cached_and_errors_are_json_without_internals(client):
    r = client.post("/run", data=csv_upload())
    assert r.headers["Cache-Control"] == "no-store" and r.is_json
    r = client.get("/api/does-not-exist")
    assert r.status_code == 404 and r.is_json
    r = client.post("/api/me")                                   # wrong method
    assert r.status_code == 405 and r.is_json


def test_no_secrets_in_served_page(client):
    html = client.get("/").get_data(as_text=True)
    for secret in (SECRET, "x" * 32, URL):
        assert secret not in html
    assert "anon-public" in html                                 # the public anon key is meant to be public


def test_oversized_upload_rejected_by_server(client):
    big = {"file": (io.BytesIO(b"a,b\n" + b"1,2\n" * 900_000), "big.csv")}
    r = client.post("/run", data=big, headers=H(), content_type="multipart/form-data")
    assert r.status_code == 413


# ================================================================= sign-in methods ===

def email_token(email, **over):
    return token(email, app_metadata={"provider": "email", "providers": ["email"]}, user_metadata={}, **over)


def azure_token(email, **over):
    return token(email, app_metadata={"provider": "azure", "providers": ["azure"]}, user_metadata={}, **over)


def run_as(client, tok, ip="10.0.0.1"):
    return client.post("/run", data=csv_upload(), headers=H(tok), content_type="multipart/form-data",
                       environ_overrides={"REMOTE_ADDR": ip})


def test_email_code_user_gets_one_trial(client):
    assert run_as(client, email_token("fresh@proton.me")).status_code == 200
    assert run_as(client, email_token("fresh@proton.me")).status_code == 402


def test_second_email_trial_from_same_network_is_denied_but_google_is_unaffected(client):
    assert run_as(client, email_token("a1@proton.me"), "10.0.0.9").status_code == 200
    assert run_as(client, email_token("a2@proton.me"), "10.0.0.9").status_code == 402     # strict email cap
    assert run_as(client, token("g1@gmail.com"), "10.0.0.9").status_code == 200           # Google counted separately


def test_global_hourly_brake_on_email_trials(client, monkeypatch):
    monkeypatch.setenv("MAX_EMAIL_TRIALS_PER_HOUR", "2")
    codes = [run_as(client, email_token(f"bot{i}@proton.me"), f"10.1.0.{i}").status_code for i in range(4)]
    assert codes == [200, 200, 402, 402]
    assert run_as(client, token("human@gmail.com"), "10.1.0.77").status_code == 200       # real users still fine


def test_plus_tags_cannot_mint_extra_trials_on_any_provider(client):
    assert run_as(client, email_token("same+1@proton.me"), "10.2.0.1").status_code == 200
    assert run_as(client, email_token("same+2@proton.me"), "10.2.0.2").status_code == 402
    assert balance("same@proton.me") == 0


def test_email_login_cannot_get_a_second_trial_for_a_google_address(client):
    assert run_as(client, token("a.b@gmail.com"), "10.3.0.1").status_code == 200
    assert run_as(client, email_token("ab+tag@gmail.com"), "10.3.0.2").status_code == 402


def test_microsoft_login_works_for_a_new_address(client):
    assert run_as(client, azure_token("new@outlook.com"), "10.4.0.1").status_code == 200


def test_microsoft_login_cannot_take_over_an_existing_account(client):
    owner = token("victim@outlook.com")                      # e.g. a Google account using an Outlook address
    assert run_as(client, owner, "10.5.0.1").status_code == 200
    r = run_as(client, azure_token("victim@outlook.com"), "10.5.0.2")
    assert r.status_code == 409 and "created another way" in r.get_json()["error"]
    # and the owner is unaffected
    assert client.get("/api/me", headers=H(owner)).status_code == 200


def test_unlisted_providers_and_linked_microsoft_are_refused(client):
    for meta in ({"provider": "github", "providers": ["github"]},
                 {"provider": "email", "providers": ["email", "azure"]},
                 {"provider": "phone", "providers": ["phone"]}):
        assert client.get("/api/me", headers=H(token("x@gmail.com", app_metadata=meta))).status_code == 401


# =================================================================== dashboards ===

DASH_CSV = ("city,product,qty,amount,when\n"
            "Lagos,A,1,10,2026-01-03\nLagos,B,2,20,2026-01-20\nAbuja,A,3,30,2026-02-02\n"
            "Abuja,B,4,40,2026-02-15\nIlorin,A,5,50,2026-03-01\n")


def jpost(client, path, tok, body):
    return client.post(path, json=body, headers=H(tok))


def make_paid(client, monkeypatch, email):
    tok = token(email)
    _, cap = start_checkout(client, tok, monkeypatch=monkeypatch)
    paystack_says(monkeypatch)
    assert post_webhook(client, cap["ref"]).get_json()["outcome"] == "fulfilled"
    return tok


def test_dashboard_endpoints_need_login(client):
    assert client.post("/api/dashboard", json={"csv": DASH_CSV, "kpis": []}).status_code == 401
    assert client.post("/api/dashboard/columns", json={"csv": DASH_CSV}).status_code == 401


def test_free_trial_users_cannot_use_dashboards_even_after_their_free_run(client):
    tok = token("trial@gmail.com")
    assert run_as(client, tok).status_code == 200
    assert client.get("/api/me", headers=H(tok)).get_json()["dashboards"] is False
    for path, body in (("/api/dashboard/columns", {"csv": DASH_CSV}),
                       ("/api/dashboard", {"csv": DASH_CSV, "kpis": [{"kind": "tile", "agg": "count"}]})):
        r = jpost(client, path, tok, body)
        assert r.status_code == 402 and r.get_json()["code"] == "paid_required"
        assert "kpis" not in r.get_json() and "columns" not in r.get_json()


def test_a_pending_unpaid_checkout_does_not_unlock_dashboards(client, monkeypatch):
    tok = token("pending@gmail.com")
    start_checkout(client, tok, monkeypatch=monkeypatch)
    assert client.get("/api/me", headers=H(tok)).get_json()["dashboards"] is False


def test_any_purchase_unlocks_dashboards_with_correct_numbers(client, monkeypatch):
    tok = make_paid(client, monkeypatch, "buyer@gmail.com")
    assert client.get("/api/me", headers=H(tok)).get_json()["dashboards"] is True

    cols = jpost(client, "/api/dashboard/columns", tok, {"csv": DASH_CSV}).get_json()
    kinds = {c["name"]: c["kind"] for c in cols["columns"]}
    assert kinds == {"city": "category", "product": "category", "qty": "numeric", "amount": "numeric", "when": "date"}
    assert cols["suggested"] and cols["rows"] == 5

    kpis = [
        {"kind": "tile", "agg": "sum", "metric": "amount"},
        {"kind": "tile", "agg": "mean", "metric": "qty"},
        {"kind": "tile", "agg": "count", "metric": None},
        {"kind": "bar", "agg": "sum", "metric": "amount", "by": "city"},
        {"kind": "line", "agg": "sum", "metric": "amount", "by": "when"},
    ]
    r = jpost(client, "/api/dashboard", tok, {"csv": DASH_CSV, "kpis": kpis})
    assert r.status_code == 200
    out = r.get_json()["kpis"]
    assert out[0]["value"] == 150 and out[1]["value"] == 3 and out[2]["value"] == 5
    assert [(p["label"], p["value"]) for p in out[3]["series"]] == [("Abuja", 70), ("Ilorin", 50), ("Lagos", 30)]
    assert len(out[4]["series"]) >= 2 and sum(p["value"] for p in out[4]["series"]) == 150
    assert all(k["how"] for k in out)                       # every KPI explains how it was calculated


@pytest.mark.parametrize("kpis", [
    "not a list", [], [{"kind": "pie", "agg": "sum", "metric": "amount"}],
    [{"kind": "tile", "agg": "sum", "metric": "city"}],                 # sum of text
    [{"kind": "tile", "agg": "sum", "metric": "nope"}],                 # unknown column
    [{"kind": "tile", "agg": "__import__", "metric": "amount"}],        # not on the allow-list
    [{"kind": "bar", "agg": "sum", "metric": "amount", "by": "amount"}],
    [{"kind": "line", "agg": "sum", "metric": "amount", "by": "city"}],
    [{"kind": "tile", "agg": "count"}] * 11,
    ["x"],
])
def test_dashboard_rejects_bad_kpi_definitions(client, monkeypatch, kpis):
    tok = make_paid(client, monkeypatch, "careful@gmail.com")
    r = jpost(client, "/api/dashboard", tok, {"csv": DASH_CSV, "kpis": kpis})
    assert r.status_code == 400 and "Traceback" not in r.get_data(as_text=True)


def test_dashboard_rejects_bad_data(client, monkeypatch):
    tok = make_paid(client, monkeypatch, "data@gmail.com")
    for csv in ("", None, 5, "a,b\n", "a,b\n" + "1,2\n" * 450):             # MAX_ROWS is 400 in tests
        assert jpost(client, "/api/dashboard/columns", tok, {"csv": csv}).status_code == 400
    assert client.post("/api/dashboard", data="junk", headers=H(tok)).status_code == 400


def test_dashboard_demo_is_public_and_uses_only_sample_data(client):
    r = client.get("/api/dashboard/demo")
    j = r.get_json()
    assert r.status_code == 200 and j["demo"] is True and j["rows"] > 100
    assert any(k["kind"] == "bar" for k in j["kpis"]) and any(k["kind"] == "line" for k in j["kpis"])


# ----------------------------------------------------- more charts and filters ---

BIG_CSV = ("city,product,qty,amount,when\n"
           + "".join(f"{c},{p},{q},{a},{d}\n" for c, p, q, a, d in [
               ("Lagos", "A", 1, 10, "2026-01-03"), ("Lagos", "B", 2, 25, "2026-01-20"),
               ("Abuja", "A", 3, 30, "2026-02-02"), ("Abuja", "B", 4, 41, "2026-02-15"),
               ("Ilorin", "A", 5, 52, "2026-03-01"), ("Ilorin", "C", 6, 60, "2026-03-09"),
               ("Kano", "C", 7, 71, "2026-03-20"), ("Kano", "A", 8, 79, "2026-03-28")]))


def build(client, tok, kpis, filters=None):
    return jpost(client, "/api/dashboard", tok, {"csv": BIG_CSV, "kpis": kpis, **({"filters": filters} if filters else {})})


def test_pie_histogram_scatter_and_period_change(client, monkeypatch):
    tok = make_paid(client, monkeypatch, "charts@gmail.com")
    r = build(client, tok, [
        {"kind": "pie", "agg": "sum", "metric": "amount", "by": "city"},
        {"kind": "hist", "metric": "amount"},
        {"kind": "scatter", "metric": "amount", "by": "qty"},
        {"kind": "tile", "agg": "sum", "metric": "amount", "by": "when", "compare": True},
    ])
    assert r.status_code == 200, r.get_data(as_text=True)
    pie, hist, sc, tile = r.get_json()["kpis"]
    assert abs(sum(p["pct"] for p in pie["series"]) - 100) < 0.3
    assert pie["series"][0]["label"] == "Kano" or pie["series"][0]["label"] == "Ilorin"
    assert sum(b["value"] for b in hist["series"]) == 8 and len(hist["series"]) == 10
    assert len(sc["points"]) == 8 and sc["value"] > 0.99                     # amount rises with qty
    # latest month is 2026-03 (52+60+71+79 = 262) vs 2026-02 (30+41 = 71)
    assert (tile["value"], tile["previous"], tile["period"]) == (262, 71, "2026-03")
    assert tile["change_pct"] == round((262 - 71) / 71 * 100, 1)


def test_filters_narrow_every_chart_and_report_row_counts(client, monkeypatch):
    tok = make_paid(client, monkeypatch, "filt@gmail.com")
    r = build(client, tok, [{"kind": "tile", "agg": "count"}, {"kind": "tile", "agg": "sum", "metric": "amount"}],
              [{"col": "city", "in": ["Lagos", "Abuja"]}, {"col": "qty", "min": 2}, {"col": "when", "to": "2026-02-10"}])
    j = r.get_json()
    assert r.status_code == 200 and (j["rows"], j["total_rows"]) == (2, 8)       # Lagos B and Abuja A
    assert [k["value"] for k in j["kpis"]] == [2, 55]


@pytest.mark.parametrize("filters", [
    [{"col": "nope", "in": ["x"]}], [{"col": "city", "in": []}], [{"col": "city", "in": [1]}],
    [{"col": "city", "in": ["Nowhere"]}],                                        # matches nothing
    [{"col": "qty", "min": "abc"}], [{"col": "qty", "min": 1e999}],
    [{"col": "when", "from": "not a date"}], "bad", [{"col": "city", "in": ["Lagos"]}] * 6, [5],
])
def test_bad_filters_are_rejected_cleanly(client, monkeypatch, filters):
    tok = make_paid(client, monkeypatch, "badf@gmail.com")
    r = build(client, tok, [{"kind": "tile", "agg": "count"}], filters)
    assert r.status_code == 400 and "Traceback" not in r.get_data(as_text=True)


@pytest.mark.parametrize("kpi", [
    {"kind": "pie", "agg": "mean", "metric": "amount", "by": "city"},              # shares need sum/count
    {"kind": "pie", "agg": "sum", "metric": "amount", "by": "amount"},
    {"kind": "hist", "metric": "city"}, {"kind": "hist"},
    {"kind": "scatter", "metric": "amount", "by": "city"}, {"kind": "scatter", "metric": "amount"},
    {"kind": "tile", "agg": "sum", "metric": "amount", "by": "city", "compare": True},   # compare needs a date
])
def test_bad_new_kpi_definitions_rejected(client, monkeypatch, kpi):
    tok = make_paid(client, monkeypatch, "badk@gmail.com")
    assert build(client, tok, [kpi]).status_code == 400


def test_pie_groups_small_slices_into_other_and_refuses_negative_totals(client, monkeypatch):
    tok = make_paid(client, monkeypatch, "pie@gmail.com")
    rows = "".join(f"g{i},{10 - i % 3}\n" for i in range(10))
    r = jpost(client, "/api/dashboard", tok, {"csv": "grp,val\n" + rows,
              "kpis": [{"kind": "pie", "agg": "sum", "metric": "val", "by": "grp"}]})
    labels = [p["label"] for p in r.get_json()["kpis"][0]["series"]]
    assert r.status_code == 200 and len(labels) == 7 and labels[-1] == "Other"
    neg = jpost(client, "/api/dashboard", tok, {"csv": "grp,val\na,-5\nb,-6\nc,2\n",
                "kpis": [{"kind": "pie", "agg": "sum", "metric": "val", "by": "grp"}]})
    assert neg.status_code == 400


def test_filters_and_new_charts_are_still_paid_only(client):
    tok = token("free@gmail.com")
    assert jpost(client, "/api/dashboard", tok, {"csv": BIG_CSV, "kpis": [{"kind": "hist", "metric": "amount"}]}).status_code == 402
