"""Tests for the credit/payment database layer against a real PostgreSQL.

Set TEST_DATABASE_URL to a database that already has db/schema.sql applied.
"""
import os
import threading
import uuid

import psycopg
import pytest

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", URL)
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("truncate app.payments, app.credit_ledger, app.trial_grants, app.accounts restart identity cascade")
    yield


import store  # noqa: E402  (after env fixture is defined; DATABASE_URL read lazily)

KW = dict(trial_credits=1, max_trials_per_ip=3, window_days=30)


def signup(email="a@gmail.com", ip="ip1", user=None, **over):
    kw = {**KW, **over}
    return store.ensure_account(user or uuid.uuid4(), email, email.lower(), ip, **kw)


def ledger_sum(account_id):
    with psycopg.connect(URL) as c:
        return c.execute("select coalesce(sum(delta),0) from app.credit_ledger where account_id=%s", (account_id,)).fetchone()[0]


def balance(account_id):
    with psycopg.connect(URL) as c:
        return c.execute("select credits from app.accounts where id=%s", (account_id,)).fetchone()[0]


def test_first_signup_gets_exactly_one_trial():
    a = signup()
    assert a["credits"] == 1 and a["trial_granted"] is True and a["trial_denied"] is False


def test_signing_in_again_does_not_grant_another_trial():
    u = uuid.uuid4()
    a1 = signup(user=u)
    assert store.begin_run(a1["account_id"], uuid.uuid4()) == 0
    a2 = signup(user=u)
    assert a2["account_id"] == a1["account_id"] and a2["credits"] == 0


def test_deleting_and_recreating_the_auth_user_does_not_reset_the_trial():
    a1 = signup(email="same@gmail.com")
    store.begin_run(a1["account_id"], uuid.uuid4())
    a2 = signup(email="same@gmail.com", user=uuid.uuid4())   # new auth user id, same email
    assert a2["account_id"] == a1["account_id"] and a2["credits"] == 0


def test_per_network_trial_cap():
    results = [signup(email=f"u{i}@gmail.com", ip="shared") for i in range(5)]
    assert [r["trial_granted"] for r in results] == [True, True, True, False, False]
    assert [r["credits"] for r in results] == [1, 1, 1, 0, 0]
    assert results[3]["trial_denied"] is True
    other = signup(email="far@gmail.com", ip="different")
    assert other["trial_granted"] is True


def test_no_credit_means_no_run():
    a = signup()
    assert store.begin_run(a["account_id"], uuid.uuid4()) == 0
    assert store.begin_run(a["account_id"], uuid.uuid4()) == -1
    assert balance(a["account_id"]) == 0


def test_concurrent_runs_cannot_overspend():
    a = signup()                                    # exactly 1 credit
    out, errs = [], []

    def go():
        try:
            out.append(store.begin_run(a["account_id"], uuid.uuid4()))
        except Exception as e:                      # pragma: no cover
            errs.append(e)

    ts = [threading.Thread(target=go) for _ in range(30)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    assert sorted(out).count(0) == 1 and out.count(-1) == 29
    assert balance(a["account_id"]) == 0


def test_refund_is_once_only_and_only_for_charged_runs():
    a = signup()
    run = uuid.uuid4()
    assert store.refund_run(a["account_id"], run) is False        # never charged
    assert store.begin_run(a["account_id"], run) == 0
    assert store.refund_run(a["account_id"], run) is True
    assert store.refund_run(a["account_id"], run) is False        # second refund refused
    assert balance(a["account_id"]) == 1
    other = signup(email="b@gmail.com", ip="ip2")
    assert store.refund_run(other["account_id"], run) is False    # someone else's run


def pay(account_id, ref=None, credits=5, amount=500, cur="USD"):
    ref = ref or "cr_" + uuid.uuid4().hex
    assert store.create_payment(account_id, ref, "pack_5", credits, amount, cur, 5) is True
    return ref


def test_payment_credits_added_once_even_when_delivered_many_times_at_once():
    a = signup()
    ref = pay(a["account_id"])
    res = []
    ts = [threading.Thread(target=lambda: res.append(store.fulfill_payment(ref, 500, "USD"))) for _ in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert res.count("fulfilled") == 1 and res.count("already_fulfilled") == 19
    assert balance(a["account_id"]) == 1 + 5


def test_wrong_amount_or_currency_is_rejected_and_not_credited():
    a = signup()
    ref = pay(a["account_id"], amount=500, cur="USD")
    assert store.fulfill_payment(ref, 50, "USD") == "mismatch"
    assert store.fulfill_payment(ref, 500, "NGN") == "mismatch"
    assert balance(a["account_id"]) == 1
    assert store.fulfill_payment(ref, 500, "usd") == "fulfilled"   # case-insensitive currency
    assert balance(a["account_id"]) == 6


def test_unknown_reference():
    assert store.fulfill_payment("cr_does_not_exist", 500, "USD") == "unknown"


def test_pending_checkout_cap():
    a = signup()
    for _ in range(5):
        pay(a["account_id"])
    assert store.create_payment(a["account_id"], "cr_x", "pack_5", 5, 500, "USD", 5) is False


def test_ledger_always_matches_balance():
    a = signup()
    r1, r2 = uuid.uuid4(), uuid.uuid4()
    store.begin_run(a["account_id"], r1)
    store.refund_run(a["account_id"], r1)
    store.begin_run(a["account_id"], r2)
    store.fulfill_payment(pay(a["account_id"], credits=10, amount=900), 900, "USD")
    assert ledger_sum(a["account_id"]) == balance(a["account_id"]) == 10


def test_balance_can_never_go_negative():
    a = signup()
    with psycopg.connect(URL) as c:
        with pytest.raises(psycopg.errors.CheckViolation):
            c.execute("update app.accounts set credits = -1 where id=%s", (a["account_id"],))


def test_api_roles_cannot_touch_the_tables():
    a = signup()
    for role in ("anon", "authenticated"):
        with psycopg.connect(URL, autocommit=True) as c:
            c.execute(f"set role {role}")
            for stmt in ("select * from app.accounts", "update app.accounts set credits = 999",
                         "select app.begin_run(gen_random_uuid(), gen_random_uuid())"):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    c.execute(stmt)
