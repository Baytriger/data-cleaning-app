"""Database access for accounts, credits and payments.

All money-relevant logic lives in SQL functions (see db/schema.sql) so that it is
atomic. This module only opens a short-lived connection per request, which suits
serverless hosts, and calls those functions with bound parameters (never string
formatting), so there is no SQL injection surface.
"""
import os
from contextlib import contextmanager

import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row


class StoreNotConfigured(RuntimeError):
    pass


def _conninfo() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise StoreNotConfigured("DATABASE_URL is not set")
    parts = conninfo_to_dict(url)
    host = parts.get("host", "")
    # Never talk to a remote database without TLS.
    if "sslmode" not in parts and host not in ("", "localhost", "127.0.0.1", "::1"):
        parts["sslmode"] = "require"
    parts.setdefault("connect_timeout", "5")
    return make_conninfo(**parts)


@contextmanager
def tx():
    """One transaction per request; committed on success, rolled back on error."""
    # prepare_threshold=None: required by Supabase's transaction pooler.
    conn = psycopg.connect(_conninfo(), row_factory=dict_row, prepare_threshold=None)
    try:
        with conn.cursor() as cur:
            cur.execute("set local statement_timeout = '8s'")
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


class EmailConflict(Exception):
    """This email already belongs to an account that this sign-in method may not take over."""


def ensure_account(user_id, email, email_norm, ip_hash, *, trial_credits, max_trials_per_ip, window_days,
                   weak=False, relink=True, weak_hourly=40):
    try:
        with tx() as conn:
            row = conn.execute(
                "select * from app.ensure_account(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (user_id, email, email_norm, ip_hash, trial_credits, max_trials_per_ip, window_days,
                 weak, relink, weak_hourly),
            ).fetchone()
    except psycopg.errors.RaiseException as e:
        if "email_conflict" in str(e):
            raise EmailConflict() from e
        raise
    return row


def has_purchased(account_id) -> bool:
    """True once the account has completed at least one paid pack (unlocks dashboards)."""
    with tx() as conn:
        return conn.execute(
            "select exists (select 1 from app.payments where account_id = %s and status = 'paid') as ok",
            (account_id,),
        ).fetchone()["ok"]


def get_account(user_id):
    with tx() as conn:
        return conn.execute(
            "select id as account_id, credits, trial_granted from app.accounts where user_id = %s",
            (user_id,),
        ).fetchone()


def begin_run(account_id, run_id) -> int:
    """Spend one credit. Returns the balance afterwards, or -1 if there was none."""
    with tx() as conn:
        return conn.execute("select app.begin_run(%s, %s) as left", (account_id, run_id)).fetchone()["left"]


def refund_run(account_id, run_id) -> bool:
    with tx() as conn:
        return conn.execute("select app.refund_run(%s, %s) as ok", (account_id, run_id)).fetchone()["ok"]


def create_payment(account_id, reference, pack, credits, amount_minor, currency, max_pending) -> bool:
    with tx() as conn:
        return conn.execute(
            "select app.create_payment(%s, %s, %s, %s, %s, %s, %s) as ok",
            (account_id, reference, pack, credits, amount_minor, currency, max_pending),
        ).fetchone()["ok"]


def get_payment(reference):
    with tx() as conn:
        return conn.execute(
            "select reference, account_id, pack, credits, amount_minor, currency, status "
            "from app.payments where reference = %s",
            (reference,),
        ).fetchone()


def fulfill_payment(reference, amount_minor, currency) -> str:
    with tx() as conn:
        return conn.execute(
            "select app.fulfill_payment(%s, %s, %s) as status",
            (reference, amount_minor, currency),
        ).fetchone()["status"]
