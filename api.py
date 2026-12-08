"""JSON API: account balance, credit packs, checkout, and the Paystack webhook."""
import json
import logging

from flask import Blueprint, g, jsonify, request

import billing
import dashboard
import store
from security import cfg, error_response as _error, login_required

log = logging.getLogger("app.api")
bp = Blueprint("api", __name__, url_prefix="/api")


def _can_dashboard() -> bool:
    """Dashboards are included with any purchased pack."""
    try:
        return store.has_purchased(g.account["account_id"])
    except Exception:
        log.exception("purchase check failed")
        return False


@bp.get("/me")
@login_required
def me():
    a = g.account
    return jsonify({
        "email": g.user["email"],
        "credits": a["credits"],
        "trial_granted": a["trial_granted"],
        "trial_denied": a["trial_denied"],
        "dashboards": _can_dashboard(),
    })


@bp.get("/packs")
def packs():
    return jsonify(billing.public_packs())


@bp.post("/checkout")
@login_required
def checkout():
    body = request.get_json(silent=True) or {}
    pack_id, currency = body.get("pack"), str(body.get("currency", "")).upper()
    pack = billing.PACKS.get(pack_id) if isinstance(pack_id, str) else None
    if pack is None or currency not in billing.currencies():
        return _error(400, "Choose a valid pack and currency.")
    base = cfg.app_base_url
    if not base.startswith("https://") and not base.startswith("http://localhost") and not base.startswith("http://127.0.0.1"):
        log.error("APP_BASE_URL is not configured")
        return _error(503, "Payments are not available right now.")

    amount = pack["minor"][currency]            # price comes from the server, never the client
    reference = billing.new_reference()
    if not store.create_payment(g.account["account_id"], reference, pack_id, pack["credits"],
                                amount, currency, cfg.max_pending_checkouts):
        return _error(429, "Too many unfinished checkouts. Please complete or wait a while before trying again.")
    try:
        url = billing.initialize(g.user["email"], amount, currency, reference, base + "/", pack_id)
    except billing.PaystackError:
        log.exception("paystack initialize failed")
        return _error(502, "Could not start the payment. Please try again.")
    return jsonify({"url": url, "reference": reference})


def _settle(reference: str) -> str:
    """Confirm a payment with Paystack, then add the credits (once)."""
    data = billing.verify(reference)
    if data.get("status") != "success" or data.get("reference") != reference:
        return "not_paid"
    return store.fulfill_payment(reference, int(data["amount"]), str(data["currency"]))


@bp.get("/payments/verify")
@login_required
def verify_payment():
    """Called when the customer returns from Paystack, so credits show up immediately
    even if the webhook is a little late."""
    reference = request.args.get("reference", "")
    if not billing.REFERENCE_RE.match(reference):
        return _error(400, "Invalid payment reference.")
    payment = store.get_payment(reference)
    if payment is None or payment["account_id"] != g.account["account_id"]:
        return _error(404, "Payment not found.")        # same answer for "not yours" and "does not exist"
    paid = payment["status"] == "paid"
    if not paid:
        try:
            outcome = _settle(reference)
        except billing.PaystackError:
            log.exception("paystack verify failed")
            return _error(502, "Could not confirm the payment yet. Please refresh in a moment.")
        if outcome == "mismatch":
            log.error("payment mismatch for %s", reference)
            return _error(409, "The payment did not match the order. Please contact support.")
        paid = outcome in ("fulfilled", "already_fulfilled")
    fresh = store.get_account(g.user["user_id"])
    return jsonify({"status": "paid" if paid else "pending", "credits": fresh["credits"]})


@bp.post("/paystack/webhook")
def webhook():
    """Called by Paystack. Not signed-in: authenticity comes from the HMAC signature,
    and the details are re-checked with Paystack before anything is credited."""
    raw = request.get_data(cache=False)
    try:
        ok = billing.signature_ok(raw, request.headers.get("x-paystack-signature", ""))
    except billing.PaystackError:
        log.error("webhook received but PAYSTACK_SECRET_KEY is not configured")
        return _error(503, "not configured")
    if not ok:
        return _error(401, "bad signature")

    try:
        event = json.loads(raw)
        kind, data = event.get("event"), event.get("data") or {}
        reference = data.get("reference", "")
    except (ValueError, AttributeError):
        return _error(400, "bad payload")
    if kind != "charge.success" or not isinstance(reference, str) or not billing.REFERENCE_RE.match(reference):
        return jsonify({"ok": True, "ignored": True})        # events we do not act on

    try:
        outcome = _settle(reference)
    except billing.PaystackError:
        log.exception("webhook: could not verify with paystack")
        return _error(502, "retry later")                    # non-2xx makes Paystack retry
    except Exception:
        log.exception("webhook: database error")
        return _error(500, "retry later")
    if outcome in ("mismatch", "unknown"):
        log.error("webhook: payment %s outcome=%s", reference, outcome)
    return jsonify({"ok": True, "outcome": outcome})


# --------------------------------------------------------------- dashboards ---

def _dashboard_input():
    """Paid accounts only, checked on the server. Returns (df, body) or an error response."""
    if not _can_dashboard():
        return None, _error(402, "Dashboards are included with any purchased pack.", code="paid_required")
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return None, _error(400, "Invalid request.")
    try:
        return dashboard.load(body.get("csv"), cfg.max_rows, cfg.max_cols), body
    except dashboard.DashboardError as e:
        return None, _error(400, str(e))


@bp.post("/dashboard/columns")
@login_required
def dashboard_columns():
    df, body = _dashboard_input()
    if df is None:
        return body
    return jsonify({"columns": dashboard.profile(df), "suggested": dashboard.suggest(df), "rows": len(df)})


@bp.post("/dashboard")
@login_required
def dashboard_build():
    df, body = _dashboard_input()
    if df is None:
        return body
    try:
        kinds = {c["name"]: c["kind"] for c in dashboard.profile(df)}      # judged on the full data
        shown = dashboard.apply_filters(df, body.get("filters"), kinds)
        return jsonify({"kpis": dashboard.compute(shown, body.get("kpis"), kinds),
                        "rows": len(shown), "total_rows": len(df)})
    except dashboard.DashboardError as e:
        return _error(400, str(e))
    except Exception:
        log.exception("dashboard failed")
        return _error(500, "Could not build the dashboard from this data.")


@bp.get("/dashboard/demo")
def dashboard_demo():
    """A real dashboard built from the built-in synthetic sample, shown to everyone so
    people can see what a purchase unlocks. Uses no customer data."""
    import app as main                      # late import: avoids a circular import at start-up
    df = dashboard.load(main.cleaned_sample_csv(), 1000, 60)
    return jsonify({"kpis": dashboard.compute(df, dashboard.suggest(df)), "rows": len(df), "demo": True})
