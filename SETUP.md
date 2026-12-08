# Setting up login, free trial and payments

The app now needs three outside services. All have free tiers to start. Do the
steps in order, test with Paystack **test** keys first, and only then go live.

| Service  | Used for |
|----------|----------|
| Supabase | Google sign-in and the database (accounts, credits, payments) |
| Paystack | Taking payments (international cards, Nigerian cards, bank transfer) |
| Vercel   | Hosting (already in use) |

## How it works

1. A visitor signs in through Supabase with **Google**, **Microsoft** (personal Outlook / Hotmail /
   Live accounts) or **any email address** (a one-time code sent to the inbox; no passwords).
2. The first sign-in creates an account with **1 free run**. One run = one file.
3. Every run spends a credit *before* the work starts and gives it back if the run fails.
4. With no credits left, `/run` answers "payment required" and the page shows credit packs.
5. Paying goes through Paystack. Credits are added only after the server has asked
   Paystack directly to confirm the payment. Prices are set on the server.

Dashboards (single numbers with optional change vs the previous month, bar, pie/donut, trend, histogram and scatter charts, plus row filters, each with a note on how it was calculated) are
**included with any purchased pack**. The server checks for a paid order before it returns
anything; free-trial users see an example built from the sample data instead.

**Sign-in methods are trusted differently:**

| Method | Trust | Trial limits |
|--------|-------|--------------|
| Google | highest | 3 per network per 30 days |
| Microsoft (personal) | medium: Microsoft's email claim is not guaranteed verified, so a Microsoft login can **never take over** an existing account with the same email (the user gets "sign in the way you did the first time") and a Microsoft identity linked to another login is refused | 3 per network per 30 days |
| Email code | lowest: inboxes are free to create | **1 per network per 30 days** and at most 40 new email trials per hour across the whole site |

`+tags` are ignored on every address (`a+1@x.com` is `a@x.com`) and Gmail dots too.

**What the free trial can and cannot stop.** The trial is tied to the Google account
(its normalised email, so `a.b+x@gmail.com` and `ab@gmail.com` are the same person),
and to the network: by default at most 3 trials per network per 30 days. A determined
person with several Google accounts on several networks can still get several trials.
That is the limit of any free trial; it is not a hole in the code. The cost of each
extra trial to you is one cleaning run.

## 1. Supabase

1. Create a project at supabase.com. Prefer a region close to your users.
2. **SQL Editor** > paste the whole of `db/schema.sql` > Run. It is safe to run twice.
3. **Authentication > Providers**
   - Enable **Google**. In Google Cloud Console create an OAuth client (type "Web
     application") and add Supabase's callback URL (shown on that page, ends in
     `/auth/v1/callback`) as an authorised redirect URI. Paste the client ID and secret
     into Supabase.
   - Enable **Azure (Microsoft)**: in the Azure portal > App registrations > New registration,
     choose **"Personal Microsoft accounts only"**, add Supabase's callback URL as a Web redirect
     URI, create a client secret, and paste the Application (client) ID and secret into Supabase.
     Set Supabase's *Azure Tenant URL* to `https://login.microsoftonline.com/consumers`.
     Personal-only matters: on work/school tenants the email address is controlled by the
     organisation and cannot be trusted. Test with a real Outlook account before launch.
   - Enable **Email** but keep it to
     one-time codes (magic link / OTP). Turn **Confirm email ON** and set the code length to 6.
     Do not enable phone sign-in.
   - Keep **Anonymous sign-ins OFF.** Supabase's public key lets anyone call its sign-up API, so
     the server also refuses every provider except google, azure and email, as a second lock.
   - **Authentication > Attack Protection**: enable **CAPTCHA** with **Cloudflare Turnstile**
     (free): create a Turnstile widget at dash.cloudflare.com, paste the *secret key* into
     Supabase, and put the *site key* in `TURNSTILE_SITE_KEY` below. This stops scripts from
     mass-requesting email codes. Also lower the email rate limit to something modest.
4. **Authentication > URL Configuration**: set *Site URL* to your app address and add the
   same address (with a trailing `/`) to *Redirect URLs*. Add `http://localhost:5000/` too if
   you test locally.
5. **Project Settings > JWT Keys**: use the asymmetric signing keys (the default for new
   projects). If your project still uses the legacy shared secret, set `SUPABASE_JWT_SECRET`.
6. **Connect** > *Transaction pooler* > copy the URI (port 6543) for `DATABASE_URL`.
   Use the `postgres` user's password. Never put this string in the browser or in git.
7. Free projects are paused after a week with no activity. Real traffic prevents that;
   a paid plan removes the rule.

## 2. Paystack

1. Create an account at paystack.com and complete business activation.
2. **Settings > API Keys & Webhooks**: copy the **secret** key (`sk_test_...` for testing,
   `sk_live_...` for real money). Set the **Webhook URL** to
   `https://YOUR-DOMAIN/api/paystack/webhook`.
3. International cards: when activating, answer "yes" to international payments (or request
   it under Preferences). Paystack's help centre says this is granted if you meet their
   compliance requirements.
4. USD: Paystack says USD is available to Nigerian businesses, and USD payouts need a USD
   domiciliary account. If you have not enabled USD, set `PAYSTACK_CURRENCIES=NGN` and
   customers will only see Naira prices.
5. Prices are in `billing.py` (`PACKS`). **They are placeholders. Set your own** before launch.

## 3. Vercel environment variables

Project > Settings > Environment Variables. Mark the secrets as *Sensitive*.

| Name | Value | Secret? |
|------|-------|---------|
| `SUPABASE_URL` | `https://xxxx.supabase.co` | no |
| `SUPABASE_ANON_KEY` | the project's anon / publishable key | no (public by design) |
| `DATABASE_URL` | the pooler connection string from step 1.6 | **yes** |
| `IP_HASH_KEY` | a random string of 32+ characters (`openssl rand -hex 32`) | **yes** |
| `PAYSTACK_SECRET_KEY` | `sk_test_...` then `sk_live_...` | **yes** |
| `APP_BASE_URL` | `https://your-domain` (no trailing slash; must be https) | no |
| `TURNSTILE_SITE_KEY` | Cloudflare Turnstile site key (public); shows the bot check on email sign-in | no |
| `BLOCKED_EMAIL_DOMAINS` | optional: extra throwaway-mail domains to refuse, comma separated | no |
| `MAX_EMAIL_TRIALS_PER_IP`, `MAX_EMAIL_TRIALS_PER_HOUR` | optional: email-code trial limits (defaults 1 and 40) | no |
| `PAYSTACK_CURRENCIES` | optional: `USD,NGN` (default) or `NGN` | no |
| `SUPABASE_JWT_SECRET` | only for legacy-secret projects | **yes** |
| `CONTACT_URL` | optional: where the header icon links | no |
| `TRIAL_CREDITS`, `MAX_TRIALS_PER_IP`, `TRIAL_WINDOW_DAYS`, `MAX_ROWS`, `MAX_COLS`, `MAX_UPLOAD_MB` | optional tuning (defaults: 1, 3, 30, 15000, 60, 2) | no |

Never reuse `IP_HASH_KEY` elsewhere. Changing it resets the per-network trial counts.

## 4. Before going live

- [ ] Do a full test with Paystack **test** keys and a test card (Paystack documents them).
- [ ] Vercel > **Firewall**: add a rate-limit rule for `/run` and `/api/*` (for example 30
      requests per minute per IP). The app limits what a signed-in user can spend, but a
      network-level limit protects you from floods before they reach the app.
- [ ] Check Vercel's plan terms: Hobby is described as for personal / non-commercial use,
      and you will be charging customers. Read Vercel's current terms and upgrade if needed.
- [ ] Add a short privacy notice and terms of use page (you store emails and payment records).
- [ ] Check the University of Ilorin's policy on student project IP before selling.
- [ ] Switch `PAYSTACK_SECRET_KEY` to the live key and re-test with a small real payment.

## What is protected, and how

| Threat | Defence |
|--------|---------|
| Forged or tampered login token | Signature checked against Supabase's public keys; algorithm pinned; issuer, audience, expiry and age required |
| "Algorithm confusion" and `alg: none` tricks | Only ES256 / RS256 (and HS256 if you set the legacy secret) are accepted, each with its own key type |
| Fake accounts through Supabase's public sign-up API | Server accepts google / azure / email-code tokens only; anonymous, password, phone and unreviewed providers refused |
| Mass free trials with throwaway inboxes | Email sign-in gets the strictest limits (1 per network, 40 per hour site-wide), Turnstile bot check, `+tag` stripping, disposable-domain blocklist you can extend without a deploy |
| Taking over an account through an unverified Microsoft email | Microsoft logins can never adopt an existing account; mixed Microsoft + other identities refused |
| Using dashboards without paying | Checked on the server for a paid order on every dashboard request; the free preview is built from sample data only |
| Malicious dashboard requests | KPI types, calculations and column names are checked against an allow-list and the real columns; nothing is evaluated; limits on rows, columns and KPI count |
| Same person, many free trials | One trial per normalised email; per-network cap using a keyed hash of the IP (raw IPs are never stored) |
| Spending one credit twice (double-click, parallel requests) | Single atomic `UPDATE ... WHERE credits > 0`; tested with 30 simultaneous requests |
| Paying less than the price | Prices live on the server; the browser sends only a pack name |
| Fake "payment succeeded" calls | Webhook signature (HMAC-SHA512) checked, then Paystack is asked directly; amount and currency must match the stored order |
| Double delivery of the same payment | Idempotent: only the call that flips the order from pending to paid adds credits |
| Someone reading another user's payment | Ownership checked; "not yours" and "does not exist" give the same answer |
| Direct access to the database from the internet | Private schema, row level security forced with no policies, privileges revoked from the API roles |
| SQL injection | Every query uses bound parameters |
| Cross-site scripting | Strict Content Security Policy with per-request nonces; no inline event handlers; all page output escaped; sign-in library self-hosted |
| Clickjacking, MIME sniffing, referrer leaks | `frame-ancestors 'none'`, `nosniff`, strict referrer policy, HSTS |
| Information leaks | Errors return generic messages; tracebacks and library messages are logged server-side only |
| Cost abuse through big files | 2 MB upload cap, 15,000 rows, 60 columns, credit needed before any work |
| Lost credit on failure | Credit refunded automatically (once) if the run fails or the result is too big |
| Spamming checkouts | At most 5 unpaid checkouts per account per hour |

## Known limits

- If Vercel kills a run midway (for example a timeout), the credit is not refunded
  automatically. It is visible in the ledger (`app.credit_ledger`) for manual refund.
- Email-code sign-in can never be made abuse-proof: anyone with a catch-all domain has unlimited
  inboxes. The limits above make it slow and unprofitable, not impossible.
- The Microsoft and email-code token shapes are based on Supabase's documented behaviour and
  could not be tested against the real services here. Test each method once for real.
- The per-network cap can wrongly block people behind a shared address (a campus, a mobile
  carrier). Raise `MAX_TRIALS_PER_IP` if you see complaints.
- Paystack's webhook IP addresses are not allow-listed; the signature is the control.
- This was tested against a real PostgreSQL and with simulated Google, Microsoft, email and Paystack. It has
  not been run against the real Google, Supabase or Paystack services.
