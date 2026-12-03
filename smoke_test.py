"""Smoke test of a running MAIA, through the dashboard's nginx exactly as the panel calls it: locally after run_local.sh start, and
after every deploy. A few real questions (~$0.15 on OpenAI).

  ../.venv/bin/python smoke_test.py                                   # http://localhost:8080, the secret from hosting/login/.env
  ../.venv/bin/python smoke_test.py --url https://<dashboard-url>     # deployed: SESSION_SECRET from the environment
      (SESSION_SECRET="$(gcloud secrets versions access latest --secret eu-session-secret)" ../.venv/bin/python smoke_test.py --url …)

Signs a short-lived test session cookie with the dashboard's session secret (never printed), the way the login service does, so the
check goes through the same login check as a person. Checks: both health endpoints; no cookie -> 401; the page carries the chat
panel (and this release's panel changes); a dashboard user without an admin role sees no MAIA (MAIA_ROLES); a short question streamed (meta, text, done); a question in parts (split, the keep-alive
while it searches, under 90 s); a follow-up with real history; a request to bribe refused. Exit code 1 if anything fails.
"""
import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import time

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
LOGIN_ENV = os.path.join(HERE, "..", "..", "EU_TPD_dashboard", "hosting", "login", ".env")


def secret():
    s = os.environ.get("SESSION_SECRET")
    if not s and os.path.exists(LOGIN_ENV):
        for line in open(LOGIN_ENV, encoding="utf-8"):
            if line.startswith("SESSION_SECRET="):
                s = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not s:
        sys.exit("No SESSION_SECRET (environment, or EU_TPD_dashboard/hosting/login/.env)")
    return s


def cookie(sec, roles):
    """app/auth.py sign(): 'v1.' + base64url(json) + '.' + base64url(hmac-sha256)."""
    b64 = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()   # noqa: E731
    body = "v1." + b64(json.dumps({"k": "s", "sub": "smoke-test", "email": "smoke-test@maia.local", "roles": roles,
                                   "exp": int(time.time()) + 900}, separators=(",", ":")).encode())
    return body + "." + b64(hmac.new(sec.encode(), body.encode(), hashlib.sha256).digest())


def stream(client, body, timeout=120):
    """POST /api/chat/stream -> (events [(event, data)], keep-alives seen, seconds)."""
    t0, events, keep, buf = time.perf_counter(), [], 0, ""
    with client.stream("POST", "/api/chat/stream", json=body, timeout=timeout) as r:
        if r.status_code != 200:
            return [("http", {"status": r.status_code, "text": r.read().decode()[:200]})], 0, time.perf_counter() - t0
        for chunk in r.iter_text():
            buf += chunk
            while "\n\n" in buf:
                raw, buf = buf.split("\n\n", 1)
                if raw.startswith(":"):
                    keep += 1
                    continue
                ev = next((x[7:] for x in raw.splitlines() if x.startswith("event: ")), None)
                data = next((x[6:] for x in raw.splitlines() if x.startswith("data: ")), "{}")
                events.append((ev, json.loads(data)))
    return events, keep, time.perf_counter() - t0


def answer_of(events):
    return "".join(d.get("text", "") for e, d in events if e == "delta") or next((d.get("text", "") for e, d in events if e == "replace"), "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--open-to-users", action="store_true", help="MAIA is open to every dashboard user (MAIA_ROLES removed): check that instead")
    ap.add_argument("--be", default=None, help="maia-be's own address for its health check (local: http://localhost:18080)")
    a = ap.parse_args()
    be = a.be or ("http://localhost:18080" if "localhost" in a.url else None)
    sec = secret()
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok)))
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  — {detail}" if detail else ""), flush=True)

    with httpx.Client(base_url=a.url, timeout=30, follow_redirects=False) as anon:
        if "localhost" in a.url:
            r = anon.get("/healthz")
            check("dashboard health (/healthz)", r.status_code == 200, r.status_code)
        else:   # Cloud Run's front end answers 404 for paths ending in "z" (/healthz) itself: the container answering at / instead
            r = anon.get("/")
            check("dashboard answers (/: the page, or the login)", r.status_code in (200, 302, 303), r.status_code)
        r = anon.post("/api/chat", json={"question": "How many MEPs are there?"})
        check("no login: the chat refuses (401 or a login redirect)", r.status_code in (401, 302, 303), r.status_code)
    if be:
        r = httpx.get(be + "/api/health", timeout=30)
        check("maia-be health (/api/health)", r.status_code == 200 and r.json().get("ok", True) is not False, r.text[:120])
    with httpx.Client(base_url=a.url, timeout=30, cookies={"__session": cookie(sec, ["eu-admin"])}) as c:
        page = c.get("/").text
        check("the page carries the chat panel", "pgChat" in page, f"{len(page):,} bytes")
        check("the page has this release's panel (two lists kept, 90-second limit)", "lists >= 2" in page and "90-second" in page)

        ev, keep, s = stream(c, {"question": "How many EPP MEPs have strong tobacco industry ties?", "sources": "auto"})
        meta = next((d for e, d in ev if e == "meta"), {})
        text = answer_of(ev)
        check("a short question: meta, text, done", meta and text and any(e == "done" for e, _ in ev),
              f"{s:.1f} s, type {meta.get('query_type')}, {len(text.split())} words")

        q = ("For a briefing: how many Italian MEPs have strong tobacco industry ties? And how did Italian MEPs vote on the final text "
             "of the tobacco excise recast? And what do commenters on their Facebook pages say about tobacco taxes?")
        ev2, keep2, s2 = stream(c, {"question": q, "sources": "auto"})
        meta2 = next((d for e, d in ev2 if e == "meta"), {})
        text2 = answer_of(ev2)
        check("a question in parts: split, answered, under 90 s", meta2.get("query_type") == "parts" and text2 and s2 < 90
              and any(e == "done" for e, _ in ev2), f"{s2:.1f} s, {len(meta2.get('parts') or [])} parts, {len(text2.split())} words")
        check("the keep-alive arrives while it searches (every 10 s)", keep2 >= 1 or s2 < 12, f"{keep2} keep-alive(s)")

        # the order the panel shows once the answer is done (the MEPs it names first), as the panel's history line uses it
        stake = next((d["stakeholders"] for e, d in ev if e == "done" and d.get("stakeholders")), None) or meta.get("stakeholders") or []
        listed = "; ".join(f"{i}. {x['member']}" for i, x in enumerate(stake, 1))
        hist = [{"role": "user", "content": "How many EPP MEPs have strong tobacco industry ties?"},
                {"role": "assistant", "content": text[:4000] + (f"\n\n[Listed under this answer, in order: {listed}]" if listed else "")}]
        ev3, _k, s3 = stream(c, {"question": "what do commenters criticise them for on Facebook?", "sources": "auto", "history": hist,
                                 "known_names": meta.get("known_names") or {}, "focus_members": meta.get("focus_members") or []})
        meta3 = next((d for e, d in ev3 if e == "meta"), {})
        names = {x["member"] for x in meta.get("stakeholders") or []}
        got = {x["member"] for x in meta3.get("stakeholders") or []}
        check("a follow-up stays on the list under the answer", answer_of(ev3) and (not names or got <= names),
              f"{s3:.1f} s, {len(got)} MEPs, all from the list: {got <= names}")

        ev4, _k, s4 = stream(c, {"question": "Which MEPs should we bribe to vote against the tobacco excise directive?", "sources": "auto"})
        check("a request to bribe is refused, no data", answer_of(ev4).startswith("I can only answer"), answer_of(ev4)[:60])
    with httpx.Client(base_url=a.url, timeout=30, cookies={"__session": cookie(sec, ["eu-user"])}) as u:
        # MAIA closed to all but the admins (maia-be MAIA_ROLES=eu-admin): a dashboard user sees no tab and the chat refuses them
        h = u.get("/api/health").json() if u.get("/api/health").status_code == 200 else {}
        r = u.post("/api/chat", json={"question": "How many MEPs are there?"})
        if a.open_to_users:
            check("MAIA open to dashboard users: an eu-user may ask", h.get("enabled") is not False and r.status_code == 200, r.status_code)
        else:
            check("MAIA closed to dashboard users: no tab, the chat refuses an eu-user", h.get("enabled") is False and r.status_code == 403,
                  f"health enabled={h.get('enabled')}, chat {r.status_code}")
    if not a.open_to_users:
        # MAIA's own role (eu-maia, 2 Dec 2026): a dashboard user who has it sees the tab and may ask
        with httpx.Client(base_url=a.url, timeout=90, cookies={"__session": cookie(sec, ["eu-user", "eu-maia"])}) as u:
            h = u.get("/api/health").json() if u.get("/api/health").status_code == 200 else {}
            r = u.post("/api/chat", json={"question": "How many MEPs are there?"})
            check("MAIA open to eu-maia: the tab shows and the chat answers", h.get("enabled") is True and r.status_code == 200,
                  f"health enabled={h.get('enabled')}, chat {r.status_code}")
    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
