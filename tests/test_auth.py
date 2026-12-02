"""Offline test of the Auth0 login (app/auth.py): no Auth0 tenant, no network, nothing deployed.

  cd maia-be && ../.venv/bin/python tests/test_auth.py

Auth0 is played by a local RSA key (the tenant's signing key) and a fake token endpoint, so the whole login runs as in production:
/auth/login -> (Auth0) -> /auth/callback -> session cookie -> /auth/check (what nginx asks) -> /api/me -> /auth/logout. Also checked:
forged, expired and other-kind cookies, tokens from another key / audience / issuer / login (nonce), "alg none" and HS256 tokens,
users without a dashboard role (e.g. ARIA-only accounts), Auth0 errors, open redirects, the forwarded public address, and the
old password mode. The nginx side (auth_request) is checked in the container (see the run notes in IMPLEMENTATION_PLAN.md).
"""
import json
import os
import sys
import time
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
BEFORE = set(sys.modules)
from app import auth  # noqa: E402

DOMAIN, CLIENT = "tenant.example.auth0.com", "client-123"
ENV = {"AUTH0_DOMAIN": DOMAIN, "AUTH0_CLIENT_ID": CLIENT, "AUTH0_CLIENT_SECRET": "s3cret", "SESSION_SECRET": "x" * 48,
       "AUTH0_ROLES_CLAIM": auth.DEFAULT_ROLES_CLAIM, "AUTH0_ALLOWED_ROLES": "", "AUTH_BASE_URL": "", "SESSION_HOURS": "",
       "SESSION_PERSIST": "", "AUTH0_PROMPT_LOGIN": ""}
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)       # the tenant's key
OTHER = rsa.generate_private_key(public_exponent=65537, key_size=2048)     # someone else's
PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(("  ok    " if cond else "  FAIL  ") + name + ("" if cond else f"   -> {detail}"))


def set_env(**over):
    for k, v in {**ENV, **over}.items():
        if v == "":
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def id_token(nonce, roles=("eu-user",), key=KEY, aud=CLIENT, iss=f"https://{DOMAIN}/", exp=3600, alg="RS256", **extra):
    now = int(time.time())
    claims = {"sub": "auth0|abc", "email": "Person@Example.com", "name": "A Person", "aud": aud, "iss": iss, "iat": now,
              "exp": now + exp, "nonce": nonce, auth.DEFAULT_ROLES_CLAIM: list(roles), **extra}
    return jwt.encode(claims, key, algorithm=alg)


class FakeAuth0:
    """The token endpoint: answers the code exchange with whatever ID token the test sets."""
    token = None
    seen = {}

    def __call__(self, request):
        FakeAuth0.seen = dict(parse_qs(request.content.decode()))
        if request.url.path != "/oauth/token":
            return httpx.Response(404)
        return httpx.Response(200, json={"id_token": FakeAuth0.token, "access_token": "at", "token_type": "Bearer"})


auth.HTTP_TRANSPORT = httpx.MockTransport(FakeAuth0())
auth._signing_key = lambda s, token: KEY.public_key()     # instead of fetching the tenant's published keys
app = FastAPI()
app.include_router(auth.router)


def client(**kw):
    return TestClient(app, follow_redirects=False, **kw)


def start_login(c, next="/"):
    r = c.get("/auth/login", params={"next": next})
    q = parse_qs(urlparse(r.headers["location"]).query)
    return r, q["state"][0], q["nonce"][0]


def login(c, roles=("eu-user",), **tok):
    _, state, nonce = start_login(c)
    FakeAuth0.token = id_token(tok.pop("nonce", nonce), roles=roles, **tok)
    return c.get("/auth/callback", params={"code": "the-code", "state": state})


# ---------------------------------------------------------------- the signed cookie
print("cookie")
s = "k" * 40
v = auth.sign({"k": "s", "exp": time.time() + 60, "sub": "u"}, s)
check("signed cookie reads back", (auth.unsign(v, s, "s") or {}).get("sub") == "u")
body, sig = v.rsplit(".", 1)
forged = "v1." + auth._b64(json.dumps({"k": "s", "exp": time.time() + 60, "sub": "admin", "roles": ["eu-admin"]}).encode()) + "." + sig
check("changed payload with the old signature: rejected", auth.unsign(forged, s, "s") is None)
check("another secret: rejected", auth.unsign(v, "z" * 40, "s") is None)
check("login-in-progress cookie can't be used as a session", auth.unsign(auth.sign({"k": "l", "exp": time.time() + 60}, s), s, "s") is None)
check("expired: rejected", auth.unsign(auth.sign({"k": "s", "exp": time.time() - 1}, s), s, "s") is None)
check("garbage / the old password cookie (a sha256): rejected", auth.unsign("a" * 64, s, "s") is None and auth.unsign("x.y.z", s, "s") is None)
check("only paths on this site as the place to return to",
      [auth.safe_next(x) for x in ("/", "/#map", "//evil.com", "https://evil.com", "/\\evil.com", "/auth/logout", "")] ==
      ["/", "/#map", "/", "/", "/", "/", "/"])

# ---------------------------------------------------------------- the login, end to end
print("login flow")
set_env()
c = client()
r, state, nonce = start_login(c, next="/#tobacco")
loc = urlparse(r.headers["location"])
q = parse_qs(loc.query)
check("/auth/login sends you to the tenant's login page with state + nonce",
      r.status_code == 302 and loc.netloc == DOMAIN and loc.path == "/authorize" and q["client_id"] == [CLIENT]
      and q["redirect_uri"] == ["http://testserver/auth/callback"] and q["scope"] == ["openid profile email"] and len(state) > 20, r.headers)
check("Auth0 always asks for the password (prompt=login), even if it remembers the person", q.get("prompt") == ["login"], q)
ck = r.headers.get("set-cookie", "")
check("login cookie: __session, HttpOnly, SameSite=Lax (not Secure on plain http)",
      ck.startswith("__session=") and "httponly" in ck.lower() and "samesite=lax" in ck.lower() and "secure" not in ck.lower(), ck)
FakeAuth0.token = id_token(nonce)
r = c.get("/auth/callback", params={"code": "the-code", "state": state})
check("callback: code exchanged with the client secret and the same redirect address",
      FakeAuth0.seen.get("code") == ["the-code"] and FakeAuth0.seen.get("client_secret") == ["s3cret"]
      and FakeAuth0.seen.get("redirect_uri") == ["http://testserver/auth/callback"], FakeAuth0.seen)
check("callback: back to where you started, with a session", r.status_code == 302 and r.headers["location"] == "/#tobacco", r.headers)
sc = r.headers.get("set-cookie", "").lower()
check("session cookie ends when the browser closes (no Max-Age / Expires)", sc.startswith("__session=") and "max-age" not in sc
      and "expires" not in sc, sc)
r = c.get("/auth/check")
check("check (what nginx asks): 204 + who it is", r.status_code == 204 and r.headers.get("x-auth-user") == "person@example.com"
      and r.headers.get("x-auth-roles") == "eu-user", (r.status_code, dict(r.headers)))
me = c.get("/api/me").json()
check("/api/me: name, email, roles, not admin", me == {"login": "auth0", "email": "person@example.com", "name": "A Person",
                                                     "roles": ["eu-user"], "is_admin": False}, me)
r = c.get("/auth/logout")
lo = urlparse(r.headers["location"])
check("logout: cookie cleared and the Auth0 session ended, back to the dashboard",
      r.status_code == 302 and lo.netloc == DOMAIN and lo.path == "/v2/logout"
      and parse_qs(lo.query) == {"client_id": [CLIENT], "returnTo": ["http://testserver/"]}
      and 'max-age=0' in r.headers.get("set-cookie", "").lower(), r.headers)
check("after logout: check says 401", c.get("/auth/check").status_code == 401)

c = client()
r = login(c, roles=("eu-admin", "admin"))
check("admin: only the dashboard roles are kept, is_admin true", c.get("/api/me").json().get("roles") == ["eu-admin"]
      and c.get("/api/me").json().get("is_admin") is True)

c = client()
r = login(c, roles=("eu-user", "eu-maia", "admin"))
check("MAIA's own role (eu-maia) is kept with a dashboard role; other roles are not", c.get("/api/me").json().get("roles") == ["eu-user", "eu-maia"])
c = client()
r = login(c, roles=("eu-maia",))
check("eu-maia alone opens nothing: 403", r.status_code == 403)

# ---------------------------------------------------------------- what must NOT get in
print("rejected")
c = client()
r = login(c, roles=("admin", "user"))     # an ARIA-only account (ARIA's roles, none of the dashboard's)
check("account without a dashboard role (e.g. ARIA only): 403 page, no session",
      r.status_code == 403 and "No access" in r.text and c.get("/auth/check").status_code == 401, (r.status_code, r.text[:80]))
c = client()
r = login(c, roles=())
check("account with no roles at all: 403", r.status_code == 403)
for name, tok in (("signed by another key", {"key": OTHER}), ("for another app (audience)", {"aud": "other-app"}),
                  ("from another tenant (issuer)", {"iss": "https://evil.auth0.com/"}), ("expired", {"exp": -3600}),
                  ("from another login (nonce)", {"nonce": "not-this-login"})):
    c = client()
    r = login(c, **tok)
    check(f"ID token {name}: 401, no session", r.status_code == 401 and c.get("/auth/check").status_code == 401, r.status_code)
c = client()
_, state, nonce = start_login(c)
FakeAuth0.token = jwt.encode({"sub": "x", "aud": CLIENT, "iss": f"https://{DOMAIN}/", "iat": int(time.time()), "exp": int(time.time()) + 60,
                              "nonce": nonce, auth.DEFAULT_ROLES_CLAIM: ["eu-admin"]}, "s3cret", algorithm="HS256")
r = c.get("/auth/callback", params={"code": "c", "state": state})
check("HS256 token (signed with the client secret, not the tenant key): 401", r.status_code == 401)
FakeAuth0.token = jwt.encode({"sub": "x", "aud": CLIENT, "iss": f"https://{DOMAIN}/", "nonce": nonce}, None, algorithm="none")
_, state, nonce = start_login(c)
check("unsigned token (alg none): 401", c.get("/auth/callback", params={"code": "c", "state": state}).status_code == 401)
c = client()
start_login(c)
FakeAuth0.token = id_token("n")
check("callback with another state (CSRF / other tab): 400",
      c.get("/auth/callback", params={"code": "c", "state": "forged"}).status_code == 400)
check("callback without the login cookie: 400", client().get("/auth/callback", params={"code": "c", "state": "s"}).status_code == 400)
r = client().get("/auth/callback", params={"error": "access_denied", "error_description": "user is blocked"})
check("Auth0 error (e.g. blocked user): 401 page with the reason", r.status_code == 401 and "user is blocked" in r.text)
r = client().get("/auth/login", params={"next": "//evil.com"})
check("open redirect: next=//evil.com is stored as /", (auth.unsign(r.cookies.get("__session"), ENV["SESSION_SECRET"], "l") or {}).get("next") == "/")
c = client()
c.cookies.set("__session", auth.sign({"k": "s", "exp": time.time() + 60, "sub": "x", "email": "", "roles": ["eu-admin"]}, "y" * 48))
check("session cookie signed with another secret: 401", c.get("/auth/check").status_code == 401)
c = client()
c.cookies.set("__session", auth.sign({"k": "s", "exp": time.time() - 5, "sub": "x", "email": "", "roles": ["eu-user"]}, ENV["SESSION_SECRET"]))
check("expired session: 401", c.get("/auth/check").status_code == 401 and c.get("/api/me").status_code == 401)

# ---------------------------------------------------------------- behind Firebase / Cloud Run
print("public address")
c = client()
r = c.get("/auth/login", headers={"x-forwarded-proto": "https", "x-forwarded-host": "site.web.app"})
q = parse_qs(urlparse(r.headers["location"]).query)
check("behind the proxies: the callback is the public https address, the cookie is Secure",
      q["redirect_uri"] == ["https://site.web.app/auth/callback"] and "secure" in r.headers["set-cookie"].lower(), (q, r.headers))
set_env(AUTH_BASE_URL="https://kai.example.org")
r = client().get("/auth/login", headers={"x-forwarded-host": "evil.com"})
check("AUTH_BASE_URL set: the forwarded host is ignored",
      parse_qs(urlparse(r.headers["location"]).query)["redirect_uri"] == ["https://kai.example.org/auth/callback"])
set_env(SESSION_HOURS="0.5")
c = client()
login(c)
ck = c.cookies.get("__session")
p = auth.unsign(ck, ENV["SESSION_SECRET"], "s") or {}
check("session length follows SESSION_HOURS", 1700 < p.get("exp", 0) - time.time() <= 1800, p.get("exp", 0) - time.time())

set_env(SESSION_PERSIST="1", AUTH0_PROMPT_LOGIN="0")
c = client()
r, state, nonce = start_login(c)
no_prompt = "prompt" not in parse_qs(urlparse(r.headers["location"]).query)
FakeAuth0.token = id_token(nonce)
r = c.get("/auth/callback", params={"code": "c", "state": state})
check("SESSION_PERSIST=1 / AUTH0_PROMPT_LOGIN=0: stay-logged-in cookie and single sign-on again",
      no_prompt and "max-age=" in r.headers.get("set-cookie", "").lower(), r.headers.get("set-cookie"))
set_env()

# ---------------------------------------------------------------- not configured / password mode
print("modes")
set_env(SESSION_SECRET="short")
check("Auth0 set but SESSION_SECRET too short: login refuses (503), says so in problems()",
      client().get("/auth/login").status_code == 503 and any("SESSION_SECRET" in x for x in auth.problems()))
set_env(AUTH0_DOMAIN="")
check("no AUTH0_DOMAIN (old password mode): /api/me says password, check is 401 (nginx doesn't use it then)",
      client().get("/api/me").json() == {"login": "password"} and client().get("/auth/check").status_code == 401)
check("password mode: /auth/login doesn't start an Auth0 login", client().get("/auth/login").status_code == 503)

# ---------------------------------------------------------------- the login service on its own (app.auth_app, port 8001)
print("login service")
set_env()
import importlib, sys as _sys
_t0 = time.time()
from app import auth_app
heavy = [m for m in ("app.store", "app.retriever", "chromadb") if m in _sys.modules and m not in BEFORE]
la = TestClient(auth_app.app, follow_redirects=False)
c2 = client(); login(c2)
ck = c2.cookies.get("__session")
la.cookies.set("__session", ck)
r = la.get("/auth/check")
check("login service alone: health, check (204 with a session, 401 without), /api/me, login redirect",
      la.get("/auth/health").json() == {"ok": True} and r.status_code == 204 and r.headers.get("x-auth-user") == "person@example.com"
      and TestClient(auth_app.app).get("/auth/check").status_code == 401 and la.get("/api/me").json().get("login") == "auth0"
      and TestClient(auth_app.app, follow_redirects=False).get("/auth/login").status_code == 302, (r.status_code, dict(r.headers)))
check("login service loads no chatbot parts (no index, no database), so it never waits for a busy chatbot", not heavy, heavy)

print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
