"""Auth0 login for the whole dashboard (OpenID Connect, authorization-code flow). Reuses the ARIA design (mmodalrag-fe auth0.py):
the same AUTH0_* settings, a roles claim added by a post-login Action, and logout through Auth0, here in FastAPI instead of Django.

  /auth/login     -> Auth0's login page (a short-lived signed cookie holds state + nonce)
  /auth/callback  -> code exchanged for the ID token, signature checked against the tenant's keys, role checked, session cookie set
  /auth/logout    -> cookie cleared, Auth0 session ended, back to the dashboard (which shows the login again)
  /auth/check     -> 204 or 401: nginx asks this (auth_request) before serving any page, data file or /api call
  /api/me         -> who is logged in (the panel shows the name and a Log out link)

The session is ONE signed cookie, `__session`: the only cookie Firebase Hosting forwards to Cloud Run. It holds the user's id,
email, name and dashboard roles plus an expiry, signed with SESSION_SECRET (HMAC-SHA256), so nothing is stored on the server and
any instance can check it. It is a browser-session cookie (gone when the browser closes; the expiry inside still ends it after
SESSION_HOURS), and every login asks for the password at Auth0 (prompt=login), even when Auth0 still remembers the person.
SESSION_PERSIST=1 / AUTH0_PROMPT_LOGIN=0 bring back "stay logged in" and Auth0's single sign-on. Only members of the tenant with a dashboard role (AUTH0_ALLOWED_ROLES) get in: the tenant is shared
with ARIA, so an ARIA account alone does not open the dashboard. Users and roles are managed with hosting/auth0/users.py.
"""
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass
from html import escape
from urllib.parse import urlencode

import httpx
import jwt
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

log = logging.getLogger("chatbot.auth")
router = APIRouter()

COOKIE = "__session"          # Firebase Hosting strips every other cookie
LOGIN_SECONDS = 600           # time allowed between /auth/login and the callback
DEFAULT_ROLES_CLAIM = "https://eu-dashboard/roles"   # the EU dashboard's Auth0 app (hosting/auth0/provision.py)
DEFAULT_ALLOWED_ROLES = "eu-admin,eu-user"
ADMIN_ROLE = "eu-admin"
HTTP_TRANSPORT = None         # tests put an httpx.MockTransport here (no network)
_JWKS = {}                    # domain -> jwt.PyJWKClient (keeps the tenant's signing keys between logins)


@dataclass(frozen=True)
class Settings:
    domain: str
    client_id: str
    client_secret: str
    roles_claim: str
    allowed_roles: frozenset
    extra_roles: frozenset   # kept in the session with a dashboard role, never letting anyone in alone (AUTH0_EXTRA_ROLES)
    session_secret: str
    session_hours: float
    persist: bool             # keep the cookie after the browser closes (default no)
    prompt_login: bool        # always show Auth0's password form (default yes)
    base_url: str             # optional fixed public address, e.g. https://<project>.web.app (else taken from the request)

    @property
    def issuer(self):
        return f"https://{self.domain}/"


def settings():
    env = os.environ.get
    return Settings(
        domain=(env("AUTH0_DOMAIN") or "").strip().removeprefix("https://").rstrip("/"),
        client_id=(env("AUTH0_CLIENT_ID") or "").strip(),
        client_secret=(env("AUTH0_CLIENT_SECRET") or "").strip(),
        roles_claim=(env("AUTH0_ROLES_CLAIM") or DEFAULT_ROLES_CLAIM).strip(),
        allowed_roles=frozenset(r.strip().lower() for r in (env("AUTH0_ALLOWED_ROLES") or DEFAULT_ALLOWED_ROLES).split(",") if r.strip()),
        extra_roles=frozenset(r.strip().lower() for r in (env("AUTH0_EXTRA_ROLES") or "eu-maia").split(",") if r.strip()),
        session_secret=env("SESSION_SECRET") or "",
        session_hours=float(env("SESSION_HOURS") or 8),
        persist=(env("SESSION_PERSIST") or "0") == "1",
        prompt_login=(env("AUTH0_PROMPT_LOGIN") or "1") != "0",
        base_url=(env("AUTH_BASE_URL") or "").strip().rstrip("/"),
    )


def enabled(s=None):
    """Auth0 mode: the container was started with AUTH0_DOMAIN (else the old shared-password login in nginx applies)."""
    return bool((s or settings()).domain)


def problems(s=None):
    """What is missing for Auth0 mode (empty = ready). nginx's 05-login.sh refuses to start on the same rules."""
    s = s or settings()
    out = [k for k, v in (("AUTH0_CLIENT_ID", s.client_id), ("AUTH0_CLIENT_SECRET", s.client_secret)) if not v]
    if len(s.session_secret) < 32:
        out.append("SESSION_SECRET (at least 32 characters)")
    if not s.allowed_roles:
        out.append("AUTH0_ALLOWED_ROLES")
    return out


# ---------------------------------------------------------------- signed cookie
def _b64(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s):
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _sig(secret, body):
    return _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())


def sign(payload, secret):
    body = "v1." + _b64(json.dumps(payload, separators=(",", ":")).encode())
    return body + "." + _sig(secret, body)


def unsign(value, secret, kind, now=None):
    """The payload if the cookie is ours (signature), of this kind ("s" session / "l" login in progress) and not expired; else None."""
    if not value or not secret or value.count(".") != 2:
        return None
    body, sig = value.rsplit(".", 1)
    if not body.startswith("v1.") or not hmac.compare_digest(sig, _sig(secret, body)):
        return None
    try:
        p = json.loads(_unb64(body[3:]))
    except ValueError:
        return None
    if not isinstance(p, dict) or p.get("k") != kind or not isinstance(p.get("exp"), (int, float)) or p["exp"] < (now or time.time()):
        return None
    return p


def normalize_roles(value):
    """A roles claim (string or list) -> lower-case role names (as in ARIA)."""
    raw = [value] if isinstance(value, str) else [str(v) for v in value] if isinstance(value, list) else []
    return [r for r in (x.strip().lower() for x in raw) if r]


def current_user(request, s=None):
    """The logged-in user's session payload, or None."""
    s = s or settings()
    return unsign(request.cookies.get(COOKIE), s.session_secret, "s")


def safe_next(value):
    """Only a path on this site (no //host, no backslash tricks, not the login routes themselves), else the dashboard."""
    v = (value or "").strip()
    if not v.startswith("/") or v.startswith("//") or "\\" in v or v.startswith("/auth/") or any(ord(c) < 32 for c in v):
        return "/"
    return v


def base_url(request, s=None):
    """The public address the browser used (behind Firebase -> Cloud Run -> nginx): AUTH_BASE_URL if set, else the forwarded host.
    Auth0 only accepts callback / logout addresses on its allow-list, so a forged Host header can't send the login elsewhere."""
    s = s or settings()
    if s.base_url:
        return s.base_url
    h = request.headers
    proto = (h.get("x-forwarded-proto") or request.url.scheme).split(",")[0].strip()
    host = (h.get("x-forwarded-host") or h.get("host") or request.url.netloc).split(",")[0].strip()
    return f"{proto}://{host}"


def _set_cookie(resp, request, value, max_age, s):
    """max_age=None: a browser-session cookie (deleted when the browser closes)."""
    resp.set_cookie(COOKIE, value, max_age=max_age, path="/", httponly=True, samesite="lax",
                    secure=base_url(request, s).startswith("https://"))


def _page(title, text, status, link=("/auth/login", "Log in again")):
    """A small plain page for the few cases the login can't continue (no access, expired, Auth0 error)."""
    body = (f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>{escape(title)}</title>"
            "<style>body{font:15px/1.5 system-ui,sans-serif;margin:0;display:grid;place-items:center;min-height:100vh;background:#f6f5f2;"
            "color:#1d2433}main{max-width:420px;padding:24px}h1{font-size:20px}a{color:#1d2433}</style>"
            f"<main><h1>{escape(title)}</h1><p>{escape(text)}</p><p><a href='{escape(link[0])}'>{escape(link[1])}</a></p></main>")
    return HTMLResponse(body, status_code=status, headers={"Cache-Control": "no-store"})


def _not_ready():
    s = settings()
    log.error("Auth0 login is not configured: %s", ", ".join(problems(s)) if enabled(s) else "AUTH0_DOMAIN is not set")
    return _page("Login unavailable", "The login is not configured on this server. Please tell the dashboard admin.", 503, ("/", "Back"))


# ---------------------------------------------------------------- routes
@router.get("/auth/login")
async def login(request: Request, next: str = "/"):
    s = settings()
    if not enabled(s) or problems(s):
        return _not_ready()
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    pending = sign({"k": "l", "state": state, "nonce": nonce, "next": safe_next(next), "exp": int(time.time()) + LOGIN_SECONDS},
                   s.session_secret)
    query = urlencode({"response_type": "code", "client_id": s.client_id, "redirect_uri": base_url(request, s) + "/auth/callback",
                       "scope": "openid profile email", "state": state, "nonce": nonce,
                       **({"prompt": "login"} if s.prompt_login else {})})
    resp = RedirectResponse(f"https://{s.domain}/authorize?{query}", status_code=302)
    _set_cookie(resp, request, pending, LOGIN_SECONDS, s)
    resp.headers["Cache-Control"] = "no-store"
    return resp


async def _exchange(s, code, redirect_uri):
    async with httpx.AsyncClient(timeout=20, transport=HTTP_TRANSPORT) as c:
        r = await c.post(f"https://{s.domain}/oauth/token", data={
            "grant_type": "authorization_code", "client_id": s.client_id, "client_secret": s.client_secret,
            "code": code, "redirect_uri": redirect_uri})
    if r.status_code != 200:
        raise ValueError(f"token endpoint answered {r.status_code}: {r.text[:200]}")
    return r.json()


def _signing_key(s, token):
    client = _JWKS.get(s.domain) or _JWKS.setdefault(s.domain, jwt.PyJWKClient(f"https://{s.domain}/.well-known/jwks.json", cache_keys=True))
    return client.get_signing_key_from_jwt(token).key


def verify_id_token(s, token, nonce, key=None):
    """Signature (RS256, the tenant's published keys), issuer, audience, expiry and the nonce from our own login cookie."""
    key = key or _signing_key(s, token)
    claims = jwt.decode(token, key, algorithms=["RS256"], audience=s.client_id, issuer=s.issuer, leeway=60,
                        options={"require": ["exp", "iat", "sub"]})
    if not nonce or not hmac.compare_digest(str(claims.get("nonce") or ""), nonce):
        raise jwt.InvalidTokenError("nonce does not match this login")
    return claims


@router.get("/auth/callback")
async def callback(request: Request, code: str = "", state: str = "", error: str = "", error_description: str = ""):
    s = settings()
    if not enabled(s) or problems(s):
        return _not_ready()
    if error:   # e.g. a blocked user, or the login page was cancelled
        log.warning("auth: Auth0 returned %s", error)
        return _page("Login failed", error_description or error, 401)
    pending = unsign(request.cookies.get(COOKIE), s.session_secret, "l")
    if not pending or not state or not hmac.compare_digest(state, pending["state"]):
        return _page("Login expired", "The login took too long or was started in another tab.", 400)
    redirect_uri = base_url(request, s) + "/auth/callback"
    try:
        tokens = await _exchange(s, code, redirect_uri)
        claims = await asyncio.to_thread(verify_id_token, s, tokens.get("id_token") or "", pending["nonce"])
    except Exception as e:   # noqa: BLE001
        log.warning("auth: callback rejected (%s: %s)", type(e).__name__, str(e)[:200])
        return _page("Login failed", "The login could not be confirmed. Please try again.", 401)
    claimed = normalize_roles(claims.get(s.roles_claim))
    # a dashboard role (allowed_roles) is what lets someone in; the session also keeps the named extra roles (extra_roles:
    # eu-maia, MAIA's own, was dropped here and MAIA never saw it, 2 Dec 2026). Any other role of the claim stays out
    roles = [r for r in claimed if r in s.allowed_roles | s.extra_roles] if any(r in s.allowed_roles for r in claimed) else []
    email = str(claims.get("email") or "").strip().lower()
    if not roles:
        log.warning("auth: no dashboard role for sub=%s", claims["sub"])
        resp = _page("No access", f"The account {email or claims['sub']} has no access to this dashboard. Ask the dashboard admin to add "
                     "you, or log in with another account.", 403, ("/auth/logout", "Log in with another account"))
        resp.delete_cookie(COOKIE, path="/")
        return resp
    session = {"k": "s", "sub": claims["sub"], "email": email, "name": str(claims.get("name") or email or claims["sub"])[:120],
               "roles": roles, "iat": int(time.time()), "exp": int(time.time() + s.session_hours * 3600)}
    log.info("auth: login sub=%s roles=%s", claims["sub"], ",".join(roles))
    resp = RedirectResponse(pending["next"], status_code=302)
    _set_cookie(resp, request, sign(session, s.session_secret), int(s.session_hours * 3600) if s.persist else None, s)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@router.get("/auth/logout")
async def logout(request: Request):
    s = settings()
    home = base_url(request, s) + "/"
    target = f"https://{s.domain}/v2/logout?" + urlencode({"client_id": s.client_id, "returnTo": home}) if enabled(s) else "/"
    resp = RedirectResponse(target, status_code=302)
    resp.delete_cookie(COOKIE, path="/")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@router.get("/auth/check")
async def check(request: Request):
    """For nginx (auth_request): 204 + who it is, or 401. Called for every request to the site, so it only checks the signature."""
    s = settings()
    u = current_user(request, s) if enabled(s) else None
    if not u:
        return Response(status_code=401)
    return Response(status_code=204, headers={"X-Auth-User": u["email"] or u["sub"], "X-Auth-Roles": ",".join(u["roles"])})


@router.get("/api/me")
async def me(request: Request):
    s = settings()
    if not enabled(s):
        return {"login": "password"}   # the old shared login: no per-person account to show
    u = current_user(request, s)
    if not u:
        return JSONResponse({"error": "login_required"}, status_code=401)
    return {"login": "auth0", "email": u["email"], "name": u["name"], "roles": u["roles"], "is_admin": ADMIN_ROLE in u["roles"]}
