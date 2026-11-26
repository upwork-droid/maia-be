"""maia-be checks the login itself (app/main.py who_from_cookie): as its own Cloud Run service it never takes X-Auth-User /
X-Auth-Roles as sent. Offline: no database, no AI calls (the app's start-up is not run).

  cd maia-be && ../.venv/bin/python -m pytest tests/test_api_login.py -q
"""
import os
import sys
import time

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import auth, main  # noqa: E402

SECRET = "s" * 48


def cookie(roles, secret=SECRET, exp=3600):
    return auth.sign({"k": "s", "sub": "auth0|1", "email": "a@example.com", "name": "A", "roles": roles,
                      "exp": int(time.time()) + exp}, secret)


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("SESSION_SECRET", SECRET)
    monkeypatch.setenv("USAGE_DIR", str(tmp_path))
    return TestClient(main.app)   # not as a context manager: the start-up (database, warm-up) does not run


def admin_feedback(client, cookie_value=None, **headers):
    if cookie_value:
        client.cookies.set(auth.COOKIE, cookie_value)
    return client.get("/api/admin/feedback?format=json", headers=headers)


def test_no_cookie_is_refused_even_with_admin_headers(client):
    r = admin_feedback(client, **{"X-Auth-User": "x@example.com", "X-Auth-Roles": "eu-admin"})
    assert r.status_code == 401


def test_forged_admin_header_does_not_make_a_user_admin(client):
    r = admin_feedback(client, cookie(["eu-user"]), **{"X-Auth-Roles": "eu-admin"})
    assert r.status_code == 403


def test_cookie_from_another_secret_or_expired_is_refused(client):
    assert admin_feedback(client, cookie(["eu-admin"], secret="t" * 48)).status_code == 401
    client.cookies.clear()
    assert admin_feedback(client, cookie(["eu-admin"], exp=-10)).status_code == 401


def test_admin_cookie_is_admin(client):
    assert admin_feedback(client, cookie(["eu-admin"])).status_code == 200


def test_health_stays_open(client):
    assert client.get("/api/health").status_code != 401   # 503 here: the start-up didn't run


def test_without_secret_requests_pass_as_they_are(monkeypatch, tmp_path):
    monkeypatch.delenv("SESSION_SECRET", raising=False)
    monkeypatch.setenv("USAGE_DIR", str(tmp_path))
    r = TestClient(main.app).get("/api/admin/feedback?format=json", headers={"X-Auth-Roles": "eu-admin"})
    assert r.status_code == 200   # local runs only: deploy sets MAIA_REQUIRE_LOGIN=1, which refuses to start without the secret
