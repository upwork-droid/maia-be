"""The Auth0 login on its own: a tiny service on 127.0.0.1:8001 (started by hosting/nginx/10-chatbot.sh) that serves only
/auth/login, /auth/callback, /auth/logout, /auth/check (nginx's auth_request for every page, data file and /api call) and /api/me.

Why a separate process: the chatbot (app.main, port 8000) can be busy for a while with a heavy question; nginx asks the login check
before EVERY request, so if the check lived in the chatbot, one heavy question would hold up every page for everyone. This
process loads nothing but the login code (no index, no database), so it answers in milliseconds whatever the chatbot is doing.
"""
from fastapi import FastAPI

from . import auth

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(auth.router)


@app.get("/auth/health")
async def health():
    return {"ok": True}
