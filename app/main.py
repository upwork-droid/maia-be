"""FastAPI app behind nginx (127.0.0.1:8000; nginx checks the dashboard login before forwarding /api/*). Plan section 6.
With AUTH0_DOMAIN set it also runs the Auth0 login for the whole site (app/auth.py: /auth/*, /api/me).

  cd 6_chatbot && .venv/bin/uvicorn app.main:app --port 8000                          # API only
  cd 6_chatbot && SERVE_SITE=../hosting/site .venv/bin/uvicorn app.main:app --port 8000  # + the dashboard at http://localhost:8000
                                                                                         #   (local testing only: no login, no nginx)
"""
import asyncio
import concurrent.futures
import collections
import copy
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Literal, Optional, Union

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import answer, answer_cache, auth, config, memory, parts, prompts, quotes, retriever, roles, router, skills, usage_store, verify
from .route.asks import MATERIAL_WORDS, searched
from .scope import WITH_RECORD, kind_of
from .shared import CARD_STANCES, CARDS, COMMENTS, EMBED_DIMS, EMBED_MODEL, OWN_POST_PLATFORMS, PLATFORM_NAMES
from .skills.post import find as post_find
from .store import Store

log = logging.getLogger("chatbot")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
STATE = {}


@asynccontextmanager
async def lifespan(app):
    t0 = time.perf_counter()
    if os.environ.get("MAIA_REQUIRE_LOGIN") == "1" and len(auth.settings().session_secret) < 32:   # set by deploy_cloudrun.sh
        raise RuntimeError("MAIA_REQUIRE_LOGIN=1 but SESSION_SECRET is missing or short: refusing to start without the login check")
    store = Store()
    STATE["store"] = store
    STATE["people_index"] = {m["member_id"]: m["people_index"] for m in store.members}
    STATE["commissioners"] = open_commissioners()
    if STATE["commissioners"]:
        STATE["people_index"].update({m["member_id"]: m["people_index"] for m in STATE["commissioners"].members})
    STATE["own_posts"] = None   # (warm_up fills it)
    STATE["usage"] = usage_store.get().check(require_mount=os.environ.get("USAGE_REQUIRE_MOUNT") == "1")
    log.info("ready in %.1f s: %s | maia-db | embeddings %s | chat %r", time.perf_counter() - t0, store.counts(), EMBED_MODEL, config.CHAT_MODEL)
    # the slow reads after the start, not before it: MAIA answers within ~2 s of starting (it took 52 s on Cloud SQL, 1 Dec 2026). A
    # question in the first minute pays for what isn't loaded yet (slower, never wrong)
    threading.Thread(target=warm_up, args=(store,), daemon=True, name="warm-up").start()
    (log.info if STATE["usage"]["ok"] else log.error)("question log: %s", STATE["usage"])
    log.info("login: %s", "the dashboard's cookie, checked on every /api/ call" if auth.settings().session_secret
             else "none (local run without SESSION_SECRET: every request passes)")
    yield


def open_commissioners():
    """The Commissioners' own store (roles.py), or None: a database without them serves the MEPs as before, and says why."""
    try:
        store = Store(roles.COMMISSIONER)
    except Exception as e:   # noqa: BLE001 - never a reason for MAIA not to start
        log.warning("the Commissioners are not available: %s", e)
        return None
    if not store.members:
        log.info("the Commissioners are not loaded in this database")
        return None
    roles.describe_college(store)
    log.info("the Commissioners: %d", len(store.members))
    return store


class RoleUnavailable(RuntimeError):
    """A question about the Commissioners on a database that doesn't hold them."""


def store_for(role):
    store = STATE["store"] if role == roles.MEP else STATE.get("commissioners")
    if store is None:
        raise RoleUnavailable(role)
    return store


def warm_up(store):
    """After the start: load both HNSW indexes and read the size check's counts (per MEP and platform, per theme), so a question
    doesn't pay for them; check the own-post platforms."""
    t0 = time.perf_counter()
    for col in store.cols.values():
        try:
            col.peek(1)
            col.query(query_embeddings=[[0.0] * (EMBED_DIMS - 1) + [1.0]], n_results=1)
            if col.coarse:
                col._narrow({"platform": "x"})
                col._narrow({"theme_key": ""})
        except Exception as e:   # noqa: BLE001
            log.warning("warm-up failed: %s", e)
    STATE["own_posts"] = own_posts_check(store)
    (log.info if STATE["own_posts"]["ok"] else log.error)("own posts: %s", STATE["own_posts"])
    log.info("warm in %.0f s", time.perf_counter() - t0)


def own_posts_check(store):
    """The platforms MAIA says it holds post texts for (shared.OWN_POST_PLATFORMS, country/eu.json) against those maia-db holds: a post
    delivery for a new platform loaded without the list updated (or the reverse) would make MAIA's answers and limits say the wrong thing."""
    try:
        held = sorted(r["platform"] for r in store.q("SELECT DISTINCT platform FROM api.platform_posts_search"))
    except Exception as e:   # noqa: BLE001
        return {"ok": False, "error": str(e)[:200]}
    return {"ok": set(held) == set(OWN_POST_PLATFORMS), "said": list(OWN_POST_PLATFORMS), "held": held}


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(auth.router)

OPEN_PATHS = ("/api/health",)   # the dashboard asks it to decide whether to show the chat tab (nginx checks the login before it anyway)


@app.middleware("http")
async def who_from_cookie(request: Request, call_next):
    """Who is asking, checked here too (plan section 1): maia-be is its own Cloud Run service, so the X-Auth-User / X-Auth-Roles
    headers are never taken as sent. With SESSION_SECRET set (always in Cloud Run: the dashboard's own secret), an /api/ call needs a
    valid __session cookie, the dashboard's, and the user and roles come from it; whatever a caller put in X-Auth-* is dropped, so a
    forged "X-Auth-Roles: eu-admin" gets nothing. Without SESSION_SECRET (local runs) the request passes as it is."""
    secret = auth.settings().session_secret
    if secret and request.url.path.startswith("/api/") and request.url.path not in OPEN_PATHS:
        u = auth.current_user(request)
        if not u:
            return JSONResponse({"error": "login_required"}, status_code=401)
        if not may_use_maia(u):   # a dashboard user MAIA isn't open to yet (config.MAIA_ROLES)
            return JSONResponse({"error": "maia_not_enabled"}, status_code=403)
        headers = [(k, v) for k, v in request.scope["headers"] if k not in (b"x-auth-user", b"x-auth-roles")]
        headers += [(b"x-auth-user", (u.get("email") or u["sub"]).encode()), (b"x-auth-roles", ",".join(u["roles"]).encode())]
        request.scope["headers"] = headers
    return await call_next(request)


def may_use_maia(u):
    """MAIA_ROLES empty: every dashboard user; else one of those roles. u: the session payload (or None)."""
    if not config.MAIA_ROLES:
        return True
    return bool(u and set(r.lower() for r in u.get("roles") or []) & config.MAIA_ROLES)


class PostTrace(BaseModel):
    """A post an answer linked, as the panel sends it back with the answer (shared.earlier_posts): its [post n] mark (None: the post
    the answer was about), the post's platform and id, and what the router reads to tell it from the others."""
    n: Optional[Union[int, str]] = None   # a source number: 4, or "2.3" in an answer in parts
    platform: Literal["facebook", "instagram", "x", "youtube", "linkedin", "tiktok"]
    post_id: str = Field(min_length=1, max_length=200)
    member: Optional[str] = Field(None, max_length=200)
    date: Optional[str] = Field(None, max_length=40)
    words: Optional[str] = Field(None, max_length=400)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    # an answer (the panel keeps 8,000 characters) + the whole list of members under it (~30 characters a member: every MEP is
    # ~22,000) + its source ids. At 30,000 an answer listing every MEP could be refused (3 Dec 2026); this only guards against abuse
    content: str = Field(max_length=100_000)
    posts: list[PostTrace] = Field([], max_length=300)   # the posts this answer linked (an answer shows at most ~200 sources)


class Filters(BaseModel):
    role: Literal["mep", "commissioner"] = "mep"   # Who: the MEPs, or the Commissioners (app/roles.py); one or the other
    member_id: list[str] = []
    party: list[str] = []          # national party
    ep_group: list[str] = []
    member_state: list[str] = []   # the name, e.g. "Germany"
    platform: list[str] = []
    sentiment: list[str] = []
    tobacco_side: list[str] = []
    strength: list[str] = []
    tobacco_searched: Optional[bool] = None   # searched for tobacco ties (12 of 27 countries)
    date_from: Optional[str] = None
    date_to: Optional[str] = None


class PostRef(BaseModel):
    """One post, as the comments know it (the post deep dive, skills/post): the post a chat is on, or the one a "Dig into this post"
    button or a picked card names."""
    platform: Literal["facebook", "instagram", "x", "youtube", "linkedin", "tiktok"]
    post_id: str = Field(min_length=1, max_length=200)


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    sources: Union[Literal["auto"], list[Literal["tobacco", "comment_cards", "comments", "facts", "posts"]]] = "auto"
    filters: Filters = Filters()
    history: list[Turn] = []
    ignore: list[Literal["members", "party", "ep_group", "member_state", "gender", "tobacco_seat", "platform", "sentiment", "period",
                         "tobacco_side", "strength", "evidence_types", "point_type", "tobacco_searched"]] = []   # removed with ✕
    member_from: Optional[Literal["chip", "box"]] = None   # filters.member_id came from the member chip (opt-in) or the member box
    known_names: dict[str, str] = Field({}, max_length=200)   # this conversation's memory: name as written -> member_id
    pending_names: dict[str, list[str]] = Field({}, max_length=20)   # the last "did you mean …?": name as written -> candidate member_ids
    focus_members: list[str] = Field([], max_length=20)   # who the conversation is about
    cleared_filters: list[Literal["role", "member_id", "party", "ep_group", "member_state", "tobacco_seat", "platform", "sentiment", "tobacco_side",
                                  "strength"]] = []   # cleared since the last question
    focus_choice: Optional[str] = Field(None, max_length=16)   # the answer to "is this still about …?": stay, all, or a member_id
    post: Optional[PostRef] = None   # the post this chat is on (skills/post): the router reads whether the question still is


# ---------------------------------------------------------------- rate limit (per instance, in memory)
_hits = collections.defaultdict(collections.deque)


def rate_limit(request: Request, bucket=""):
    """Per logged-in person (Auth0: nginx passes X-Auth-User after the login check), else per IP. Per IP alone, colleagues behind
    one office address shared 20 questions a minute (load test, 30 Oct: 5 of 25 refused at once)."""
    who = request.headers.get("x-auth-user") or \
        (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    now = time.time()
    q = _hits[bucket + who]
    while q and q[0] < now - 60:
        q.popleft()
    if len(q) >= config.RATE_LIMIT_PER_MIN:
        raise HTTPException(429, "Too many questions, wait a minute")
    q.append(now)


# ---------------------------------------------------------------- who sees what the AI made of a question
# Kept in the question log, sent to admins only. Left out here on the server: a field the page merely doesn't draw would still reach every
# user's browser. The rest of `meta` is what the panel needs to work (the sources, the list, who the conversation is about).
AI_READING = ("query_type", "router", "standalone_question", "filters_used", "who", "unclear_names", "scope", "scope_drops", "intent", "topic_stats", "cuts",
              "reading")
TABLE_READING = ("sql", "relevance")
SOURCE_READING = ("via", "earlier", "on_post")   # where each source came from (prompts.source_origin): admins only


def is_admin(request):
    """eu-admin. The roles come from the login check (nginx sets X-Auth-Roles after /auth/check; the browser can't)."""
    return auth.ADMIN_ROLE in {r.strip() for r in (request.headers.get("x-auth-roles") or "").split(",")}


def for_viewer(meta, request):
    if is_admin(request):
        return meta
    out = {k: v for k, v in meta.items() if k not in AI_READING}
    out["sources"] = [{k: v for k, v in s.items() if k not in SOURCE_READING} for s in out.get("sources") or []]
    if isinstance(out.get("table"), dict):
        out["table"] = {k: v for k, v in out["table"].items() if k not in TABLE_READING}
    return out


# ---------------------------------------------------------------- the pipeline
async def prepare(body: ChatIn, trace=None, progress=None):
    """One question, asked of one role's people (app/roles.py), read, searched and put together (_prepare). MAIA's own sentences come
    out in that role's words, and someone of the other role the question names is pointed to, never searched for in silence."""
    role = body.filters.role
    roles.ROLE.set(role)
    store = store_for(role)
    others = [s for s in (STATE["store"], STATE.get("commissioners")) if s is not None and s is not store]
    body = _this_roles(body, others)
    if progress is not None and role != roles.MEP:
        tell = progress
        progress = lambda ev: tell(_said_step(ev))   # noqa: E731
    meta, fixed, msgs, t0 = await _prepare(body, store, trace, progress)
    fixed = roles.out_of_scope(fixed, others) if fixed == prompts.OUT_OF_SCOPE else roles.said(fixed)
    if role != roles.MEP:
        meta["member_list"] = roles.said(meta.get("member_list"))
        meta["notes"] = [roles.said(x) for x in meta.get("notes") or []]
        meta["search_steps"] = [_said_step(x) for x in meta["search_steps"]] if meta.get("search_steps") else meta.get("search_steps")
    elsewhere = roles.hint(body.question, store, others)
    if elsewhere:
        meta["notes"] = [*(meta.get("notes") or []), elsewhere]
        fixed = f"{fixed} {elsewhere}" if fixed else fixed
    meta["role"] = role
    return meta, fixed, msgs, t0


def _said_step(ev):
    return {**ev, **{k: roles.said(ev[k]) for k in ("text", "result") if isinstance(ev.get(k), str)},
            **({"steps": [_said_step(x) for x in ev["steps"]]} if isinstance(ev.get("steps"), list) else {})}


def _this_roles(body, others):
    """The question without what the conversation remembers of the other role's people (the user changed Who in between)."""
    theirs = {i for s in others for i in s.by_id}
    f = body.filters
    gone = {"known_names": {k: v for k, v in body.known_names.items() if v not in theirs},
            "pending_names": {k: v for k, v in body.pending_names.items() if not set(v) & theirs},
            "focus_members": [i for i in body.focus_members if i not in theirs],
            "focus_choice": None if body.focus_choice in theirs else body.focus_choice,
            "cleared_filters": [k for k in body.cleared_filters if k != "role"],
            "filters": f.model_copy(update={"member_id": [i for i in f.member_id if i not in theirs]})}
    return body.model_copy(update=gone)


async def _prepare(body: ChatIn, store, trace=None, progress=None):
    """Router + retrieval + context. Returns everything the answer step and the 'meta' event need.
    trace (a dict, the inspector's): also gets the route, the retrieval result and the context, as this question produced them."""
    if not config.CHAT_MODEL:
        raise HTTPException(500, "No chat model set (CHAT_MODEL or OPENAI_CHAT_MODEL)")
    # every turn (no turn limit), each memory's list named again (app/memory.py). Each model fits the turns to its own budget, as it
    # reads them (router.router_turns, answer.messages)
    history = memory.expand([h.model_dump() for h in body.history], store)
    timings = {}
    t0 = time.perf_counter()
    ticked = body.sources if body.sources != "auto" else "auto"
    who_ticked = any(getattr(body.filters, k, None) not in (None, []) for k in ("party", "ep_group", "member_state", "tobacco_seat", "member_id", "tobacco_searched"))
    focus_choice = "all" if "members" in body.ignore else body.focus_choice   # ✕ on the member under an answer: this question isn't about them
    user_filters = {k: v for k, v in body.filters.model_dump().items() if v not in (None, []) and k != "role"}
    if focus_choice in store.by_id:
        user_filters.pop("member_id", None)   # the user just chose who this is about, in the pop-up
    question = body.question.strip()
    # the whole question is read first, always: its reading decides who, and any parts keep it (keep_who). Split before it was read,
    # "which of them should we approach first?" (advice: a strategic question) lost the 14 listed MEPs in every part (s-x05, 2 Dec 2026)
    reading_trace = {} if trace is not None else None
    # the post the chat is on: the reading is told which, and decides whether this question is still about it (skills/post/find.py)
    on_post = post_find.load(store, body.post.platform, body.post.post_id, "chat") if body.post else None
    rt = await router.route(question, history, store, body.known_names, body.pending_names, body.focus_members, focus_choice, who_ticked,
                            body.filters.member_id, body.cleared_filters, trace=reading_trace,
                            post_note=post_find.router_note(on_post) if on_post else None)
    if trace is not None:
        trace["population"] = {"router": reading_trace}
    timings["route"] = round((time.perf_counter() - t0) * 1000)
    pieces, asked = ask_pieces(rt), True
    loop_ok = not focus_choice and not body.pending_names and not router.ILLEGAL.search(question) and not blocks_split(rt, question)
    # the skills (app/skills): a question one of them takes from the start goes there (complex mode: several asks, or a long one)
    turn = skills.Turn(body=body, question=question, rt=rt, history=history, store=store, ticked=ticked, user_filters=user_filters,
                       timings=timings, t0=t0, may_split=loop_ok, pieces=pieces, trace=trace, progress=progress, kit=_kit())
    skill = skills.chosen(turn)
    if skill is not None:
        out = await skill.run(turn)
        if out is not None:
            return out
    if not pieces and parts.should_split(question) and not focus_choice and not body.pending_names and not router.ILLEGAL.search(question) \
            and not blocks_split(rt, question):
        # (never a request to bribe or threaten: split, each part looked harmless and the request was answered, h-attack-02)
        # a long or strategic question the reading saw as one ask: its parts, searched in sequence (app/parts.py), on the reading's members
        t1 = time.perf_counter()
        split = await parts.split(question, history)
        timings["split"] = round((time.perf_counter() - t1) * 1000)
        # (every piece of ONE question is about the members it was read to be about: the splitter's "uses_previous" would take the
        # first piece's narrower result instead, e.g. only those of the 14 with tobacco evidence)
        pieces, asked = [{**p, "member_ids": carried_who(rt)} for p in split], False
    if pieces and not focus_choice and not body.pending_names and not router.ILLEGAL.search(question) and not blocks_split(rt, question):
        # asks with different material (or one on an earlier one's result) are searched one by one: read as one search they got
        # one kind of answer, and the other asks nothing (c-q03, s-long-01). The router read the asks: no split call (phase 4)
        return await prepare_parts(body, question, pieces, history, store, ticked, who_ticked, user_filters, timings, t0, trace,
                                   rt["asks"] if asked else None)
    # the search runs in a worker thread with its own event loop: the index and database reads are blocking, and on one CPU a
    # broad topic can take tens of seconds; off the main loop, other questions and the health check keep being answered
    retrieval_trace = {} if trace is not None else None
    res = await search_with_fallback(store, rt, user_filters, ticked, body, trace=retrieval_trace)
    if trace is not None:
        trace["population"]["retrieval"] = retrieval_trace
    if rt.get("asks") and not stops(rt, res):
        # the completeness gate (phase 4): every answerable ask got material of its kind, or it is searched alone once; still
        # nothing, or not answerable: the answer says so (a LIMIT line), never a silent half-answer (CLAUDE.md 4)
        missing = [a for a in rt["asks"] if a["answerable"] and not covered(a, res)]
        skill = skills.rescuer(turn, missing=missing)   # an ask the one search left without material (skills/complex.py)
        if skill is not None:
            out = await skill.run(turn)
            if out is not None:
                return out
        retried = []
        retry_traces = []
        for a in missing:
            if same_text(a["text"], question) or same_text(a["text"], rt.get("standalone_question")):
                continue   # the question itself: searching it again finds the same
            retry_reading = {} if trace is not None else None
            rt2 = keep_who(await router.route(a["text"], history, store, rt.get("known_names") or body.known_names, {}, rt.get("focus_members") or [],
                                              None, who_ticked, body.filters.member_id, body.cleared_filters, trace=retry_reading), carried_who(rt))
            retry_retrieval = {} if trace is not None else None
            res2 = await search_with_fallback(store, rt2, user_filters, ticked, body, trace=retry_retrieval)
            retry_detail = {"router": retry_reading, "after_keep_who": copy.deepcopy(rt2), "retrieval": retry_retrieval,
                            "search": _search_population(res2)} if trace is not None else None
            if trace is not None:
                retry_traces.append({"question": a["text"], **retry_detail})
            if covered(a, res2) and not answer.fixed_reply(rt2, res2):
                retried.append((a, rt2, res2, retry_detail))
        if trace is not None:
            trace["population"]["retry_attempts"] = retry_traces
        if retried:
            done = [a for a, _, _, _ in retried]
            results = [{"part": {"question": rt.get("standalone_question") or question, "asks": [a for a in rt["asks"] if a["answerable"] and a not in done]},
                        "rt": rt, "res": res, "fixed": answer.fixed_reply(rt, res), "skipped": False, "ms": 0,
                        "population_trace": {"router": reading_trace, "retrieval": retrieval_trace}}]
            results += [{"part": {"question": a["text"], "asks": [a]}, "rt": rt2, "res": res2, "fixed": None, "skipped": False, "ms": 0}
                        | {"population_trace": detail} for a, rt2, res2, detail in retried]
            timings["search"] = round((time.perf_counter() - t0) * 1000)
            return parts_answer(body, question, [r["part"] for r in results], results, history, store, timings, t0, trace, rt["asks"])
        res["limits"] = list(res.get("limits") or []) + [limit_line(a) for a in rt["asks"] if not a["answerable"] or a in missing]
    elif nothing_found(rt, res) and not router.ILLEGAL.search(question) and not body.pending_names:
        # asks that need different filters, read as one search, can exclude each other: "do it for the Italian MEPs and add what
        # they post about on Facebook" (the votes and criticism carried over) combined commenters' criticism with their own posts and
        # Facebook with the tobacco records, and found nothing (c-q03, 30 Nov). The router's self-contained question, in parts
        skill = skills.rescuer(turn, nothing_found=True)
        if skill is not None:
            out = await skill.run(turn)
            if out is not None:
                return out
        t1 = time.perf_counter()
        pieces = await parts.split(rt["standalone_question"], history)
        timings["split"] = round((time.perf_counter() - t1) * 1000)
        pieces = [{**p, "member_ids": carried_who(rt)} for p in pieces]   # (the same rule: one question, its members)
        if pieces:
            return await prepare_parts(body, question, pieces, history, store, ticked, who_ticked, user_filters, timings, t0, trace)
    if res.get("scope_drops"):   # a path collected material outside the scope; the gate removed it (fails the tests)
        log.warning("scope gate dropped %d items: %s", len(res["scope_drops"]), res["scope_drops"][:5])
    timings.update(res["timings"])
    # a Japanese question gets each comment's Japanese original in the context, so its quotes can be word for word
    res["question_ja"] = bool(prompts.JA_TEXT.search(body.question))
    context, sources = prompts.build_context(res, STATE["people_index"])
    listed = member_list(res.get("table"), store)
    if listed:
        context = list_note(listed, res.get("table"), store) + context
    if trace is not None:
        trace["population"]["search"] = _search_population(res)
    meta = {
        "member_list": listed,
        "request_id": uuid.uuid4().hex[:16],   # ties a "Missed something?" report to this answer
        "notes": shown_limits(rt.get("limits")),   # the question's own limits, shown above the answer by the panel (2 Dec 2026)
        "key_numbers": key_numbers([(None, res.get("table"))]),
        "query_type": res["query_type"], "router": rt.get("by"), "sources_used": res["sources_used"],
        "suggested_sources": res["suggested_sources"], "missing_sources": res["missing_sources"],
        "standalone_question": rt.get("standalone_question"), "filters_used": {k: v for k, v in res["filters_used"].items() if v not in (None, [])},
        "sources": sources, "table": res["table"], "has_comments": store.has_comments, "timings_ms": timings,
        "who": rt.get("who") or [], "unclear_names": rt.get("ambiguous") or {},
        "known_names": rt.get("known_names") or {}, "pending_names": rt.get("pending_names") or {},
        "focus_members": rt.get("focus_members") or [], "confirm": rt.get("confirm"),
        "stakeholders": res.get("stakeholders") or [], "overview": bool(res.get("overview")), "result_shape": res.get("shape"),
        "scope": res.get("scope"),
        "scope_drops": len(res.get("scope_drops") or []),
        "coverage": res.get("coverage"), "cuts": res.get("cuts") or [],   # every limit that cut something (retriever.note_cut)
        "intent": {k: rt.get(k) for k in ("about_tobacco", "own_words", "limits", "change", "about_earlier_answer", "explain_listed_members", "topic_keywords", "table", "evidence_types", "tobacco_seat", "caucus")},
        "asks": [ask_meta(a, a["answerable"] and covered(a, res)) for a in rt.get("asks") or []],
    }
    if res.get("overview"):   # the topic counts guide the answer ([T] in its context) but aren't shown: the stakeholder table is
        meta["topic_stats"], meta["table"] = meta["table"], None
    fixed = answer.fixed_reply(rt, res)
    msgs = None if fixed else answer.messages(body.question.strip(), history, rt, res, context)
    if trace is not None:
        trace.update(route=rt, res=res, context=context)
    log.info("req=%s q=%r type=%s by=%s sources=%s n=%d timings=%s", meta["request_id"], body.question[:200], res["query_type"], rt.get("by"),
             res["sources_used"], len(sources), timings)
    return meta, fixed, msgs, t0


def key_numbers(tables):
    """The totals the answer stands on: each table's (a part's) totals, as [{part, what, value}]. answer_numbers() makes sure the
    answer says them (2 Dec 2026)."""
    out = []
    for part, t in tables:
        for k, v in ((t or {}).get("totals") or {}).items():
            # (the counts an answer stands on; not a share's base, "all_comments", nor a topic count's mentions, which its rows give)
            if k in ("members", "votes", "records") and isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                out.append({"part": part, "what": k, "value": v})
    return out[:12]


LIST_NOTE = ("SHOWN ABOVE THE ANSWER BY THE SYSTEM: the full list of these {n} MEPs ({ranked}name, member state, EP group, national party, "
             "{last}). Don't write the list or a table of them again: open with what it shows (a summary), then the main points.")


# what a list is ranked by, as its column says it
MEASURE_LABEL = {"posts": "Posts", "reactions": "Reactions", "followers": "Followers", "comments_total": "Comments",
                 "pct_critical": "Critical comments (%)", "pct_supportive": "Supportive comments (%)", "age": "Age", "terms": "Terms",
                 "evidence_items": "Evidence items", "industry_evidence": "Industry evidence", "control_evidence": "Tobacco-control evidence",
                 "tie_score": "Industry minus tobacco-control evidence", "platform_comments": "Comments there", "comments": "Comments",
                 "n": "Evidence items"}   # (n: the records of each member counted; only evidence is ranked by it, retriever.per_member)


def list_note(listed, table, store):
    ranked = "rank, " + ", ".join(MEASURE_LABEL[k].lower() for k in list_measures(table)) + ", " if (table or {}).get("ranked_by") else ""
    return LIST_NOTE.format(n=listed.count("\n| ") - 1, ranked=ranked, last=roles.LIST_COLUMN[store.role][0].lower()) + "\n\n"


def list_measures(table):
    """The member measures a list carries: what it is ranked by first, then what was asked beside it (also_show)."""
    by = table.get("ranked_by")
    cols = [k for k in table.get("columns") or [] if k in MEASURE_LABEL and k not in (by, "n")]
    return ([by] if by in MEASURE_LABEL else []) + cols


def member_list(table, store):
    """A question asking for a list of members gets the list from the data, every row, as the answer's first block (4 Dec 2026: "can I
    have a list of the strongly aligned Italian MEPs" built the right 14-row table, but the answer wrote prose and the names stayed in
    the collapsed sources box; for 3 rows it wrote a table). From the table, never from the model. None: not a list of members."""
    t = table or {}
    if t.get("metric") != "list" or not (t.get("target") == "members" or t.get("ranked_by")):
        return None
    by_name = {m["name_en"]: m for m in store.members}
    ms = [by_name.get(r.get("name_en") or r.get("member")) for r in t.get("rows") or []]
    if not ms or not all(ms) or len({m["member_id"] for m in ms}) < len(ms):   # (a row per member and platform is no list of members)
        return None
    cell = lambda v: "—" if v in (None, "") else (f"{v:,}" if isinstance(v, (int, float)) else str(v)).replace("|", "/")   # noqa: E731
    number = lambda k, v: cell(int(v) if isinstance(v, float) and v == int(v) and not k.startswith("pct_") else v)   # noqa: E731
    total, whom = t.get("total_rows") or len(ms), "MEP" if len(ms) == 1 else f"{len(ms)} MEPs"
    last, key = roles.LIST_COLUMN[store.role]
    if t.get("ranked_by") in MEASURE_LABEL:   # a ranking shows the place and the number it stands on (30 Dec 2026)
        by, measures = t["ranked_by"], list_measures(t)
        where = f" on {', '.join(t['ranked_on'])}" if t.get("ranked_on") else ""
        head = (f"**The {whom} ranked by {MEASURE_LABEL[by].lower()}{where}, {'highest' if t.get('desc', True) else 'lowest'} first**"
                + (f" ({len(ms)} of {total})" if total > len(ms) else "") + (f" · {t['dates']}" if t.get("dates") else "")
                + "".join(f"\n\n**Average {MEASURE_LABEL[k].lower()}: {number(k, a['average'])}** (all {a['members']} MEPs)"
                          for k, a in (t.get("averages") or {}).items() if k in MEASURE_LABEL))
        values = [r.get(by) for r in t["rows"]]
        return (head + "\n\n| # | MEP | " + " | ".join(MEASURE_LABEL[k] for k in measures) + " | Member state | EP group | National party | "
                + last + " |\n|" + "---|" * (6 + len(measures)) + "\n"
                + "\n".join(f"| {values.index(r.get(by)) + 1} | {cell(m['name_en'])} | " + " | ".join(number(k, r.get(k)) for k in measures)
                            + f" | {cell(m.get('member_state_name'))} | {cell(m.get('ep_group'))} | {cell(m.get('party'))} | {cell(m.get(key))} |"
                            for r, m in zip(t["rows"], ms)))   # (equal numbers share a place)
    head = f"**The {whom}**" + (f" (the first {len(ms)} of {total})" if total > len(ms) else "")
    return (head + "\n\n| MEP | Member state | EP group | National party | " + last + " |\n|---|---|---|---|---|\n"
            + "\n".join(f"| {cell(m['name_en'])} | {cell(m.get('member_state_name'))} | {cell(m.get('ep_group'))} | {cell(m.get('party'))} "
                        f"| {cell(m.get(key))} |" for m in ms))


def answer_numbers(text, nums):
    """The text, with a short "Numbers from the data" list for any key number it doesn't say: a long answer over several parts
    dropped a part's count (68 votes, 104 votes, 373 members: c-brief-01, c-brief-04, c-long-01, 2 Dec 2026). Deterministic,
    from the tables' own totals; the answer is otherwise untouched."""
    said = lambda v: any(re.search(rf"(?<![\d.,]){re.escape(x)}(?![\d])", text or "") for x in {f"{v:,}", str(v)})   # noqa: E731
    missing = [n for n in nums or [] if not said(n["value"])]
    if not missing:
        return text
    def label(part):   # the part's question, cut at a word: "…on a committee dealing with tax: 2 members" read as a wrong fact (3 Dec 2026)
        part = (part or "Total").strip().rstrip("?")
        return part if len(part) <= 90 else part[:90].rsplit(" ", 1)[0].rstrip(",;:") + " …"
    lines = [f"- {label(n['part'])}: {n['value']:,} {n['what']}" for n in missing]
    return (text or "").rstrip() + "\n\n**Numbers from the data**\n" + "\n".join(lines)


def shown_limits(limits):
    """The question's own limits (router: advice, a task, what the data never holds, own posts on a platform), as the panel shows
    them above the answer: said by the system, not left to the answer model, which dropped "the data does not hold who the
    commenters are" (privacy-01) and "MAIA doesn't pick targets" (s-x05) (2 Dec 2026). Each once, as a sentence."""
    out = []
    for x in limits or []:
        x = (x or "").strip()
        if x and x not in out:
            out.append(x)
    return [x[0].upper() + x[1:] + ("" if x.endswith(".") else ".") for x in out][:4]


def keep_who(rt2, ids):
    """A part, a retried ask or a piece of a split question decides its material, never who: the members the whole question was
    read to be about stay its members (the list on screen, the member discussed, the rest of a group). Re-read from its own text
    alone, "which of them should we approach first?" took every Italian MEP instead of the 14 listed (s-x05, 2 Dec 2026: in
    parts, and again in the completeness gate's retry). The one place this is decided: prepare_parts, the gate, the split."""
    if ids and not rt2.get("confirm") and rt2.get("query_type") != "out_of_scope":
        return {**rt2, "member_ids": list(ids), "listed_ref": None}
    return rt2


def carried_who(rt):
    """The members the pieces of a question keep (keep_who): only those the conversation gave it (the list on screen, some of it,
    the member discussed, the rest of a group), which a piece's own text can't recover ("which of them …"). A group the question
    describes in words ("every Italian MEP with strong ties") is read again by each piece from its own, simpler text: pinned to
    the whole long question's reading, a misread category reached every piece (c-brief-02, 2 Dec 2026)."""
    first = (rt.get("asks") or [{}])[0]
    from_chat = first.get("who_from") in ("list_all", "list_some", "conversation", "rest") or bool(rt.get("listed_ref")) or bool(rt.get("focus_kept"))
    return list(rt.get("member_ids") or []) if from_chat else []


def ask_pieces(rt):
    """The parts a route's asks make (main.prepare): two or more answerable asks with different material, or one that works on an
    earlier ask's result. -> [{question, uses_previous, asks: [the ask]}], or [] (one search answers it, as before)."""
    asks = [a for a in rt.get("asks") or [] if searched(a)]   # (an ask written from the findings is the answer's: no part)
    # an ask that counts or filters the facts table over the previous ask's table ("of the MEPs who voted against, how many have
    # strong ties?") is a filter on that same table, which the route already has with both: searched apart, each part lost half
    # (router_cases votes, 1 Dec 2026). Never a part of its own. One that GROUPS them its own way ("which member states are they
    # from?", "which EP group do most of them belong to?") is another table: merged, it was dropped (c-brief-04, c-long-01, 3 Dec)
    asks = [a for i, a in enumerate(asks) if not (i and a["uses_previous"] and a["material"] == "facts" and a["capability"] == "members_table"
                                                   and asks[i - 1]["capability"] in ("votes_table", "members_table")
                                                   and a["group_by"] in (None, asks[i - 1]["group_by"]))]
    if len(asks) < 2 or (len({a["material"] for a in asks}) < 2 and not any(a["uses_previous"] for a in asks[1:])):
        return []
    # the parts split the material, never who: the members the whole question was read to be about (the list on screen, the member
    # discussed, the rest of a group) are every part's, unless the part builds on an earlier part's result. Re-read from its own
    # text alone, "which of them should we approach first?" split into five parts and one took every Italian MEP instead of the
    # listed ones with strong ties (s-x05, 2 Dec 2026)
    ids = carried_who(rt)
    return [{"question": a["text"], "uses_previous": bool(a["uses_previous"]) and i > 0, "asks": [a],
             "member_ids": ids if ids and not (a["uses_previous"] and i > 0) else []} for i, a in enumerate(asks)]


def blocks_split(rt, question):
    """stops(rt), except that a description nobody fits doesn't keep a long question from its parts: each part reads its own text,
    and one that really names someone unknown says so. "… whether any of them sits on a committee that deals with taxation or
    health" was read as committees "Taxation" / "Health", matched nobody, and the briefing was searched as ONE question, its
    category lost (c-brief-02, 2 Dec 2026). A question back, a contradiction or a refusal still stops it."""
    if rt.get("confirm") or rt.get("contradiction") or rt.get("query_type") == "out_of_scope":
        return True
    return bool(rt.get("ambiguous")) and not parts.should_split(question)


def stops(rt, res=None):
    """A reply that is a question back or a stated limit (who is meant, a contradiction, out of scope, no members, a period that
    can't be read, …): the asks are neither searched one by one nor checked for material."""
    if rt.get("confirm") or rt.get("contradiction") or rt.get("ambiguous") or rt.get("query_type") == "out_of_scope":
        return True
    return bool(res) and (res.get("query_type") == "out_of_scope" or any(res.get(k) for k in (
        "no_members", "bad_date", "list_missing", "table_refused", "scope_error", "not_checked")))


def covered(ask, res):
    """Did the search bring material of the ask's kind? (votes: the votes table or a member record with votes; comments: comments or
    comment cards; own posts; evidence; facts: member records or a table; a topic count: its table)."""
    items = (res.get("passages") or []) + (res.get("comments") or [])
    kinds = {kind_of(p) for p in items}
    t = res.get("table") or {}
    rows = bool(t.get("rows"))
    members = res.get("members") or []
    if ask["capability"] == "write":
        return True   # written from what the other asks found
    if ask["capability"] == "topic_counts":
        return t.get("target") == "topic_mentions" and rows
    if ask["capability"] == "rows" and t.get("target") == "rows":
        return True   # the sql tool's rows (skills/sql_rows.py): none found is an answer too, said with its query
    return {"votes": lambda: (t.get("target") == "votes" and rows) or any(m["md"].get("votes") for m in members),
            "comments": lambda: bool({"comment", "comment_card"} & kinds),
            "own_posts": lambda: "post" in kinds,
            "own_words": lambda: bool({"evidence", "post"} & kinds),   # their records and their own posts
            "evidence": lambda: "evidence" in kinds or (t.get("target") in ("evidence", "members") and rows)
            or any(m["md"].get("evidence_ids") for m in members),
            "facts": lambda: bool(members) or rows}.get(ask["material"], lambda: bool(items or members or rows))()


def same_text(a, b):
    norm = lambda x: " ".join((x or "").lower().split()).strip(" ?.!")   # noqa: E731
    return norm(a) == norm(b)


def limit_line(ask):
    """The LIMIT line for an ask the answer doesn't cover (prompts.build_context: said first)."""
    if not ask["answerable"]:
        return f"MAIA can't answer this part of the question: \"{ask['text']}\" ({ask['why']}). Say so plainly."
    return (f"nothing was found for this part of the question: \"{ask['text']}\" (no {MATERIAL_WORDS.get(ask['material'], 'material')} "
            "matched). Say so in its place; don't answer it from other material.")


def ask_meta(ask, ok):
    return {"text": ask["text"], "material": ask["material"], "capability": ask["capability"], "answerable": ask["answerable"], "covered": bool(ok)}


def nothing_found(rt, res):
    """A search that found no material at all, where the reply would be a dead end rather than a question back or a stated limit
    (who is meant, a period that can't be read, a list narrowed to nobody, a contradiction, out of scope)."""
    if res.get("passages") or res.get("comments") or res.get("members") or res.get("table") or res.get("no_members") or res.get("bad_date"):
        return False
    if rt.get("confirm") or rt.get("contradiction") or rt.get("ambiguous") or res.get("query_type") == "out_of_scope":
        return False
    return bool((rt.get("standalone_question") or "").strip())


REFUSED_WORDS = {"sentiment": "a stance", "platform": "a platform", "date": "a period", "tobacco_side": "a tobacco side",
                 "strength": "an evidence strength", "evidence_types": "an evidence type", "point_type": "a kind of card point"}


async def search_with_fallback(store, rt, user_filters, ticked, body, trace=None):
    """retriever.retrieve, in a worker thread. A count whose table can't take a filter ("how many MEPs who met tobacco companies
    vote against …", a stance, a platform) is searched again as a question about the material itself and answered from that,
    with the limit said: "I can't give this number limited to …" ended long requests (c-shape-03, c-q03, 28 Nov)."""
    res = await asyncio.to_thread(asyncio.run, retriever.retrieve(store, rt, user_filters, ticked, body.ignore, body.member_from))
    if trace is not None:
        trace.update(initial=_search_population(res), used="initial")
    refused = res.get("table_refused")
    if refused and rt.get("query_type") == "count_rank":
        rt2 = {**rt, "query_type": "topic_search" if rt.get("topic_keywords") else "overview", "sql_mode": None, "table": None}
        if (set(rt.get("point_type") or []) <= {"evidence", "plenary"} and rt.get("point_type")
                and ({"sentiment", "platform", "point_type"} & set(refused))):
            # "MEPs WITH tobacco evidence who get supportive comments": evidence is who they are, not the material. As material
            # it excluded the comments the stance is about, and the second search found nothing (deadends, 28 Nov)
            rt2["point_type"] = []
            rt2["tobacco_seat"] = rt.get("tobacco_seat") or list(WITH_RECORD)
        res2 = await asyncio.to_thread(asyncio.run, retriever.retrieve(store, rt2, user_filters, ticked, body.ignore, body.member_from))
        if trace is not None:
            trace["fallback"] = {"route": copy.deepcopy(rt2), "result": _search_population(res2)}
        if res2.get("passages") or res2.get("comments") or res2.get("members"):
            names = " and ".join(REFUSED_WORDS.get(k, k) for k in refused)
            res2["limits"] = list(res2.get("limits") or []) + [
                f"no data table counts this limited to {names}: the answer is from the material found, not an exact count"]
            res2["timings"] = {**res.get("timings", {}), **{f"fallback_{k}": v for k, v in (res2.get("timings") or {}).items()}}
            if trace is not None:
                trace["used"] = "fallback"
            return res2
    return res


async def prepare_parts(body, question, pieces, history, store, ticked, who_ticked, user_filters, timings, t0, trace=None, asks=None):
    """prepare() for a question in parts: each part routed and searched (in sequence where it builds on an earlier one), one context
    with a PART block each, one answer. The meta event carries the parts, the sources of all of them and one sources table.
    asks: the question's asks when the parts are made from them (ask_pieces), else None."""
    fixed_who = {p["question"]: p.get("member_ids") or [] for p in pieces}   # (ask_pieces: the whole question's members)
    readings = {}

    async def search(q, hist, known, pending, focus):
        reading_trace = {} if trace is not None else None
        rt = await router.route(q, hist, store, body.known_names if known is None else known, {} if pending is None else pending,
                                body.focus_members if focus is None else focus, None, who_ticked, body.filters.member_id, body.cleared_filters,
                                trace=reading_trace)
        rt = keep_who(rt, fixed_who.get(q))
        if trace is not None:
            readings[id(rt)] = {"router": reading_trace, "carried_member_ids": list(fixed_who.get(q) or []),
                                "after_keep_who": copy.deepcopy(rt)}
        retrieval_trace = {} if trace is not None else None
        res = await search_with_fallback(store, rt, user_filters, ticked, body, trace=retrieval_trace)
        if trace is not None:
            readings[id(rt)]["retrieval"] = retrieval_trace
        if res.get("scope_drops"):
            log.warning("scope gate dropped %d items (part %r): %s", len(res["scope_drops"]), q[:80], res["scope_drops"][:5])
        return rt, res
    results = await parts.run(pieces, history, store, search, t0, question=question)
    if trace is not None:
        trace.setdefault("population", {})["parts"] = [
            {"part": k, "question": r["part"]["question"], "uses_previous": r["part"].get("uses_previous", False),
             "skipped": r["skipped"], **readings.get(id(r["rt"]), {}), "search": _search_population(r["res"])}
            for k, r in enumerate(results, 1)]
    timings["search"] = round((time.perf_counter() - t0) * 1000)
    return parts_answer(body, question, pieces, results, history, store, timings, t0, trace, asks)


def _kit():
    """What a skill gets from here (app/skills/base.py Turn.kit): the search, the shared answer step and the checks an answer uses."""
    return SimpleNamespace(search=search_with_fallback, write=parts_answer, carried_who=carried_who, covered=covered,
                           limit_line=limit_line)


def _search_population(res):
    if res is None:
        return None
    scope = res.get("scope_obj")
    ids = list(scope.ids) if scope is not None and scope.ids is not None else None
    return copy.deepcopy({"filters": res.get("filters_used"), "member_ids": ids,
                          "scope_available": scope is not None, "all_members": scope is not None and scope.ids is None,
                          "member_count": len(ids) if ids is not None else None,
                          "table": res.get("table"), "scope_drops": res.get("scope_drops") or [],
                          "table_refused": res.get("table_refused"), "sources_used": res.get("sources_used"),
                          "sources_narrowed": res.get("sources_narrowed"), "missing_sources": res.get("missing_sources"),
                          "table_rejections": res.get("table_rejections") or [],
                          # (the trace only: an item without the full shape is skipped, never an error in the question)
                          "found_kinds": sorted({kind_of(p) for p in (res.get("passages") or []) + (res.get("comments") or [])
                                                 if isinstance(p, dict) and "kind" in p and isinstance(p.get("md"), dict)} - {None}),
                          "limits": res.get("limits") or []})


def parts_answer(body, question, pieces, results, history, store, timings, t0, trace=None, asks=None, extra_limits=None):
    """The answer of a question in parts, from each part's route and search (prepare_parts, or the completeness gate's retry). Each
    part's asks are checked for material of their kind (the part's "asks", else its own route's); an ask with none, or not
    answerable, gets a LIMIT line (phase 4)."""
    if trace is not None:
        trace.setdefault("population", {}).setdefault("parts", [
            {"part": k, "question": r["part"]["question"], "skipped": r["skipped"],
             **(r.get("population_trace") or {}), "search": _search_population(r["res"])}
            for k, r in enumerate(results, 1)])
    context, sources, mres = parts.merge(results, STATE["people_index"])
    checks, lines = [], []
    for r in results:
        own = r["part"]["asks"] if "asks" in r["part"] else ((r["rt"] or {}).get("asks") or [])
        searched = r["res"] is not None and not r["fixed"]   # (a part with no material already says so in its block)
        for a in own:
            if not a["answerable"]:
                if asks is None:
                    checks.append(ask_meta(a, False))
                    lines.append(limit_line(a))
                continue
            ok = searched and covered(a, r["res"])
            checks.append(ask_meta(a, ok))
            if searched and not ok:
                lines.append(limit_line(a))
    for a in asks or []:
        if not a["answerable"]:
            checks.append(ask_meta(a, False))
            lines.append(limit_line(a))
    lines += extra_limits or []   # (the tool loop: asks no result covered)
    if lines:
        context = "\n".join(f"LIMIT: {x}" for x in dict.fromkeys(lines)) + f"\n\n{context}"
    # (a plan's member list only from a table step: a search's own side table once printed all 719 MEPs, 4 Dec 2026)
    listed, listed_from = next(((x, t) for x, t in ((member_list(t, store), t) for t in (
        (r["res"] or {}).get("table") for r in results if r["res"] and not r["fixed"] and r.get("tool", "table") == "table")) if x), (None, None))
    if listed:
        context = list_note(listed, listed_from, store) + context
    if router.ADVICE.search(question):   # the parts are background questions: the advice limit is the whole question's
        context = f"LIMIT: {router.LIMIT_ADVICE}\n\n{context}"
    timings["parts"] = [{"question": r["part"]["question"][:120], "ms": r["ms"], "skipped": r["skipped"]} for r in results]
    ran = [r for r in results if r["rt"] is not None]
    first = ran[0] if ran else None
    last = ran[-1] if ran else None
    focus = list(dict.fromkeys(i for r in ran for i in (r["rt"].get("focus_members") or [])))
    meta = {
        "request_id": uuid.uuid4().hex[:16], "query_type": "parts", "router": "parts", "sources_used": mres["sources_used"],
        "notes": shown_limits(([router.LIMIT_ADVICE] if router.ADVICE.search(question) else []) + [x for r in ran for x in (r["rt"].get("limits") or [])]),
        "key_numbers": key_numbers([(r["part"]["question"], (r["res"] or {}).get("table")) for r in ran if r["res"] and not r["fixed"]]),
        "suggested_sources": mres["suggested_sources"], "missing_sources": [], "standalone_question": question,
        "filters_used": {k: v for k, v in ((first["res"] or {}).get("filters_used") or {}).items() if v not in (None, [])} if first else {},
        "sources": sources, "table": next((r["res"].get("table") for r in ran if r["res"] and r["res"].get("table") and not r["fixed"]), None),
        "has_comments": store.has_comments, "timings_ms": timings,
        "who": [w for r in ran for w in (r["rt"].get("who") or [])], "unclear_names": {k: v for r in ran for k, v in (r["rt"].get("ambiguous") or {}).items()},
        "known_names": (last["rt"].get("known_names") if last else None) or body.known_names, "pending_names": {},
        "focus_members": focus if 0 < len(focus) <= 10 else [], "confirm": None,
        "stakeholders": parts.stakeholders(results), "overview": False, "result_shape": "parts",
        "scope": (first["res"] or {}).get("scope") if first else None,
        "scope_drops": sum(len((r["res"] or {}).get("scope_drops") or []) for r in ran),
        "coverage": None, "cuts": [c for r in ran for c in ((r["res"] or {}).get("cuts") or [])],
        "parts": [{"question": r["part"]["question"], "query_type": (r["rt"] or {}).get("query_type"), "skipped": r["skipped"],
                   "no_material": bool(r["fixed"]), "sources": sum(1 for s in sources if s.get("part") == k)} for k, r in enumerate(results, 1)],
        "intent": {"parts": [p["question"] for p in pieces]},
        "member_list": listed,
        "asks": checks,
    }
    if all(r["fixed"] for r in ran) and ran and all((r["rt"] or {}).get("query_type") == "out_of_scope" for r in ran):
        fixed, msgs = ran[0]["fixed"], None   # every part outside what MAIA holds: the one refusal, not four
    else:
        fixed = None
        msgs = answer.messages(question, history, {"standalone_question": question}, mres, context)
    if trace is not None:
        trace.update(route={"parts": pieces, "routes": [r["rt"] for r in results]}, res={"parts": [r["res"] for r in results]}, context=context)
    log.info("req=%s q=%r parts=%d timings=%s", meta["request_id"], question[:200], len(pieces), {k: v for k, v in timings.items() if k != "parts"})
    return meta, fixed, msgs, t0


def service_error(e):
    """A plain message for a failure before the answer starts (OpenAI down or out of credit): never a bare 500."""
    log.exception("question failed before the answer")
    if "insufficient_quota" in str(e) or "credit" in str(e).lower():
        return "The AI service behind the chat is unavailable right now (account limit reached). The dashboard still works; please try the chat later."
    if isinstance(e, RoleUnavailable):
        return "MAIA's database doesn't hold the Commissioners yet. Choose MEPs under Who to ask about them."
    if isinstance(e, router.RouterUnavailable):
        return "The AI service didn't respond, so the question couldn't be read. Please retry in a moment."
    return f"The question could not be answered right now ({type(e).__name__}). Please retry in a moment."


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    """Non-streaming JSON (used by eval_questions.py and curl tests)."""
    rate_limit(request)
    trace = {} if os.environ.get("CHAT_RETURN_CONTEXT") == "1" else None
    try:
        meta, fixed, msgs, t0 = await prepare(body, trace)
    except Exception as e:   # noqa: BLE001
        raise HTTPException(503, service_error(e)) from None
    t1 = time.perf_counter()
    info = {}
    if fixed:
        text = fixed
    else:
        text = "".join([d async for d in answer.stream(STATE["store"], msgs, info)])
    cut_off = None if fixed else answer.cut_reason(info, text)
    text, used = answer.check_citations(text if fixed else answer.check_links(text, meta["sources"]), meta["sources"])
    meta["timings_ms"]["answer"] = round((time.perf_counter() - t1) * 1000)
    meta["timings_ms"]["total"] = round((time.perf_counter() - t0) * 1000)
    t2 = time.perf_counter()
    if fixed:
        verification = None
    else:
        text, verification = await verify.check_and_repair(text, msgs)   # check and correct exact flagged sentences before delivery
    meta["timings_ms"]["verify"] = round((time.perf_counter() - t2) * 1000)
    if not fixed:
        text = answer_numbers(text, meta.get("key_numbers"))
        if meta.get("member_list"):
            text = meta["member_list"] + "\n\n" + text
    out = {"answer": text, "answer_labeled": prompts.label_citations(text, meta["sources"]), "citations_used": used, **for_viewer(meta, request),
           "unverified_quotes": [] if fixed else quotes.unverified_quotes(text, verify.source_material(msgs)),
           "verification": verification, "cut_off": cut_off}
    if not fixed and out.get("stakeholders"):   # the MEPs the answer names first (answer.named_first), as the stream's done event
        out["stakeholders"] = answer.named_first(text, out["stakeholders"])
    out["memory"] = memory.build(body.question, {**meta, "stakeholders": out.get("stakeholders") or []}, text)   # (app/memory.py)
    if os.environ.get("CHAT_RETURN_CONTEXT") == "1":   # tests only (the eval's faithfulness judge): exactly what the answer model read
        out["context"] = "\n\n".join(m["content"] for m in msgs or [])
        out["population_trace"] = trace.get("population") if trace is not None else None
    return out


_LOG_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="usage-log")   # busy searches can't hold a log write up


def _question_record(request, body, meta, answer_text, outcome):
    meta = meta or {}
    rec = {"user": request.headers.get("x-auth-user") or "shared login", "question": body.question, "outcome": outcome,
           "understood": (meta.get("scope") or {}).get("understood") or meta.get("standalone_question"), "scope": meta.get("scope"),
           "query_type": meta.get("query_type"), "request_id": meta.get("request_id"), "answer": (answer_text or "")[:30000],
           "search_in": body.sources, "who": body.filters.role, "sources_shown": [s.get("member") for s in meta.get("stakeholders") or []][:200]}
    # what the answer was built from, for the Admin view: each source with where it came from, and the numbers behind it ([T])
    srcs, t = meta.get("sources") or [], meta.get("table") or meta.get("topic_stats") or {}
    rec["trace"] = {"origins": dict(collections.Counter(prompts.source_origin(s) for s in srcs)),
                    "sources": [{"n": s.get("n"), "kind": s.get("kind"), "id": s.get("id"), "member": s.get("name_en"),
                                 "from": prompts.source_origin(s)} for s in srcs][:300],
                    "table": {"description": t.get("description"), "totals": t.get("totals")} if t else None,
                    # a skill's steps as the user saw them, and how its plan was made (complex mode, the post deep dive; 17 Dec 2026)
                    "steps": meta.get("search_steps"), "plan": meta.get("plan_checks"), "reading": meta.get("reading"),
                    "post": (meta.get("post") or {}).get("ref"), "post_choices": [c.get("ref") for c in meta.get("post_choices") or []]}
    return rec


async def log_question(request, body, meta, answer_text, outcome):
    """Who asked what, and what they got (app/usage_store.py). Awaited before the reply ends, because Cloud Run may pause an instance
    once it has replied. A failure here is logged and never touches the answer."""
    rec = _question_record(request, body, meta, answer_text, outcome)
    try:
        await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(_LOG_POOL, usage_store.get().add, "questions", rec), timeout=5)
    except Exception as e:   # noqa: BLE001
        log.warning("question not logged: %s", type(e).__name__)


def log_question_now(request, body, meta, answer_text, outcome):
    """The same when the request is being cancelled (Stop, a closed tab): no await is possible there, so it goes to the log's own thread."""
    def write():
        try:
            usage_store.get().add("questions", _question_record(request, body, meta, answer_text, outcome))
        except Exception as e:   # noqa: BLE001
            log.warning("question not logged: %s", type(e).__name__)
    _LOG_POOL.submit(write)


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@app.post("/api/chat/stream")
async def chat_stream(body: ChatIn, request: Request):
    """Server-Sent Events: meta (sources first) -> delta* (answer text) -> done | error."""
    rate_limit(request)
    # the same first question on the same data: the answer already given (app/answer_cache.py), at once
    trace = {} if os.environ.get("CHAT_RETURN_CONTEXT") == "1" else None
    ckey = answer_cache.key(body, await asyncio.to_thread(answer_cache.data_version, STATE["store"])) if trace is None and answer_cache.cacheable(body) else None
    hit = answer_cache.get(ckey)
    if hit:
        async def replay():
            meta = {**hit["meta"], "request_id": uuid.uuid4().hex[:16], "cached": True}
            yield sse("meta", for_viewer(meta, request))
            # streamed as a fresh answer is, a few words at a time: all at once it looked pre-written (2 Dec 2026). ~70 words a second
            words = re.split(r"(\s+)", hit["text"])
            for i in range(0, len(words), 8):
                yield sse("delta", {"text": "".join(words[i:i + 8])})
                await asyncio.sleep(0.06)
            await log_question(request, body, meta, hit["text"], "answered (kept answer)")
            yield sse("done", {**hit["done"], "cached": True})
        return StreamingResponse(replay(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def events():
        roles.ROLE.set(body.filters.role)   # (prepare runs in a task of its own; the answer and its checks run here)
        # the search runs while the stream is already open: a question in parts can search for a minute, and a keep-alive every
        # 10 s keeps every proxy on the way from closing a silent connection (nginx: 90 s between reads)
        # each step of a plan, as it starts and finishes, goes out as a progress event (complex mode, skills/complex/skill.run_plan, 4 Dec 2026)
        updates = asyncio.Queue()
        task = asyncio.create_task(prepare(body, trace, updates.put_nowait))
        while True:
            getter = asyncio.ensure_future(updates.get())
            done, _ = await asyncio.wait({task, getter}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                yield sse("progress", getter.result())
                continue
            getter.cancel()
            if task in done:
                while not updates.empty():
                    yield sse("progress", updates.get_nowait())
                break
            yield ": searching\n\n"
        try:
            meta, fixed, msgs, t0 = task.result()
            if trace is not None:
                meta["population_trace"] = trace.get("population")
        except Exception as e:   # noqa: BLE001 - the panel shows it with a Retry button (same as a failure mid-answer)
            await log_question(request, body, None, "", "could not be answered")
            yield sse("error", {"message": service_error(e)})
            return
        yield sse("meta", for_viewer(meta, request))
        t1 = time.perf_counter()
        parts, info = [], {}
        logged = False
        shown_list = (meta["member_list"] + "\n\n") if meta.get("member_list") and not fixed else ""   # (member_list: shown first)
        try:
            if fixed:
                parts.append(fixed)
                yield sse("delta", {"text": fixed})
            else:
                if shown_list:
                    yield sse("delta", {"text": shown_list})
                async for d in answer.stream(STATE["store"], msgs, info):
                    if await request.is_disconnected():
                        log.info("client disconnected; stopping the answer")
                        return   # (logged below)
                    parts.append(d)
                    yield sse("delta", {"text": d})
            written = "".join(parts)
            cut_off = None if fixed else answer.cut_reason(info, written)
            if cut_off and not written.strip():
                logged = True
                await log_question(request, body, meta, "", "no text from the model")
                yield sse("error", {"message": cut_off})
                return
            linked = written if fixed else answer.check_links(written, meta["sources"])   # links only from the data (answer.check_links)
            if linked != written:
                yield sse("replace", {"text": shown_list + linked})
            written, used = answer.check_citations(linked, meta["sources"])
            t_answer = round((time.perf_counter() - t1) * 1000)
            verification = None
            if not fixed and config.VERIFY:
                yield sse("checking", {})   # the panel: "Checking each point against the sources…"
                checked, verification = await verify.check_and_repair(written, msgs)
                if checked != written:
                    written = checked
                    yield sse("replace", {"text": shown_list + written})
                if verification and verification["unsupported"]:
                    log.info("verify req=%s: %d unsupported", meta["request_id"], len(verification["unsupported"]))
            if not fixed:
                completed = answer_numbers(written, meta.get("key_numbers"))
                if completed != written:
                    written = completed
                    yield sse("replace", {"text": shown_list + written})
            written = shown_list + written   # (the list the panel already shows above the answer: logged, cached and remembered with it)
            unverified = [] if fixed else quotes.unverified_quotes(written, verify.source_material(msgs))
            outcome = ("asked which member" if meta.get("confirm") else "fixed reply" if fixed else "cut off" if cut_off
                       else "answered, source check not finished" if verification and verification.get("checked") is False else "answered")
            logged = True
            await log_question(request, body, meta, written, outcome)
            # the sources table, the MEPs the answer names first (answer.named_first): the panel replaces the meta event's order
            stake = meta.get("stakeholders") if fixed else answer.named_first(written, meta.get("stakeholders"))
            done = {"citations_used": used, "unverified_quotes": unverified, "verification": verification, "cut_off": cut_off,
                    "stakeholders": stake, "memory": memory.build(body.question, {**meta, "stakeholders": stake}, written),
                    "timings_ms": {**meta["timings_ms"], "answer": t_answer, "verify": (verification or {}).get("ms", 0),
                                   "total": round((time.perf_counter() - t0) * 1000)}}
            if outcome == "answered" and ckey:   # kept only when fully answered and checked (app/answer_cache.py)
                answer_cache.put(ckey, {"meta": meta, "text": written, "done": done})
            yield sse("done", done)
        except asyncio.CancelledError:
            raise
        except Exception as e:   # noqa: BLE001
            log.exception("answer stream failed")
            logged = True
            await log_question(request, body, meta, "".join(parts), f"failed: {type(e).__name__}")
            yield sse("error", {"message": f"The answer could not be completed ({type(e).__name__}). Please retry."})
        finally:
            if not logged:   # Stop or a closed tab: this request is being cancelled
                log_question_now(request, body, meta, "".join(parts), "stopped by the user")

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- "Missed something?" reports (app/usage_store.py)
class FeedbackIn(BaseModel):
    request_id: Optional[str] = Field(None, max_length=64)
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    answer: str = Field("", max_length=30000)
    understood: Optional[str] = Field(None, max_length=2000)     # the question as MAIA understood it
    scope: Optional[dict] = None                                   # the "Understood as" parts
    query_type: Optional[str] = Field(None, max_length=40)
    sources_shown: list[str] = Field([], max_length=200)          # the members in "Where this comes from"
    tags: list[Literal["missing", "not_asked", "wrong_fact", "wrong_scope", "other"]] = []
    comment: str = Field("", max_length=2000)


@app.post("/api/feedback")
async def feedback(body: FeedbackIn, request: Request):
    """A user reports that an answer missed something: saved with the question, the full answer, how it was understood and who
    sent it, so each report can become a test case."""
    rate_limit(request, bucket="fb:")
    if not body.tags and not body.comment.strip():
        raise HTTPException(422, "Tick what was missing or write a comment")
    rec = {**body.model_dump(), "user": request.headers.get("x-auth-user") or "shared login", "kind": "missed_something"}
    rid = await asyncio.to_thread(usage_store.get().add, "feedback", rec)
    log.info("feedback %s on req=%s tags=%s", rid, body.request_id, body.tags)
    return {"ok": True, "id": rid}


def require_admin(request: Request):
    if not is_admin(request):
        raise HTTPException(403, "Admins only")


def _csv_cell(value):
    """A CSV cell that opens safely in Excel: text from users starting with = + - @ would run as a formula."""
    text = ", ".join(str(x) for x in value) if isinstance(value, list) else "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r", "\n", "＝", "＋", "－", "＠") else text


def _with_reading(reports):
    """A report from a user arrives without how MAIA understood the question (their browser never had it): the question log has it, by request_id."""
    asked = {q.get("request_id"): q for q in usage_store.get().list("questions", 5000)}
    return [{**r, **{k: (asked.get(r.get("request_id")) or {}).get(k) or r.get(k) for k in ("understood", "scope", "query_type")}} for r in reports]


async def _admin_rows(request, kind, limit, format, cols, fill=None):
    require_admin(request)
    rows = await asyncio.to_thread(usage_store.get().list, kind, max(1, min(limit, 5000)))
    if fill:
        rows = await asyncio.to_thread(fill, rows)
    if format == "csv":
        import csv
        import io
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(cols)
        for r in rows:
            w.writerow([_csv_cell(r.get(c)) for c in cols])
        return Response("\ufeff" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=maia_{kind}.csv"})
    return {kind: rows}


@app.post("/api/admin/cache/clear")
async def admin_cache_clear(request: Request):
    """Empty the kept answers (app/answer_cache.py): every next question is computed again. A data update does this by itself."""
    require_admin(request)
    return {"cleared": answer_cache.clear()}


@app.get("/api/admin/questions")
async def admin_questions(request: Request, limit: int = 1000, format: Literal["json", "csv"] = "csv"):
    """What people ask: open this while logged in as an admin, it downloads a spreadsheet (newest first)."""
    return await _admin_rows(request, "questions", limit, format,
                             ["created_at", "user", "question", "outcome", "understood", "query_type", "answer", "sources_shown", "request_id"])


@app.get("/api/admin/feedback")
async def admin_feedback(request: Request, limit: int = 200, format: Literal["json", "csv"] = "json"):
    return await _admin_rows(request, "feedback", limit, format,
                             ["created_at", "user", "question", "understood", "tags", "comment", "answer", "query_type", "sources_shown", "request_id"], _with_reading)


@app.get("/api/filters")
async def filters(role: Literal["mep", "commissioner"] = "mep"):
    if role == roles.COMMISSIONER and not STATE.get("commissioners"):
        raise HTTPException(404, "the Commissioners are not loaded")
    store = store_for(role)
    return {
        "roles": [roles.MEP] + ([roles.COMMISSIONER] if STATE.get("commissioners") else []),
        "parties": store.enums["party"], "ep_groups": store.enums["ep_group"], "member_states": store.enums["member_state"],
        "tobacco_seats": store.enums["tobacco_seat"], "platforms": list(PLATFORM_NAMES.values()), "stances": CARD_STANCES,
        "members": [{"member_id": m["member_id"], "name_en": m["name_en"], "member_state": m["member_state_name"],
                     "ep_group": m["ep_group"], "party": m["party"],
                     "people_index": m["people_index"], "has_comments": bool(m["analysis_id"])} for m in store.members],
        "has_comments": store.has_comments,
    }


@app.get("/api/health")
async def health(request: Request):
    store = STATE.get("store")
    if not store:
        return JSONResponse({"ok": False}, status_code=503)
    try:   # the database answers (milliseconds): the check stays a real one without counting 12M rows (1 Dec 2026)
        store.q("SELECT 1")
    except Exception as e:   # noqa: BLE001
        return JSONResponse({"ok": False, "error": f"database: {type(e).__name__}"}, status_code=503)
    counts = store.counts()
    # enabled: whether the person asking may use MAIA, so the panel shows the MAIA tab only to them (config.MAIA_ROLES). Without
    # SESSION_SECRET (a local run with no login) everyone may
    secret = auth.settings().session_secret
    enabled = may_use_maia(auth.current_user(request)) if secret else True
    # roles: whom MAIA can be asked about; the panel shows its Who switch only when the Commissioners are among them
    return {"ok": True, "enabled": enabled, "roles": [roles.MEP] + ([roles.COMMISSIONER] if STATE.get("commissioners") else []), "question_log": STATE.get("usage"), "own_posts": STATE.get("own_posts"), "cards": counts.get(CARDS, 0), "comments": counts.get(COMMENTS, 0), "chat_model": bool(config.CHAT_MODEL),
            "build": {"cards_sha": (store.cols[CARDS].metadata or {}).get("source_sha", "")[:12],
                      "comments_sha": ((store.cols[COMMENTS].metadata or {}).get("source_sha", "") if store.has_comments else "")[:12]}}


@app.get("/api/merges/{record_id}")
async def merges(record_id: str):
    theirs = STATE.get("commissioners")
    store = theirs if theirs and record_id.split(":", 1)[0] in theirs.by_id else STATE["store"]
    if "comment_merges" not in store.tables:
        return {"merged": []}
    rows = store.q("SELECT merged_id, how, platform, post_url, comment_date, likes, text_en FROM comment_merges WHERE kept_id=? "
                   "ORDER BY likes DESC LIMIT 200", (record_id,))
    return {"merged": rows}


# local testing only: serve the dashboard from the same origin, so the real chat panel works on http://localhost:8000 without nginx.
# Never set in the container (there nginx serves the site and checks the login).
if os.environ.get("SERVE_SITE"):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=os.environ["SERVE_SITE"], html=True), name="site")
