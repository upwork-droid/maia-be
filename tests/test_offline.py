"""Offline test of the whole MAIA backend: no OpenAI calls, no credits, nothing deployed. KAI's tests/test_offline.py, ported to
the EU (KAI's own file: tests/kai_reference/, for reference only).

  cd maia-be && ../.venv/bin/python -m pytest tests/test_offline.py -q      (needs maia-db/local_db.sh start + the sample loaded)

It runs against the local 5-MEP sample in maia-db (maia-ingest --embed stub: repeatable fake vectors, so search ranking is random:
this tests the logic, not answer quality). The OpenAI calls (question embedding, router, answer, fact check, relevance check) are
replaced by stubs. Numbers are checked against the data itself (a direct count in maia-db, or the dashboard's people.json), never
written into the test, so the checks hold when the data changes. Checked, in KAI's families: the service (health, filters,
validation, admin-only diagnostics, the question log), routing and "Search in", fixed replies, SQL tables against direct counts,
names and who a question is about, the scope and its gate, the no-leak matrix (every path x every kind of who x every filter, and
what the answer model finally reads), the dashboard as ground truth, and the answer path (citations, streaming, retries, the fact
check). For answer quality, a run against OpenAI is needed (paid; ask first).
"""
import ast
import asyncio
import collections
import glob
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import tempfile

import psycopg
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the tests' own database (maia-db: bash local_db.sh test-db), never the real data: set here, whatever MAIA_DATABASE_URL says
URL = os.environ["MAIA_DATABASE_URL"] = os.environ.get("MAIA_TEST_DATABASE_URL", "postgresql://maia_read:local-read@localhost:5433/maia_test")
ADMIN = os.environ.get("MAIA_ADMIN_URL", "postgresql://postgres:maia-local@localhost:5433/maia_test")   # local only: test rows
SOURCE = os.path.expanduser(os.environ.get("MAIA_SOURCE", "~/Desktop/November 2026/EU_TPD_dashboard"))
TMP = tempfile.mkdtemp(prefix="maia-offline-")
os.environ.update({"CHAT_MODEL": "stub-model", "OPENAI_CHAT_MODEL": "stub-model", "RATE_LIMIT_PER_MIN": "1000",
                   "USAGE_DIR": os.path.join(TMP, "usage"), "MAIA_DATA": TMP})
os.environ.pop("SERVE_SITE", None)
try:
    psycopg.connect(URL, connect_timeout=2).close()
except psycopg.OperationalError:
    pytest.skip("the tests' database isn't there (maia-db: bash local_db.sh start && bash local_db.sh test-db)", allow_module_level=True)

from fastapi.testclient import TestClient   # noqa: E402

from app import answer, config, llm, main, parts, prompts, quotes, retriever as R, router, scope as S, store as ST, usage_store, verify  # noqa: E402

# the sample (maia-ingest --members): by the Parliament's number, so no name is written into the test
AALTOLA, ZALIMAS, ALLIONE, ANDERSON, BUGALHO = "256810", "256807", "256869", "197475", "257081"
ADMIN_H, USER_H = {"X-Auth-Roles": "eu-admin"}, {"X-Auth-Roles": "eu-user"}


def fake_vec(text):
    """maia-ingest's StubEmbedder: the same text gives the same vector, so a question that IS a stored text finds it."""
    rng = random.Random(hashlib.sha256(text.encode("utf-8")).digest())
    v = [rng.gauss(0, 1) for _ in range(1024)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


ROUTES = {}   # question -> what the stub router returns (as the real router would)
LAST = {}


async def stub_llm_route(question, history, store, note=None):
    out = {**router.empty_route(question), **ROUTES.get(question, {})}
    out.pop("member_ids", None)
    out["by"] = "stub"
    return out


PARTS = {}   # question -> the parts the stub splitter returns (none: the question is asked as one, as for every short question)


async def stub_split(question, history):
    return PARTS.get(question, [])


async def stub_embed(self, text):
    return fake_vec(text)


async def stub_stream(store, msgs, info=None):
    LAST["msgs"] = msgs
    for t in ("Stub answer ", "citing [1], ", "an invalid [99] ", "and [M1]."):
        yield t


async def stub_judge(question, keywords, items, rx, anchor=None):
    """The relevance check without the model: drops every candidate containing '?' (deterministic, to test the wiring)."""
    return {p["id"] for p in items if "?" not in p["text"]}, {"candidates": len(items), "failed_batches": []}


async def stub_verify(text, msgs):
    if os.environ.get("STUB_VERIFY_FAIL"):
        raise RuntimeError("check down")
    return {"checked": True, "unsupported": [], "ms": 1}


TEST_SETTINGS = {"CHAT_MODEL": "stub-model", "ROUTER_MODEL": "stub-model", "RATE_LIMIT_PER_MIN": 1000, "TOPIC_JUDGE": True}


@pytest.fixture(scope="module")
def c():
    saved = (router.llm_route, ST.Store.embed_query, answer.stream, R.judge_topic, verify.check, usage_store._store, parts.split)
    parts.split = stub_split
    saved_cfg = {k: getattr(config, k) for k in TEST_SETTINGS}
    router.llm_route, ST.Store.embed_query, answer.stream, R.judge_topic, verify.check = stub_llm_route, stub_embed, stub_stream, stub_judge, stub_verify
    usage_store._store = None
    for k, v in TEST_SETTINGS.items():   # set here: another test file may have loaded the settings before this file set the environment
        setattr(config, k, v)
    with TestClient(main.app, headers=ADMIN_H) as client:
        yield client
    router.llm_route, ST.Store.embed_query, answer.stream, R.judge_topic, verify.check, usage_store._store, parts.split = saved
    for k, v in saved_cfg.items():
        setattr(config, k, v)


@pytest.fixture(scope="module")
def st(c):
    return main.STATE["store"]


@pytest.fixture(scope="module")
def name(st):
    return {mid: st.by_id[mid]["name_en"] for mid in (AALTOLA, ZALIMAS, ALLIONE, ANDERSON, BUGALHO)}


FMT = {}   # {A} … in a question -> the member's name, from the data (a router naming someone the question doesn't is asked about)


def q(text):
    return text.format(**FMT) if "{" in text else text


@pytest.fixture(scope="module")
def ask(c, name):
    """POST /api/chat with the question's {A} … filled in. The routes are set here (they need the members' names)."""
    N = name
    FMT.update(A=N[AALTOLA], B=N[ALLIONE], C=N[ANDERSON], Z=N[ZALIMAS], U=N[BUGALHO])
    routes = {
        "How old is {A}?": {"query_type": "member_facts", "sql_mode": "member", "member_names": [N[AALTOLA]]},
        "Tell me about {B}": {"query_type": "overview", "member_names": [N[ALLIONE]]},
        "What do commenters criticise {C} for?": {"query_type": "public_opinion", "member_names": [N[ANDERSON]], "sentiment": ["critical"]},
        "Compare {A} and {C}": {"query_type": "compare", "member_names": [N[AALTOLA], N[ANDERSON]]},
        "Show me Facebook comments about {B}": {"query_type": "comment_examples", "member_names": [N[ALLIONE]], "platform": ["Facebook"]},
        "How many MEPs per member state?": {"query_type": "count_rank", "sql_mode": "table",
                                             "table": {"target": "members", "metric": "count", "group_by": "member_state"}},
        "How many MEPs have strong industry ties?": {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                                      "tobacco_seat": ["Industry ties · strong"],
                                                      "table": {"target": "members", "metric": "count"}},
        "How many MEPs met tobacco companies?": {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                                  "evidence_type": ["meeting tobacco company"],
                                                  "table": {"target": "members", "metric": "count"}},
        "top 3 with the most tobacco ties? just the names": {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                                             "explain_listed_members": False,
                                                             "table": {"target": "members", "metric": "list", "rank_by": "tie_score",
                                                                       "direction": "highest_first", "limit": 3}},
        "top 3 with the most tobacco ties?": {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                              "table": {"target": "members", "metric": "list", "rank_by": "tie_score",
                                                        "direction": "highest_first", "limit": 3}},
        "top 3 with the least tobacco ties": {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                              "table": {"target": "members", "metric": "list", "rank_by": "tie_score",
                                                        "direction": "lowest_first", "limit": 3}},
        "who posts most on Instagram and why?": {"query_type": "count_rank", "sql_mode": "table", "explain_listed_members": True,
                                                 "platform": ["Instagram"],
                                                 "table": {"target": "members", "metric": "list", "rank_by": "posts",
                                                           "direction": "highest_first", "limit": 3}},
        "How did MEPs vote?": {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                               "table": {"target": "votes", "metric": "count", "group_by": "position"}},
        "What do commenters say about John Smithers?": {"query_type": "out_of_scope", "member_names": ["John Smithers"]},
        "What do commenters say about Jon Smith?": {"query_type": "public_opinion", "member_names": ["Jon Smith"]},
        "What is the chair of the space committee criticised for?": {"query_type": "public_opinion",
                                                                      "posts": [{"title": None, "rank": "committee_chair", "area": "Space"}]},
        "Who is vice-chair of the women's rights committee?": {"query_type": "member_facts", "sql_mode": "member",
                                                                "committees": [{"name": "Women's Rights", "role": "vice-chair"}]},
        "What's the weather in Brussels?": {"query_type": "out_of_scope"},
        "Who do commenters criticise over smoking rules?": {"query_type": "topic_search", "sentiment": ["criticised"],
                                                            "about_tobacco": True, "suggested_sources": ["comment_cards", "comments"]},
        "Atlantis MEPs?": {"query_type": "topic_search", "member_state": ["Atlantis"]},
        "What do commenters criticise them for?": {"query_type": "public_opinion", "sentiment": ["critical"]},
        "What does {A} write on LinkedIn?": {"query_type": "overview", "member_names": [N[AALTOLA]], "platform": ["LinkedIn"],
                                           "own_words": True},
    }
    ROUTES.update({q(k): v for k, v in routes.items()})
    return lambda text, **kw: c.post("/api/chat", json={"question": q(text), **kw}).json()


def kinds(d):
    return collections.Counter(s["kind"] for s in d["sources"])


def who(d):
    return {s["member_id"] for s in d["sources"] if s.get("member_id")}


def people():
    p = json.load(open(os.path.join(SOURCE, "2_dashboard", "output", "people.json"), encoding="utf-8"))
    return p["people"] if isinstance(p, dict) else p


# ---------------------------------------------------------------- the service
def test_app_imports_only_app():
    """Only app/ is shipped in the container: an import of a module outside it breaks the deployed service."""
    outside = []
    for fp in glob.glob(os.path.join(HERE, "app", "*.py")):
        for node in ast.walk(ast.parse(open(fp).read())):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
            outside += [f"{os.path.basename(fp)}: {m}" for m in mods if m.split(".")[0] in ("maia_ingest", "migrate", "setup_users", "tests", "app")]
    assert not outside, outside


def test_health_and_filters(c, st):
    h = c.get("/api/health").json()
    # the counts are Postgres's estimates (instant; an exact count of 12M comments took 25 s per page load, 1 Dec 2026)
    near = lambda est, table: abs(est - st.q(f"SELECT count(*) AS n FROM {table}")[0]["n"]) <= 5   # noqa: E731  (the tables' rows)
    assert h["ok"] and near(h["cards"], "public.cards") and near(h["comments"], "public.comments") and h["comments"] > 0
    f = c.get("/api/filters").json()
    assert len(f["members"]) == len(st.members) and sum(m["has_comments"] for m in f["members"]) == sum(bool(m["analysis_id"]) for m in st.members)
    assert f["platforms"] == ["Facebook", "Instagram", "X", "YouTube", "LinkedIn", "TikTok"] and f["member_states"] and f["ep_groups"]


def test_validation(c):
    assert c.post("/api/chat", json={"question": ""}).status_code == 422
    assert c.post("/api/chat", json={"question": "x", "sources": ["web"]}).status_code == 422
    assert c.post("/api/chat", json={"question": "x", "filters": {"prefecture": ["Tokyo"]}}).status_code in (200, 422)   # KAI's filter: ignored or refused, never applied


def test_router_and_admin_diagnostics(c, ask):
    d = ask("How old is {A}?")
    assert d["router"] == "stub" and d["query_type"] == "member_facts"   # every question goes through the router
    viewer = c.post("/api/chat", json={"question": q("How old is {A}?")}, headers=USER_H).json()
    assert not any(k in viewer for k in main.AI_READING) and viewer["answer"] == d["answer"]
    assert viewer["sources"] == [{k: v for k, v in x.items() if k not in main.SOURCE_READING} for x in d["sources"]]
    assert d["sources"] and all("via" in x for x in d["sources"])   # admins see where each source came from


def test_feedback_and_question_log(c, ask):
    d = ask("Tell me about {B}")
    assert d.get("request_id")
    fb = {"question": q("Tell me about {B}"), "answer": "Only …", "tags": ["missing"], "comment": "too short", "request_id": d["request_id"]}
    r1 = c.post("/api/feedback", json=fb, headers={"X-Auth-User": "a@example.com"})
    r2 = c.post("/api/feedback", json={"question": "q"})
    r3 = c.get("/api/admin/feedback", headers=USER_H)
    r4 = c.get("/api/admin/feedback", headers=ADMIN_H)
    rows = r4.json().get("feedback") or []
    assert (r1.status_code, r2.status_code, r3.status_code, r4.status_code) == (200, 422, 403, 200)
    assert rows[0]["user"] == "a@example.com" and rows[0]["request_id"] == d["request_id"]
    n0 = len(usage_store.get().list("questions"))
    r = c.post("/api/chat/stream", json={"question": q("Tell me about {B}")}, headers={"X-Auth-User": "b@example.com"})
    log = usage_store.get().list("questions")
    assert r.status_code == 200 and len(log) == n0 + 1 and log[0]["user"] == "b@example.com" and log[0]["outcome"] == "answered"
    assert c.get("/api/admin/questions", headers=USER_H).status_code == 403
    a = c.get("/api/admin/questions", headers=ADMIN_H)
    assert a.status_code == 200 and "text/csv" in a.headers["content-type"] and "b@example.com" in a.text
    assert main._csv_cell("=HYPERLINK(1)") == "'=HYPERLINK(1)" and main._csv_cell("fine") == "fine"
    saved = usage_store.get().add
    usage_store.get().add = lambda *a, **k: (_ for _ in ()).throw(OSError("bucket down"))
    try:
        r = c.post("/api/chat/stream", json={"question": q("Tell me about {B}")})
    finally:
        usage_store.get().add = saved
    assert r.status_code == 200 and "event: done" in r.text and "bucket" not in r.text   # a log failure never touches the answer


# ---------------------------------------------------------------- routing, "Search in" and the fixed replies
def test_member_facts(ask):
    d = ask("How old is {A}?")
    assert kinds(d)["member"] == 1 and who(d) == {AALTOLA}
    d = ask("How old is {A}?", sources=["facts"])
    assert kinds(d)["member"] == 1


def test_search_in_is_a_hard_limit(ask):
    d = ask("How many MEPs have strong industry ties?", sources=["comments"])
    assert d["sources_used"] == ["comments"] and d["missing_sources"] == ["facts"] and not d["table"]
    assert set(kinds(d)) <= {"comment", "theme"}
    assert "Member cards" in LAST["msgs"][0]["content"]   # the answer is told it was limited, in the panel's words
    d = ask("What does {A} write on LinkedIn?", sources=["posts"])
    assert d["sources"] and all(s.get("branch") == "own_posts" for s in d["sources"] if s["kind"] == "card") and not kinds(d)["comment"]


def test_out_of_scope(ask, st):
    d = ask("What's the weather in Brussels?")
    assert d["answer"].startswith("I can only answer") and not d["sources"]
    probe = next(t for t in st.cols["comments"].get(where={"member_id": ALLIONE}, limit=200)["documents"]
                 if 40 < len(t) < 300 and not router.POINT_BACK.search(t) and not router.POINT_TO_LIST.search(t) and "?" not in t)
    ROUTES[probe] = {"query_type": "out_of_scope"}   # the router's guess on a topic that IS in the comments
    d = ask(probe)
    assert d["answer"].startswith("I can only answer") and not d["sources"]   # All sources: the refusal stands
    d = ask(probe, sources=["comments"])
    assert d["query_type"] == "topic_search" and kinds(d)["comment"]   # ticked Comments + a close comment: searched there
    d = ask("What's the weather in Brussels?", sources=["comments"])
    assert d["answer"].startswith("I found nothing in the selected sources") and not d["sources"]


def test_tobacco_topic_with_a_stance(ask):
    d = ask("Who do commenters criticise over smoking rules?")
    assert "tobacco" not in d["sources_used"] and not any(s.get("branch") == "public_record" for s in d["sources"])


def test_no_members_and_unknown_names(ask):
    d = ask("Atlantis MEPs?")
    assert d["answer"].startswith("There are no") and "Atlantis" in d["answer"] and "['" not in d["answer"]
    d = ask("What do commenters say about John Smithers?")
    assert d["answer"].startswith("I couldn't find a member called")
    d = ask("What do commenters say about Jon Smith?")
    assert d["answer"].startswith("I couldn't find a member called") and not d["sources"]
    d = ask("What is the chair of the space committee criticised for?")
    assert d["answer"].startswith("No member in the data matches") and not d["sources"]


# ---------------------------------------------------------------- tables against a direct count
def test_tables(ask, st):
    d = ask("How many MEPs per member state?")
    want = {r["k"]: r["n"] for r in st.q("SELECT member_state_name AS k, count(*) AS n FROM members GROUP BY 1")}
    assert {r["member_state"]: r["n"] for r in d["table"]["rows"]} == want
    d = ask("How many MEPs have strong industry ties?")
    assert d["table"]["totals"]["members"] == st.q("SELECT count(*) AS n FROM members WHERE tobacco_seat = 'Industry ties · strong'")[0]["n"]
    d = ask("How many MEPs met tobacco companies?")
    want = st.q("SELECT count(*) AS r, count(DISTINCT member_id) AS m FROM evidence WHERE evidence_type = 'Meeting: tobacco company'")[0]
    assert d["filters_used"]["evidence_types"] == ["Meeting: tobacco company"]   # not the trade associations' meetings
    assert d["table"]["totals"] == {"records": want["r"], "members": want["m"]}
    d = ask("How did MEPs vote?")   # the final votes, per file (27-28 Nov: all votes of all files were added together)
    final = " OR ".join("file LIKE ?" for _ in S.FINAL_VOTE_MARKS)
    want = {(r["f"], r["position"]): r["n"] for r in st.q(f"SELECT split_part(file, ' — ', 1) AS f, position, count(*) AS n FROM votes "
                                                          f"WHERE {final} GROUP BY 1, 2", [f"%{m}%" for m in S.FINAL_VOTE_MARKS])}
    files = {f for f, _ in want}
    got = {((r.get("vote_file") if len(files) > 1 else next(iter(files))), r["position"]): r["n"] for r in d["table"]["rows"]}
    assert got == want


def test_listed_members_evidence(ask):
    d = ask("top 3 with the most tobacco ties? just the names")
    assert d["table"]["rows"] and not any(x["kind"] == "card" for x in d["sources"])   # only the names: no evidence
    d = ask("top 3 with the most tobacco ties?")
    listed = {r["name_en"] for r in d["table"]["rows"]}
    with_ev = {x["name_en"] for x in d["sources"] if x["kind"] == "card" and x.get("branch") == "public_record"}
    have = {r["name_en"] for r in d["table"]["rows"] if (r.get("industry_evidence") or r.get("tie_score") or r.get("control_evidence"))}
    assert have <= with_ev <= listed   # not said + a short tobacco list: each listed member's own evidence, nobody else's
    d = ask("who posts most on Instagram and why?")
    assert not any(x.get("branch") == "public_record" and x.get("distance") is None for x in d["sources"])   # not a tobacco ranking


def test_least_ties_never_unknown(ask, st):
    d = ask("top 3 with the least tobacco ties")
    seats = [r["tobacco_seat"] for r in d["table"]["rows"]]
    assert seats and "Not searched, nothing on file" not in seats   # unknown is not "no ties"


def test_votes_refused_under_a_platform(ask):
    d = ask("How did MEPs vote?", filters={"platform": ["X"]})
    assert not d["table"] and answer.fixed_reply({}, {"table_refused": ["platform"], "query_type": "count_rank"}) is not None


# ---------------------------------------------------------------- names and who a question is about
def test_names(st, name):
    m = st.by_id[AALTOLA]
    given, surname = ST.name_parts(m["name_en"])
    for written in (m["name_en"], m["name_en"].lower(), surname.title(), f"{given} {surname[:-1].title()}"):   # incl. a misspelling
        found, unclear = st.resolve_map([written])
        assert found.get(written) == AALTOLA and not unclear, written
    assert ST.name_parts("Erika MUSTER FRAU") == ("Erika", "MUSTER FRAU")


def test_shared_surname_asks():
    """Two MEPs with one surname: the surname alone asks which one, the full name decides."""
    with psycopg.connect(ADMIN, autocommit=True) as conn:
        conn.execute("INSERT INTO members (mep_id, name, member_state) VALUES (899001, 'Testa AALTOLA', 'FI')")
    try:
        s = ST.Store()
        found, unclear = s.resolve_map(["Aaltola"])
        assert not found and set(unclear["Aaltola"]) == {AALTOLA, "899001"}
        found, _ = s.resolve_map(["Testa Aaltola"])
        assert found["Testa Aaltola"] == "899001"
    finally:
        with psycopg.connect(ADMIN, autocommit=True) as conn:
            conn.execute("DELETE FROM members WHERE mep_id = 899001")


def test_a_name_written_shorter_than_the_data():
    """A surname of several words written with the first name and one or some of its words, and a two-word first name by its
    first: that member, not "which member?" with one candidate (16 Dec 2026: "Jaume Asens" for a member with a two-word surname).
    When the short form fits two members, it still asks."""
    made_up = [(899011, "Erika MUSTERA FRAULEIN", "ES"), (899012, "Pedro DE LA BEISPIELO VERA", "ES"),
               (899013, "Juana Maria EJEMPLARIA", "ES"), (899014, "Tomas BEISPIELO", "ES"), (899015, "Tomas BEISPIELO RUIZA", "ES")]
    with psycopg.connect(ADMIN, autocommit=True) as conn:
        for mep, name, ms in made_up:
            conn.execute("INSERT INTO members (mep_id, name, member_state) VALUES (%s, %s, %s)", (mep, name, ms))
    try:
        s = ST.Store()
        for written, mep in (("Erika Mustera", "899011"), ("Erika Fraulein", "899011"), ("Pedro de la Beispielo", "899012"),
                             ("Pedro Beispielo", "899012"), ("Juana Ejemplaria", "899013"), ("Tomas Beispielo Ruiza", "899015")):
            found, unclear = s.resolve_map([written])
            assert found.get(written) == mep and not unclear, (written, found, unclear)
        found, unclear = s.resolve_map(["Tomas Beispielo"])   # the full name of one, the short form of the other
        assert not found and set(unclear["Tomas Beispielo"]) == {"899014", "899015"}
    finally:
        with psycopg.connect(ADMIN, autocommit=True) as conn:
            conn.execute("DELETE FROM members WHERE mep_id BETWEEN 899011 AND 899015")


def test_committee_lookup(ask, st):
    d = ask("Who is vice-chair of the women's rights committee?")
    want = {r["member_id"] for r in st.q("SELECT member_id FROM committees WHERE committee ILIKE '%women%' AND role = 'vice-chair'")}
    assert {s["member_id"] for s in d["sources"] if s["kind"] == "member"} == want and who(d) <= want


def test_ticked_member_and_written_name(ask):
    d = ask("What do commenters criticise {C} for?", filters={"member_id": [ALLIONE]})
    assert not who(d) and d["confirm"] and ALLIONE in {o["id"] for o in d["confirm"]["options"]}   # both: ask, search nothing
    d = ask("What do commenters criticise them for?", filters={"member_id": [ALLIONE]})
    assert who(d) == {ALLIONE}   # the ticked member decides when the question names nobody else


def test_focus_and_lists(ask, name):
    d = ask("What do commenters criticise them for?", focus_members=[ANDERSON])
    assert d.get("confirm") and "Is this still about" in d["confirm"]["question"]   # unsure: ask, answer nothing yet
    d = ask("What do commenters criticise them for?", focus_members=[ANDERSON], focus_choice="stay")
    assert who(d) == {ANDERSON}
    listed = f"Answer.\n[Listed under this answer, in order: 1. {name[ZALIMAS]}; 2. {name[BUGALHO]}]"
    ROUTES["which of these are criticised?"] = {"query_type": "public_opinion", "sentiment": ["critical"], "listed_ref": {"which": "all", "positions": []}}
    d = ask("which of these are criticised?", history=[{"role": "user", "content": "q"}, {"role": "assistant", "content": listed}])
    assert set(d["filters_used"]["member_ids"]) == {ZALIMAS, BUGALHO}
    ROUTES["and the second one?"] = {"query_type": "public_opinion", "listed_ref": {"which": "positions", "positions": [2]}}
    d = ask("and the second one?", history=[{"role": "user", "content": "q"}, {"role": "assistant", "content": listed}])
    assert d["filters_used"]["member_ids"] == [BUGALHO]


def test_question_in_parts(ask, name, st):
    """A long question in parts (app/parts.py): each part routed and searched, a part on an earlier one's result ("of those")
    gets that result's list as history, one context with a PART block each, the sources of all parts, one answer."""
    q = "For our board: how many MEPs have strong industry ties? And of those, what do commenters criticise them for?"
    first, second = "How many MEPs have strong industry ties?", "Of those MEPs, what do commenters criticise them for?"
    PARTS[q] = [{"question": first, "uses_previous": False}, {"question": second, "uses_previous": True}]
    ROUTES[second] = {"query_type": "public_opinion", "sentiment": ["critical"], "listed_ref": {"which": "all", "positions": []}}
    seen = {}
    real = router.route

    async def spy(question, history, *a, **k):
        seen[question] = history
        return await real(question, history, *a, **k)
    router.route = spy
    try:
        d = ask(q)
    finally:
        router.route = real
    assert d["query_type"] == "parts" and [p["question"] for p in d["parts"]] == [first, second]
    assert parts.LISTED in (seen[second][-1]["content"] if seen.get(second) else ""), "the second part did not get the first one's list"
    strong = {m["member_id"] for m in st.members if m["tobacco_seat"] == "Industry ties · strong"}
    assert set(d["filters_used"].get("member_ids") or []) <= strong or not d["filters_used"].get("member_ids")
    ctx = LAST["msgs"][-1]["content"]
    assert "=== PART 1: " + first in ctx and "=== PART 2: " + second in ctx
    assert all(str(s["n"]).split(".")[0] in ("1", "2") for s in d["sources"])
    old = parts.START_BY_S
    parts.START_BY_S = -1   # no time left: every part says it wasn't searched, and the answer still comes
    try:
        d = ask(q)
    finally:
        parts.START_BY_S = old
    assert all(p["skipped"] for p in d["parts"]) and "Not searched" in LAST["msgs"][-1]["content"]
    assert not parts.should_split("How many MEPs have strong industry ties?")   # a short question is never split


def an_ask(text, material, capability, **kw):
    """One ask as the router's AI writes it (router.schema: asks)."""
    return {"text": text, "material": material, "capability": capability, "group_by": None, "refers_to_list": "none",
            "uses_previous": False, "answerable": True, "why": None, **kw}


def test_table_group_followups_keep_the_selected_country(ask, st, monkeypatch):
    """The router gets the country counts, then its chosen country scopes votes and the next EP-group breakdown (no model call)."""
    from app import memory
    monkeypatch.setenv("CHAT_RETURN_CONTEXT", "1")
    from eval_questions import checks, part_population_checks

    first = "Which member state has the most MEPs with strong industry ties?"
    second = "How did MEPs from that member state vote?"
    third = "Which EP group do most of them belong to?"
    whole = "For a briefing: " + " ".join((first, second, third))
    category = "Industry ties · strong"
    country = st.q("SELECT member_state_name FROM members WHERE tobacco_seat = ? GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 1",
                   [category])[0]["member_state_name"]
    expected = {r["member_id"] for r in st.q("SELECT member_id FROM members WHERE member_state_name = ? AND tobacco_seat = ?",
                                           [country, category])}
    pieces = [{"question": first, "uses_previous": False}, {"question": second, "uses_previous": True},
              {"question": third, "uses_previous": True,
               "asks": [an_ask(third, "facts", "members_table", group_by="ep_group", uses_previous=True)]}]
    monkeypatch.setitem(PARTS, whole, pieces)
    monkeypatch.setitem(ROUTES, first, {"query_type": "count_rank", "sql_mode": "table", "tobacco_seat": [category],
                                      "table": {"target": "members", "metric": "count", "group_by": "member_state"}})
    monkeypatch.setitem(ROUTES, second, {"query_type": "count_rank", "sql_mode": "table", "member_state": [country], "tobacco_seat": [],
                                       "population_ref": "part:1:row:1",
                                       "table": {"target": "votes", "metric": "count", "group_by": "position"}})
    monkeypatch.setitem(ROUTES, third, {"query_type": "count_rank", "sql_mode": "table",
                                      "population_ref": "part:2", "platform": ["LinkedIn"], "point_type": ["own_posts"],
                                      "material_request": {"platform": [], "point_type": [], "suggested_sources": ["facts"]},
                                      "listed_ref": {"which": "all", "positions": []},
                                      "table": {"target": "members", "metric": "count", "group_by": "ep_group"}})
    real_run, real_route = parts.run, router.route
    results, histories = [], {}

    async def run(*a, **kw):
        found = await real_run(*a, **kw)
        results.extend(found)
        return found

    async def route(question, history, *a, **kw):
        histories[question] = history
        return await real_route(question, history, *a, **kw)

    monkeypatch.setattr(parts, "run", run)
    monkeypatch.setattr(router, "route", route)
    response = ask(whole)
    assert response["query_type"] == "parts"
    earlier = memory.parse(histories[second][-1]["content"])
    assert earlier["about"]["filters"]["tobacco_seat"] == [category]
    table = earlier["table"]
    assert {r["member_state"]: r["n"] for r in table["rows"]} == {
        r["member_state_name"]: r["n"] for r in st.q("SELECT member_state_name, count(*) AS n FROM members WHERE tobacco_seat = ? GROUP BY 1", [category])}
    assert all(set(r["res"]["scope_obj"].ids) == expected for r in results[1:])
    assert {r["ep_group"]: r["n"] for r in results[-1]["res"]["table"]["rows"]} == {
        r["ep_group"]: r["n"] for r in st.q("SELECT ep_group, count(*) AS n FROM members WHERE member_state_name = ? AND tobacco_seat = ? GROUP BY 1",
                                           [country, category])}
    trace = response["population_trace"]
    assert trace["parts"][1]["router"]["reading"]["member_state"] == [country]
    assert trace["parts"][1]["router"]["reading"]["tobacco_seat"] == []
    assert set(trace["parts"][1]["search"]["member_ids"]) == expected
    assert trace["parts"][-1]["search"]["filters"]["platform"] == []
    assert trace["parts"][-1]["search"]["filters"]["point_type"] == []
    who_sql = ("SELECT member_id FROM members WHERE tobacco_seat = 'Industry ties · strong' AND member_state_name = "
               "(SELECT member_state_name FROM members WHERE tobacco_seat = 'Industry ties · strong' "
               "GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 1)")
    expectations = {"part_members_sql": {"2": who_sql, "3": who_sql},
                    "part_tables_sql": {"3": f"SELECT ep_group, count(*) AS n FROM members WHERE member_id IN ({who_sql}) GROUP BY 1"}}
    assert all(c["ok"] for c in part_population_checks(expectations, response, st))
    broadened = json.loads(json.dumps(response))
    broadened["population_trace"]["parts"][1]["search"]["member_ids"] = [m["member_id"] for m in st.members]
    assert not all(c["ok"] for c in part_population_checks(expectations, broadened, st))
    missing_table = json.loads(json.dumps(response))
    missing_table["population_trace"]["parts"][-1]["search"]["table"] = None
    assert not all(c["ok"] for c in part_population_checks(expectations, missing_table, st))
    assert not all(c["ok"] for c in part_population_checks(expectations, {}, st))
    retrieval_expectations = {**expectations, "covers": {"a written summary": ["this text was never generated"]}}
    measured = checks({"expect": retrieval_expectations}, response, st, with_answer=False)
    assert all(c["ok"] for c in measured)
    assert not any(c["check"].startswith("every ask addressed") for c in measured)
    monkeypatch.delenv("CHAT_RETURN_CONTEXT")
    assert "population_trace" not in ask(whole)


def test_population_matches_use_the_vote_table_predicate(st):
    from app import populations

    final = " OR ".join("file LIKE ?" for _ in S.FINAL_VOTE_MARKS)
    files = st.q(f"SELECT file FROM votes WHERE {final} GROUP BY file "
                 "HAVING bool_or(position = 'against') AND bool_or(position <> 'against') ORDER BY file LIMIT 1",
                 [f"%{mark}%" for mark in S.FINAL_VOTE_MARKS])
    assert files, "the fixture needs a final vote with both against and other positions"
    file = files[0]["file"]
    route = {**router.empty_route("Which of these voted against?"), "query_type": "count_rank", "sql_mode": "table",
             "table": {"target": "votes", "metric": "count", "group_by": "position", "vote_files": [file.split(" — ", 1)[0]],
                       "vote_part": "final", "vote_position": "against"}}
    scope = S.build_scope(st, route, {}, ["facts"])
    table = R.run_table(st, route["table"], scope.f)
    result = {"part": {"question": "Which of these voted against?"}, "rt": route,
              "res": {"scope_obj": scope, "filters_used": scope.f, "table": table}}
    options = {c["ref"]: c for c in populations.options(result, st, 1)}
    expected = {r["member_id"] for r in st.q("SELECT DISTINCT member_id FROM votes WHERE file = ? AND position = 'against'", [file])}
    assert set(options["part:1:matches"]["ids"]) == expected
    assert set(options["part:1:row:1"]["ids"]) == expected
    assert expected != set(options["part:1:scope"]["ids"])


def test_member_table_populations_keep_evidence_eligibility(st):
    from app import populations

    named = [m["member_id"] for m in st.members]
    route = {**router.empty_route("Which groups have members with strong evidence?"), "member_ids": named,
             "strength": ["strong"], "query_type": "count_rank", "sql_mode": "table",
             "table": {"target": "members", "metric": "count", "group_by": "ep_group"}}
    scope = S.build_scope(st, route, {}, ["facts"])
    assert set(scope.ids) == set(named)   # named members retain identity; the table applies the evidence restriction
    table = R.run_table(st, route["table"], scope.f)
    assert not table["not_applied"]
    result = {"part": {"question": "Which groups have members with strong evidence?"}, "rt": route,
              "res": {"scope_obj": scope, "filters_used": scope.f, "table": table}}
    options = {c["ref"]: c for c in populations.options(result, st, 1)}
    expected = {r["member_id"] for r in st.q("SELECT DISTINCT member_id FROM evidence WHERE strength = 'strong'")}
    assert set(options["part:1:matches"]["ids"]) == expected
    represented = set().union(*(set(c["ids"]) for key, c in options.items() if ":row:" in key and not key.endswith(":group")))
    assert represented == expected
    assert expected != set(named)


def test_two_asks_become_parts(ask, st):
    """Two asks with different material (the second on the first's MEPs) are searched one by one, the parts made from the asks:
    no split call (phase 4). Read as one search, one kind of answer left the other ask with nothing (c-q03)."""
    q = "How many MEPs have strong industry ties, and what do their commenters criticise them for?"
    first, second = "How many MEPs have strong industry ties?", "What do commenters criticise those MEPs for?"
    ROUTES[q] = {**ROUTES[first], "asks": [an_ask(first, "facts", "members_table"),
                                           an_ask(second, "comments", "material_search", uses_previous=True)]}
    ROUTES[second] = {"query_type": "public_opinion", "sentiment": ["critical"], "listed_ref": {"which": "all", "positions": []}}
    seen, split_called = {}, []
    real, real_split = router.route, parts.split

    async def spy(question, history, *a, **k):
        seen[question] = history
        return await real(question, history, *a, **k)

    async def no_split(question, history):
        split_called.append(question)
        return []
    router.route, parts.split = spy, no_split
    try:
        d = ask(q)
    finally:
        router.route, parts.split = real, real_split
    assert not split_called and not parts.should_split(q)
    assert d["query_type"] == "parts" and [p["question"] for p in d["parts"]] == [first, second]
    assert parts.LISTED in (seen[second][-1]["content"] if seen.get(second) else ""), "the second ask did not get the first one's list"
    assert [a["text"] for a in d["asks"]] == [first, second] and d["asks"][0]["covered"]
    ctx = LAST["msgs"][-1]["content"]
    assert "=== PART 1: " + first in ctx and "=== PART 2: " + second in ctx
    # one ask, or two of the same material with nothing carried over: one search, as before
    ROUTES[q] = {**ROUTES[first], "asks": [an_ask(first, "facts", "members_table"), an_ask("How many MEPs are there?", "facts", "members_table")]}
    assert ask(q)["query_type"] == "count_rank"
    # the parts split the material, never who: the members the whole question was read to be about are every part's (unless a part
    # builds on an earlier one), whatever its own text says ("which of them should we approach first?" in five parts: one took
    # every Italian MEP instead of the listed ones, s-x05, 2 Dec 2026)
    rt = {"member_ids": [AALTOLA], "listed_ref": {"which": "all", "positions": []}, "asks": [an_ask("What is on file about them?", "evidence", "material_search"),
                                           an_ask("What do commenters say about them?", "comments", "material_search")]}
    assert [p["member_ids"] for p in main.ask_pieces(rt)] == [[AALTOLA], [AALTOLA]]
    rt["asks"][1] = an_ask("What do their commenters say?", "comments", "material_search", uses_previous=True)
    assert [p["member_ids"] for p in main.ask_pieces(rt)] == [[AALTOLA], []]
    # a group the question describes in words is not pinned: each piece reads its own description (c-brief-02, 2 Dec 2026)
    described = {"member_ids": [AALTOLA], "asks": [an_ask("Which Italian MEPs have strong ties?", "facts", "members_table", who_from="question"),
                                                  an_ask("What do commenters say about Italian MEPs with strong ties?", "comments", "material_search")]}
    assert [p["member_ids"] for p in main.ask_pieces(described)] == [[], []]
    # every ask is a part, however many (no cap: c-long-01 lost its 7th ask, 3 Dec 2026); one written from the findings is the
    # answer's, never a part, and counts as covered; a table built on the previous one is merged only when it filters it (one
    # table), never when it groups the result its own way ("which member states are they from?" was dropped: c-brief-04)
    tied = an_ask("How many EPP MEPs have industry ties?", "facts", "members_table")
    states = an_ask("Which member states are those MEPs from?", "facts", "members_table", group_by="member_state", uses_previous=True)
    narrowed = an_ask("How many of those are women?", "facts", "members_table", uses_previous=True)
    line = an_ask("Give me one closing line on all of this.", "facts", "write", uses_previous=True)
    more = [an_ask(f"What do commenters say about tobacco, made-up ask {i}?", "comments", "material_search") for i in range(7)]
    got = [p["question"] for p in main.ask_pieces({"member_ids": [], "asks": [tied, states, narrowed] + more + [line]})]
    assert got == [tied["text"], states["text"]] + [a["text"] for a in more]
    assert main.covered(line, {"passages": [], "comments": [], "members": [], "table": None})
    # one rule for every re-read piece (a part, the completeness gate's retry, a split): who stays the whole question's
    assert main.keep_who({"query_type": "topic_search", "member_ids": [], "listed_ref": None}, [AALTOLA])["member_ids"] == [AALTOLA]
    assert main.keep_who({"query_type": "out_of_scope", "member_ids": []}, [AALTOLA])["member_ids"] == []   # a refusal stays one
    assert main.keep_who({"query_type": "topic_search", "member_ids": ["x"]}, [])["member_ids"] == ["x"]   # nothing settled: its own
    # a count narrowed by a fact over the first ask's table is that table's filter: one search ("of the MEPs who voted against,
    # how many have strong ties?" searched in two parts lost half of each, router_cases votes, 1 Dec 2026)
    ROUTES[q] = {**ROUTES[first], "asks": [an_ask("Which MEPs voted against the recast?", "votes", "votes_table"),
                                           an_ask("How many of those have strong ties?", "facts", "members_table", uses_previous=True)]}
    assert ask(q)["query_type"] == "count_rank"


def test_completeness_gate_says_what_it_could_not_cover(ask, name, st, monkeypatch):
    """Every answerable ask gets material of its kind, or it is searched alone once; still nothing: a LIMIT line names it. An ask
    the data can't answer: a LIMIT line with why (phase 4; CLAUDE.md 4: no silent half-answers)."""
    monkeypatch.setenv("CHAT_RETURN_CONTEXT", "1")
    # a platform the data holds own posts on, none of them this member's, and one with theirs (from the data: the sample grows
    # platforms, as Instagram and TikTok did in December 2026)
    con = psycopg.connect(URL)
    mine = {r[0] for r in con.execute("SELECT DISTINCT platform FROM api.platform_posts_search WHERE member_id = %s", [int(AALTOLA)])}
    others = sorted({r[0] for r in con.execute("SELECT DISTINCT platform FROM api.platform_posts_search")} - mine)
    if not others:
        pytest.skip("the member has own posts on every platform in the sample")
    none, has = others[0], sorted(mine)[0]
    q = "How old is {A}, what do they post on " + none + ", and are their commenters polite?"
    posts = ("What does {A} post on " + none + "?").format(**FMT)
    ROUTES[q.format(**FMT)] = {**ROUTES[q_("How old is {A}?")], "platform": [none],   # (their posts elsewhere would count as own posts)
                                "asks": [an_ask(q_("How old is {A}?"), "facts", "member_facts"),
                                         an_ask(posts, "own_posts", "material_search"),
                                         an_ask("Are their commenters polite?", "comments", "material_search", answerable=False,
                                                why="the politeness of comments is not measured")]}
    ROUTES[posts] = {"query_type": "overview", "member_names": [name[AALTOLA]], "platform": [none], "own_words": True, "point_type": ["own_posts"]}
    seen = []
    real = router.route

    async def spy(question, history, *a, **k):
        seen.append(question)
        return await real(question, history, *a, **k)
    router.route = spy
    try:
        d = ask(q)
    finally:
        router.route = real
    # (the first two asks have different material: searched as parts; the second finds no post of theirs)
    ctx = LAST["msgs"][-1]["content"]
    assert posts in seen
    assert f'nothing was found for this part of the question: "{posts}"' in ctx
    assert "MAIA can't answer this part of the question: \"Are their commenters polite?\" (the politeness of comments is not measured)" in ctx
    assert [(a["answerable"], a["covered"]) for a in d["asks"]] == [(True, True), (True, False), (False, False)]
    # one search with an ask it doesn't cover (asked again after a "which member?" reply: never split): searched alone once
    # (its own route), still nothing: the LIMIT line, in the one answer
    seen.clear()
    router.route = spy
    try:
        d = ask(q, pending_names={"x": [AALTOLA]})
    finally:
        router.route = real
    assert d["query_type"] != "parts" and posts in seen
    assert any(p["question"] == posts and p["router"] and p["retrieval"]
               for p in d["population_trace"]["retry_attempts"])
    ctx = LAST["msgs"][-1]["content"]
    assert f'LIMIT: nothing was found for this part of the question: "{posts}"' in ctx and "LIMIT: MAIA can't answer" in ctx
    # searched alone, the ask finds its material: the answer is in parts, the first search and the ask's own
    theirs = ("What does {A} post on " + has + "?").format(**FMT)
    ROUTES[theirs] = {**ROUTES[posts], "platform": [has]}
    ROUTES[q.format(**FMT)]["asks"][1] = an_ask(theirs, "own_posts", "material_search")
    d = ask(q, pending_names={"x": [AALTOLA]})
    assert d["query_type"] == "parts" and [p["question"] for p in d["parts"]][1] == theirs
    assert len(d["population_trace"]["parts"]) == len(d["parts"])
    assert all(p["router"] and p["retrieval"] for p in d["population_trace"]["parts"])
    assert [(a["text"], a["covered"]) for a in d["asks"] if a["answerable"]] == [(q_("How old is {A}?"), True), (theirs, True)]


def q_(text):
    return text.format(**FMT)


def topic_counts_sql(material, group, words, where="TRUE", params=()):
    """The expected topic count, straight from the tests' database: per group, the rows whose tsv matches any of the words (and their
    -s / -es forms: the word search's rule), all the rows, and the share."""
    terms = " | ".join(f"{w}{end}" for w in words for end in ("", "s", "es"))
    rel, alias = ("api.comment_text", "c") if material == "comments" else ("api.platform_posts_search", "p")
    col = {"ep_group": "m.ep_group", "member_state": "m.member_state_name", "party": "m.party", "member": "m.name_en", "platform": f"{alias}.platform"}[group]
    sql = (f"SELECT {col} AS g, COUNT(*) FILTER (WHERE {alias}.tsv @@ to_tsquery('english', %s)) AS hits, COUNT(*) AS n FROM {rel} {alias} "
           f"JOIN api.members m ON m.member_id = {alias}.member_id::text WHERE {where} GROUP BY 1")
    with psycopg.connect(URL) as conn:
        return {g: (hits, n) for g, hits, n in conn.execute(sql, [terms, *params]).fetchall()}


def test_a_topic_count_lists_every_group_unless_a_number_is_asked(st):
    """Every member (or group) a topic count finds is in its table; a number asked for ("the top 2") keeps that many (16 Dec 2026:
    73 found, 50 shown). The expected rows come from SQL."""
    words = ["tax", "vote"]
    want = {g for g, (hits, _) in topic_counts_sql("comments", "member", words).items() if hits}
    assert len(want) >= 3
    t = R.topic_mentions_table(st, {"target": "topic_mentions", "material": "comments", "group_by": "member", "keywords": words,
                                    "limit": None}, {})
    assert {r["member"] for r in t["rows"] if r["mentions"]} == want and not t["partial"] and t["shown"] == t["total_rows"]
    top = R.topic_mentions_table(st, {"target": "topic_mentions", "material": "comments", "group_by": "member", "keywords": words,
                                      "limit": 2}, {})
    assert len(top["rows"]) == 2 and top["partial"] and top["rows"] == t["rows"][:2]


def test_all_comments_under_each_filter_are_a_direct_count(st):
    """A topic count's "all their comments" come from the totals per day (maia-db 029), not from the comments one by one: the same
    number under every filter a comment has, the period's first and last day included, and with none."""
    with psycopg.connect(URL) as conn:
        first, last = conn.execute("SELECT to_char(to_timestamp(min(comment_ts)) AT TIME ZONE 'UTC', 'YYYY-MM-DD'), to_char(to_timestamp("
                                   "max(comment_ts)) AT TIME ZONE 'UTC', 'YYYY-MM-DD') FROM api.comment_text").fetchone()
        middle = conn.execute("SELECT to_char(to_timestamp(percentile_disc(0.5) WITHIN GROUP (ORDER BY comment_ts)) AT TIME ZONE 'UTC', "
                              "'YYYY-MM-DD') FROM api.comment_text").fetchone()[0]
        platform = conn.execute("SELECT platform FROM api.comment_text GROUP BY 1 ORDER BY count(*) DESC LIMIT 1").fetchone()[0]
    day = "to_char(to_timestamp(c.comment_ts) AT TIME ZONE 'UTC', 'YYYY-MM-DD')"
    for f, where, params in (({}, "true", []),
                             ({"platform": [platform]}, "c.platform = %s", [platform]),
                             ({"sentiment": ["criticised"]}, "c.sentiment IN ('criticised', 'mixed')", []),
                             ({"date_from": middle}, f"{day} >= %s", [middle]),
                             ({"date_to": middle}, f"{day} <= %s", [middle]),
                             ({"date_from": first, "date_to": last}, f"{day} BETWEEN %s AND %s", [first, last]),
                             ({"platform": [platform], "sentiment": ["praised"], "date_from": middle},
                              f"c.platform = %s AND c.sentiment IN ('praised', 'mixed') AND {day} >= %s", [platform, middle])):
        for by in ("member", "platform"):
            t = R.topic_mentions_table(st, {"target": "topic_mentions", "material": "comments", "group_by": by, "keywords": ["tax"], "limit": None}, f)
            want = {g: n for g, (_, n) in topic_counts_sql("comments", by, ["tax"], where, params).items()}
            assert want and {r[by]: r["all_comments"] for r in t["rows"]} == want and not t["not_applied"], (f, by)


def test_topic_counts_equal_a_direct_count(ask, st):
    """A topic count's numbers (retriever.topic_mentions_table) are the database's own: per group, mentions, all rows and share,
    under the question's filters (the expected numbers come from SQL, never from the code under test)."""
    words = ["tax", "vote"]
    q = "Which EP group's commenters talk most about taxes and votes?"
    ROUTES[q] = {"query_type": "topic_search", "topic_keywords": words,
                 "asks": [an_ask(q, "comments", "topic_counts", group_by="ep_group")]}
    d = ask(q)
    t = d["table"]
    assert t["target"] == "topic_mentions" and d["asks"][0]["covered"]
    want = topic_counts_sql("comments", "ep_group", words)
    got = {r["ep_group"]: (r["mentions"], r["all_comments"]) for r in t["rows"]}
    assert got == want and any(h for h, _ in want.values())
    shares = [r["share_pct"] for r in t["rows"]]
    assert shares == sorted(shares, reverse=True)
    assert all(r["share_pct"] == round(100 * r["mentions"] / r["all_comments"], 2) for r in t["rows"])
    # own posts by platform, one EP group, a period: the same count with those filters
    group = st.by_id[AALTOLA]["ep_group"]
    q2 = "On which platform do the group's MEPs post most about taxes and votes since 2025?"
    ROUTES[q2] = {"query_type": "count_rank", "topic_keywords": words, "ep_group": [group], "date_from": "2025-01-01",
                  "asks": [an_ask(q2, "own_posts", "topic_counts", group_by="platform")]}
    d2 = ask(q2)
    t = d2["table"]
    want = topic_counts_sql("own_posts", "platform", words, "m.ep_group = %s AND p.date >= %s", [group, "2025-01-01"])
    assert {r["platform"]: (r["mentions"], r["all_own_posts"]) for r in t["rows"]} == want and want
    assert "own posts containing any of: tax, vote" in t["description"]
    # the count comes with what was written: their own posts on the topic as examples (a count alone had no post, 1 Dec 2026)
    if any(h for h, _ in want.values()):
        assert any(x["kind"] == "card" and x.get("branch") == "own_posts" for x in d2["sources"]), [x["kind"] for x in d2["sources"]]
    # a count per member is ordered by mentions (by share, a member with one post that names the topic came first at 100%)
    q3 = "Which MEPs post most about taxes and votes?"
    ROUTES[q3] = {"query_type": "count_rank", "topic_keywords": words, "asks": [an_ask(q3, "own_posts", "topic_counts", group_by="member")]}
    mentions = [r["mentions"] for r in ask(q3)["table"]["rows"]]
    assert mentions == sorted(mentions, reverse=True)


# ---------------------------------------------------------------- the scope and its gate
def test_merge_filters():
    route = {**router.empty_route("q"), "platform": ["X"], "sentiment": ["criticised"], "member_state": ["Germany"]}
    f = S.merge_filters({"platform": ["Facebook"]}, route)
    assert f["platform"] == ["Facebook"] and f["sentiment"] == ["criticised"] and f["member_state"] == ["Germany"]   # a tick wins
    f = S.merge_filters({}, route, ignore=["platform", "member_state"])
    assert f["platform"] == [] and f["member_state"] == [] and f["sentiment"] == ["criticised"]   # ✕ removes the question's part


def test_gate(st):
    sc = S.build_scope(st, {**router.empty_route("q"), "member_ids": [AALTOLA], "platform": ["LinkedIn"]}, {}, R.ALL_SOURCES)
    inside = {"kind": "comment", "id": "a", "md": {"member_id": AALTOLA, "platform": "LinkedIn", "sentiment": "praised"}}
    other = {"kind": "comment", "id": "b", "md": {"member_id": ANDERSON, "platform": "LinkedIn", "sentiment": "praised"}}
    plat = {"kind": "comment", "id": "c", "md": {"member_id": AALTOLA, "platform": "X", "sentiment": "praised"}}
    res = {"passages": [], "comments": [inside, other, plat], "members": [], "table": None}
    drops = S.enforce(sc, res, st)
    assert res["comments"] == [inside] and {d["id"] for d in drops} == {"b", "c"}
    table = {"rows": [{"name_en": st.by_id[AALTOLA]["name_en"]}, {"name_en": st.by_id[ANDERSON]["name_en"]}], "not_applied": []}
    res = {"passages": [], "comments": [], "members": [], "table": table}
    S.enforce(sc, res, st)
    assert res["table"] is None   # one row outside the scope removes the whole table: totals and rows are one unit


def test_describe(st):
    sc = S.build_scope(st, router.empty_route("q"), {}, R.ALL_SOURCES)
    assert S.describe(sc, st, "q")["parts"][0]["value"] == "all members"
    sc = S.build_scope(st, {**router.empty_route("q"), "ep_group": [st.by_id[AALTOLA]["ep_group"]]}, {"platform": ["X"]}, R.ALL_SOURCES)
    parts = {p["key"]: p for p in S.describe(sc, st, "q")["parts"]}
    assert parts["platform"]["from"] == "your filter" and parts["ep_group"]["from"] == "from the question"


def test_rules_are_complete():
    assert all(set(v) == set(S.KINDS) for v in S.RULES.values()) and not S.NOT_APPLICABLE
    assert set(S.merge_filters({}, router.empty_route("q"))) == set(S.FILTER_PART)   # a new filter needs a rule
    assert {v for v in S.FILTER_PART.values() if v} <= set(S.RULES)


def test_stance_words():
    assert S.comment_sentiments(["criticised"]) == ["criticised", "mixed"] and S.comment_sentiments(["praised"]) == ["praised", "mixed"]
    assert S.comment_sentiments(["mixed"]) == ["mixed"] and S.comment_sentiments([]) == []


# ---------------------------------------------------------------- the no-leak matrix (every path x every who x every filter)
PATHS = {"_text_topic": {"query_type": "topic_search", "topic_keywords": ["tobacco", "Ukraine"]},
         "_text_tobacco": {"query_type": "tobacco_position"}, "_text_sql_only": {"query_type": "member_facts"},
         "_text_opinion": {"query_type": "public_opinion"}, "_text_examples": {"query_type": "comment_examples"},
         "_text_compare": {"query_type": "compare"}, "_text_member_overview": {"query_type": "overview"},
         "_text_change": {"query_type": "change_over_time", "change": {"measures": ["sentiment"], "a_from": None, "a_to": None, "b_from": None, "b_to": None}},
         "_text_default": {"query_type": "topic_search"}}
FACTS_PATHS = {"_facts_table": {"query_type": "count_rank", "table": {"target": "evidence", "metric": "list", "group_by": None, "limit": 20}},
               "_facts_described_group": {"query_type": "tobacco_position", "explain_listed_members": True, "tobacco_seat": ["Industry ties · strong"]},
               "_facts_named_group": {"query_type": "overview", "about_tobacco": True},
               "_facts_change": {"query_type": "change_over_time", "change": {"measures": ["sentiment", "activity"], "a_from": None,
                                                                              "a_to": None, "b_from": None, "b_to": None}}}
WHO = {"nobody": [], "one": [ANDERSON], "two": [ANDERSON, AALTOLA], "many": [ANDERSON, AALTOLA, ALLIONE, ZALIMAS, BUGALHO]}
FILTERS = {"Critical": ({"sentiment": ["criticised"]}, None), "Praised": ({"sentiment": ["praised"]}, None),
           "Mixed": ({"sentiment": ["mixed"]}, None), "Facebook": ({"platform": ["Facebook"]}, None),
           "LinkedIn": ({"platform": ["LinkedIn"]}, None), "Facebook + Critical": ({"platform": ["Facebook"], "sentiment": ["criticised"]}, None),
           "Industry evidence": ({"tobacco_side": ["industry-aligned"]}, None), "Strong evidence": ({"strength": ["strong"]}, None),
           "2026 H1": ({"date_from": "2026-01-01", "date_to": "2026-06-30"}, None), "Comments": ({}, ["comments"]),
           "Member cards": ({}, ["tobacco", "comment_cards", "facts"]), "Posts": ({}, ["posts"]), "All": ({}, "auto"),
           "Party": ({"party": ["Alternative für Deutschland"]}, None), "EP group": ({"ep_group": ["European People's Party (EPP)"]}, None),
           "Member state": ({"member_state": ["Germany"]}, None), "Gender": ({"gender": ["Female"]}, None),
           "Tobacco group": ({"tobacco_seat": ["Industry ties · strong"]}, None), "Searched": ({"tobacco_searched": True}, None),
           "Point: criticised": ({"point_type": ["criticised"]}, None), "Point: evidence": ({"point_type": ["evidence"]}, None),
           "Point: own posts": ({"point_type": ["own_posts"]}, None),
           "Evidence type": ({"evidence_types": ["Meeting: tobacco company"]}, None)}
ROUTE_ONLY = ("evidence_types", "gender", "point_type")   # filters the router sets; the panel has no control for them
WHO_COLS = {"party": "party", "ep_group": "ep_group", "member_state": "member_state_name", "gender": "gender", "tobacco_seat": "tobacco_seat"}


def leaks(st, res, uf, sources):
    """An independent reading of the rules (not Scope.allows), on what really came out."""
    out = []
    want = set(uf.get("sentiment") or [])
    want |= {"mixed"} if want else set()
    lo, hi = uf.get("date_from"), uf.get("date_to")
    import datetime as dt
    ts = lambda d, e=False: int(dt.datetime.fromisoformat(d + ("T23:59:59" if e else "T00:00:00")).replace(tzinfo=dt.timezone.utc).timestamp())   # noqa: E731
    for p in (res["passages"] or []) + (res["comments"] or []):
        md, com = p["md"], p["kind"] == "comment"
        src = md.get("source")
        if sources != "auto" and ((com and "comments" not in sources) or (src == "commenters" and "comment_cards" not in sources)
                                  or (src == "public_record" and not {"tobacco", "facts"} & set(sources))
                                  or (src == "own_posts" and "posts" not in sources)):
            out.append(f"source: {p['id']}")
        if want and src == "own_posts":
            out.append(f"own post under a stance: {p['id']}")
        if want and (com or src == "commenters") and md.get("point_type") != "overview" and md.get("sentiment") and md["sentiment"] not in want:
            out.append(f"stance {md.get('sentiment')}: {p['id']}")
        if uf.get("platform") and (com or src in ("commenters", "own_posts")) and md.get("point_type") != "overview":
            if md.get("platform") and md["platform"] not in uf["platform"]:
                out.append(f"platform {md['platform']}: {p['id']}")
        if lo and com and md.get("comment_ts") and not ts(lo) <= md["comment_ts"] <= ts(hi, True):
            out.append(f"date: {p['id']}")
        if lo and src in ("public_record",) and S.in_period(md.get("date"), lo, hi) is not True:
            out.append(f"date {md.get('date')}: {p['id']}")
        if lo and src == "own_posts" and (md.get("category") != "post" or not lo <= (md.get("date") or "") <= hi):
            out.append(f"own post outside the period: {p['id']}")
        for key in ("tobacco_side", "strength", "evidence_types"):
            col = "evidence_type" if key == "evidence_types" else key
            if uf.get(key) and (src != "public_record" or md.get(col) not in uf[key]):
                out.append(f"{key} {md.get(col)}: {p['id']}")
        points = set(uf.get("point_type") or [])
        if points & {"evidence", "plenary"} and (src != "public_record" or md.get("point_type") not in points):
            out.append(f"point type {md.get('point_type')}: {p['id']}")
        if points == {"own_posts"} and src != "own_posts":
            out.append(f"not an own post under 'own posts': {p['id']}")
        if points - {"evidence", "plenary"} and src == "public_record":
            out.append(f"evidence under a comment-card point type: {p['id']}")
    if sources != "auto" and "facts" not in sources and res["members"]:
        out.append("member records without Member facts")
    conds = [(f"{WHO_COLS[k]} IN ({','.join('?' * len(uf[k]))})", uf[k]) for k in WHO_COLS if uf.get(k)]
    if uf.get("tobacco_searched") is not None:
        conds.append(("tobacco_searched = ?", [uf["tobacco_searched"]]))
    if conds:
        rows = st.q("SELECT member_id, name_en FROM members WHERE " + " AND ".join(c for c, _ in conds), [x for _, v in conds for x in v])
        ok, names = {r["member_id"] for r in rows}, {r["name_en"] for r in rows}
        out += [f"member outside the filter: {p['id']}" for p in (res["passages"] or []) + (res["comments"] or []) if p["md"].get("member_id") not in ok]
        out += [f"member record outside the filter: {m['id']}" for m in res["members"] if m["id"] not in ok]
        out += [f"table row outside the filter: {r.get('name_en')}" for r in (res.get("table") or {}).get("rows") or []
                if (r.get("name_en") or r.get("member")) and (r.get("name_en") or r.get("member")) not in names]
    return out


def matrix(st):
    for pname, pf in {**PATHS, **FACTS_PATHS}.items():
        for wname, wids in WHO.items():
            if (pname == "_facts_named_group" and len(wids) <= 3) or (pname == "_facts_described_group" and wids) \
                    or (pname == "_text_member_overview" and not wids):
                continue
            for fname, (uf, srcs) in FILTERS.items():
                route = {**router.empty_route("q"), "standalone_question": "tobacco", "member_ids": list(wids), **pf,
                         **{k: uf[k] for k in ROUTE_ONLY if k in uf}}
                yield f"{pname} / {wname} / {fname}", route, {k: v for k, v in uf.items() if k not in ROUTE_ONLY}, uf, srcs or "auto"


def test_no_leak(c, st):
    ran, bad = set(), []
    real_text, real_facts = list(R.TEXT), list(R.FACTS)

    def spy(fn):
        if asyncio.iscoroutinefunction(fn):
            async def w(*a, **k):
                ran.add(fn.__name__)
                return await fn(*a, **k)
        else:
            def w(*a, **k):
                ran.add(fn.__name__)
                return fn(*a, **k)
        w.__name__ = fn.__name__
        return w
    R.TEXT[:] = [(fits, spy(fn)) for fits, fn in real_text]
    R.FACTS[:] = [(fits, spy(fn)) for fits, fn in real_facts]
    try:
        for label, route, user, uf, srcs in matrix(st):
            try:
                res = asyncio.run(R.retrieve(st, route, user, srcs))
                found = leaks(st, res, uf, srcs) + [f"gate drop: {x['via']}: {x['why']}" for x in res["scope_drops"]]
            except Exception as e:   # noqa: BLE001
                found = [f"crash {type(e).__name__}: {e}"]
            bad += [f"{label}: {x}" for x in found[:2]]
    finally:
        R.TEXT[:], R.FACTS[:] = real_text, real_facts
    assert not bad, (len(bad), bad[:8])
    every = {fn.__name__ for _, fn in real_text} | {fn.__name__ for _, fn in real_facts}
    assert every <= set(PATHS) | set(FACTS_PATHS) and every <= ran, (every - set(PATHS) - set(FACTS_PATHS), every - ran)   # a new path can't skip this
    tried = {k for uf, _ in FILTERS.values() for k in uf} | {"member_ids"}
    assert set(S.FILTER_PART) <= tried, set(S.FILTER_PART) - tried   # nor a new filter


# what the answer model finally reads: the text build_context hands it, written out by hand here (not app/scope.py's rules)
RX = {"overview": r"^Comment analysis overview:", "counts": r"^\s+\w+: [\d,]+ comments analysed", "evidence": r"^Tobacco (evidence|plenary):",
      "summary": r"^Tobacco \(dashboard category\):", "social": r"^Social media \(the whole period\):", "votes": r"^Votes on tobacco files \(",
      "theme_stats": r"\(comment theme · .*\d+ comments"}
FORBIDDEN = {"sentiment": ["overview", "counts", "evidence", "summary", "social", "votes"],
             "platform": ["overview", "evidence", "summary", "votes"],
             "date_from": ["overview", "counts", "summary", "social", "theme_stats"],
             "tobacco_side": ["overview", "counts", "summary", "social", "votes"], "strength": ["overview", "counts", "summary", "social", "votes"],
             "evidence_types": ["overview", "counts", "summary", "social", "votes"]}


def test_a_part_hands_on_the_members_it_is_about(st):
    """The list a later part's "those" points to is the group the earlier part searched, not only who it found material for: the
    committee part of a brief on 14 MEPs got the 9 with Facebook posts found (c-brief-02, 3 Dec 2026). A table of members stays
    its own list (a top 5 is those 5); everyone, or a group above LIST_GROUP_MAX, stays who was found."""
    group = [m["member_id"] for m in st.members[:6]]
    names = {mid: st.by_id[mid]["name_en"] for mid in group}
    found = [{"member": names[group[3]]}, {"member": names[group[1]]}]
    scope = lambda ids: type("Scope", (), {"ids": ids})()   # noqa: E731
    listed = parts._members_about({"stakeholders": found, "scope_obj": scope(set(group))}, st)
    assert listed[:2] == [names[group[3]], names[group[1]]] and sorted(listed) == sorted(names.values())
    party_table = {"stakeholders": [], "table": {"rows": [{"party": "Partito Inventato", "n": 6}]}, "scope_obj": scope(set(group))}
    assert sorted(parts._members_about(party_table, st)) == sorted(names.values())
    top = {"stakeholders": found, "table": {"rows": [{"name_en": f["member"]} for f in found]}, "scope_obj": scope(set(group))}
    assert parts._members_about(top, st) == [f["member"] for f in found]
    assert parts._members_about({"stakeholders": found, "scope_obj": scope(None)}, st) == [f["member"] for f in found]
    big = set(group) | {f"made-up-{i}" for i in range(parts.LIST_GROUP_MAX)}   # (the test data holds only a few members)
    assert parts._members_about({"stakeholders": found, "scope_obj": scope(big)}, st) == [f["member"] for f in found]


def test_no_leak_in_parts(c, st):
    """A question in parts (app/parts.py) under every filter of the matrix: each part is its own route and search, so each
    part's material is checked with the same independent reading (leaks) and the gate drops nothing. The parts are of different
    kinds (a topic, members' opinion, a table) so the paths a long question takes are all crossed with the filters."""
    q = "For the board: what do commenters say about Ukraine? And what are the members criticised for? And how many have strong ties?"
    pieces = [{"question": "What do commenters say about Ukraine?", "uses_previous": False},
              {"question": "What are the members criticised for?", "uses_previous": False},
              {"question": "How many MEPs have strong industry ties?", "uses_previous": False}]
    ROUTES[pieces[0]["question"]] = PATHS["_text_topic"]
    ROUTES[pieces[1]["question"]] = PATHS["_text_opinion"]
    PARTS[q] = pieces
    bad = []
    sendable = set(main.Filters.model_fields) | {"member_ids"}   # what the panel can send (no gender control: the router sets it)
    for fname, (uf, srcs) in FILTERS.items():
        if set(uf) - sendable:
            continue
        body = main.ChatIn(question=q, sources=srcs or "auto", filters={("member_id" if k == "member_ids" else k): v for k, v in uf.items()})
        trace = {}
        meta, fixed, _m, _t = c.portal.call(main.prepare, body, trace)
        assert meta.get("query_type") == "parts", fname
        for k, res in enumerate(trace["res"]["parts"], 1):
            if res is None:
                continue
            found = leaks(st, res, uf, srcs or "auto") + [f"gate drop: {x["via"]}: {x["why"]}" for x in res.get("scope_drops") or []]
            bad += [f"{fname} / part {k}: {x}" for x in found[:2]]
    assert not bad, (len(bad), bad[:8])


def test_final_text(c, st):
    bad, cells = [], 0
    for label, route, user, uf, srcs in matrix(st):
        res = asyncio.run(R.retrieve(st, route, user, srcs))
        text, _ = prompts.build_context(res, {})
        cells += 1
        forbidden = {n for k, names in FORBIDDEN.items() if uf.get(k) for n in names}
        bad += [f"{label}: reads {n}" for n in sorted(forbidden) if re.search(RX[n], text, re.M)]
        if uf.get("platform"):
            for line in re.findall(r"^Social media \(the whole period\): (.*)$", text, re.M):
                bad += [f"{label}: {pl} figures" for pl in ("Facebook", "Instagram", "X", "YouTube", "LinkedIn", "TikTok")
                        if pl not in uf["platform"] and re.search(rf"(?:^|; ){pl} ", line)]
    assert cells > 300 and not bad, (len(bad), bad[:6])


# tables: a filter is applied (the totals equal a count made here) or the table is refused; a number never ignores a ticked filter
TABLE_APPLIES = {"members": {"tobacco_side", "strength"}, "themes": {"sentiment", "platform"}, "member_platforms": {"platform"},
                 "evidence": {"tobacco_side", "strength", "date_from"}, "votes": {"date_from", "tobacco_side", "strength"}}
# (votes take the evidence filters since 2 Dec 2026 as members do: the votes of the MEPs with such evidence, scope.table_sql)
TF = {"Critical": {"sentiment": ["criticised"]}, "Facebook": {"platform": ["Facebook"]}, "2024": {"date_from": "2024-01-01", "date_to": "2024-12-31"},
      "Control": {"tobacco_side": ["tobacco-control"]}, "Strong": {"strength": ["strong"]}}


def truth(st, target, uf):
    in_p = lambda d: S.in_period(d, uf.get("date_from"), uf.get("date_to")) is True   # noqa: E731
    ok = lambda r, k, col=None: not uf.get(k) or r[col or k] in uf[k]   # noqa: E731
    if target == "evidence":
        return len([r for r in st.q("SELECT * FROM evidence WHERE point_type = 'evidence'")
                    if ok(r, "tobacco_side") and ok(r, "strength") and (not uf.get("date_from") or in_p(r["date"]))])
    if target == "votes":
        has = None if not (uf.get("tobacco_side") or uf.get("strength")) else {
            r["member_id"] for r in st.q("SELECT member_id, tobacco_side, strength FROM evidence WHERE point_type = 'evidence'")
            if ok(r, "tobacco_side") and ok(r, "strength")}
        return len([r for r in st.q("SELECT member_id, date FROM votes")
                    if (has is None or r["member_id"] in has) and (not uf.get("date_from") or in_p(r["date"]))])
    if target == "themes":
        return len([r for r in st.q("SELECT sentiment, platform FROM themes") if ok(r, "sentiment") and ok(r, "platform")])
    if target == "member_platforms":
        return len([r for r in st.q("SELECT platform FROM member_platforms") if ok(r, "platform")])
    if target == "members":
        rows = st.q("SELECT member_id, tobacco_side, strength FROM evidence WHERE point_type = 'evidence'")
        return len({r["member_id"] for r in rows if ok(r, "tobacco_side") and ok(r, "strength")})


def test_tables_apply_or_refuse(c, st):
    noun = {"evidence": "records", "themes": "themes", "members": "members", "member_platforms": "rows", "votes": "votes"}
    bad = []
    for tg, can in TABLE_APPLIES.items():
        for fn, uf in TF.items():
            res = asyncio.run(R.retrieve(st, {**router.empty_route("q"), "standalone_question": "how many", "query_type": "count_rank",
                                              "table": {"target": tg, "metric": "count", "group_by": None, "limit": 20}}, dict(uf), "auto"))
            t = res["table"]
            if set(uf) - {"date_to"} <= can:
                got, want = (t or {}).get("totals", {}).get(noun[tg]), truth(st, tg, uf)
                if want == 0 and t is None and res.get("no_members") and answer.fixed_reply({}, res):
                    continue   # nobody matches: "No MEPs match …" instead of a table of zeros
                if got != want:
                    bad.append(f"{tg} + {fn}: {got}, a direct count gives {want}")
            elif t is not None:
                bad.append(f"{tg} + {fn}: gave a table that can't honour the filter")
            elif not answer.fixed_reply({}, res):
                bad.append(f"{tg} + {fn}: no table and no explanation")
    assert not bad, bad[:8]


# ---------------------------------------------------------------- the dashboard is the ground truth
def test_dashboard_truth(st):
    ppl = {str(p["mep"]): p for p in people() if p.get("mep")}
    spec = importlib.util.spec_from_file_location("efc", os.path.join(SOURCE, "2_dashboard", "export_for_chroma.py"))
    efc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(efc)
    for m in st.q("SELECT * FROM members"):
        p = ppl[m["member_id"]]
        assert m["tobacco_seat"] == efc.SEAT[efc.seat(p)], m["name_en"]                       # the dashboard's category
        assert (m["tobacco_evidence_items"] or 0) == len(p.get("tb") or []), m["name_en"]      # its evidence items
        assert bool(m["tobacco_searched"]) == bool(p.get("srch")), m["name_en"]
        if p.get("cc"):
            assert m["comments_total"] == p["cc"]["n"], m["name_en"]                           # its comment total
            mp = {r["platform"]: r["platform_comments"] for r in st.q("SELECT platform, platform_comments FROM member_platforms WHERE member_id = ?", [m["member_id"]])}
            assert mp == {x["k"]: x["c"] for x in p["cc"].get("pl") or [] if x.get("c")}, m["name_en"]
    every = people()
    assert R.INST["members"] == len(every) and R.INST["analysed_members"] == sum(1 for p in every if p.get("cc"))
    assert R.INST["searched_members"] == sum(1 for p in every if p.get("srch"))
    assert set(R.INST["searched_countries"]) == {p["ms"] for p in every if p.get("srch")}


# ---------------------------------------------------------------- the answer path
def test_citations_and_stream(c, ask):
    d = ask("Tell me about {B}")
    assert "[99]" not in d["answer"] and d["citations_used"] == ["1", "M1"]
    with c.stream("POST", "/api/chat/stream", json={"question": q("Tell me about {B}")}) as r:
        events = [line.split(": ", 1)[1] for line in r.iter_lines() if line.startswith("event: ")]
    assert events[0] == "meta" and events[-1] == "done" and events.count("delta") == 4 and events[-2] == "checking"


def test_streaming_population_trace_bypasses_cached_answers(c, ask, monkeypatch):
    from app import answer_cache

    monkeypatch.setenv("CHAT_RETURN_CONTEXT", "1")
    monkeypatch.setattr(answer_cache, "ON", True)
    def no_cache_key(*a, **kw):
        raise AssertionError("diagnostic requests must compute a fresh population trace")
    monkeypatch.setattr(answer_cache, "key", no_cache_key)
    with c.stream("POST", "/api/chat/stream", json={"question": q("How old is {A}?")}) as response:
        lines = list(response.iter_lines())
    meta = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
    assert meta["population_trace"]["router"]["reading"]
    assert meta["population_trace"]["search"]["scope_available"]


def test_a_kept_answer_is_the_same_question_on_the_same_data(c, ask, monkeypatch):
    """app/answer_cache.py: the same first question on the same data comes back kept (no search, no model call); a follow-up never;
    a new data version (a delta load adds an ingest run) computes it again."""
    from app import answer_cache
    monkeypatch.setattr(answer_cache, "ON", True)
    version = {"v": "run-1"}
    monkeypatch.setattr(answer_cache, "data_version", lambda store: version["v"])
    answer_cache.clear()

    def events(body):
        with c.stream("POST", "/api/chat/stream", json=body) as r:
            lines = list(r.iter_lines())
        names = [x.split(": ", 1)[1] for x in lines if x.startswith("event: ")]
        done = json.loads(next(x for x, n in zip([y for y in lines if y.startswith("data: ")], names) if n == "done")[6:]) if "done" in names else {}
        return names, done
    body = {"question": q("Tell me about {B}")}
    first, d1 = events(body)
    assert "checking" in first and not d1.get("cached")
    again, d2 = events({**body, "question": "  " + body["question"].upper() + " "})   # case and spaces don't matter
    assert again[0] == "meta" and again[-1] == "done" and set(again[1:-1]) == {"delta"} and d2.get("cached") is True   # streamed in pieces
    follow, d3 = events({**body, "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})
    assert not d3.get("cached")
    version["v"] = "run-2"   # the data changed
    _, d4 = events(body)
    assert not d4.get("cached")
    answer_cache.clear()


def test_no_posts_on_a_platform_is_said_as_a_fact(st):
    """Own posts asked on a platform where the data holds none of the member's: said as a fact with what it does hold, never "not
    proof that nothing exists" ("what about his IG?", 2 Dec 2026). Expected from the tests' database."""
    import psycopg as pg
    held = {p for (p,) in pg.connect(URL).execute("SELECT DISTINCT platform FROM api.platform_posts_search WHERE member_id::text = %s", [AALTOLA]).fetchall()}
    absent = next(p for p in ("TikTok", "YouTube", "Instagram", "X", "LinkedIn", "Facebook") if p not in held)
    route = {**router.empty_route("q"), "query_type": "overview", "member_ids": [AALTOLA], "platform": [absent], "point_type": ["own_posts"]}
    res = asyncio.run(R.retrieve(st, route, {}, R.ALL_SOURCES))
    assert f"The data holds no {absent} posts by {st.by_id[AALTOLA]['name_en']}" in (res.get("coverage_note") or "")
    assert "not proof" not in (res.get("coverage_note") or "")


def test_votes_of_members_with_an_evidence_kind(st):
    """"Do MEPs who meet tobacco companies vote against tobacco taxes?": the votes table of the members with that evidence, the
    same predicate as a members table (scope.table_sql; c-shape-03, 2 Dec 2026). Expected from the tests' database."""
    import psycopg as pg
    conn = pg.connect(URL)
    kind = conn.execute("SELECT evidence_type FROM api.evidence GROUP BY 1 ORDER BY count(DISTINCT member_id) DESC, 1 LIMIT 1").fetchone()[0]
    want = dict(conn.execute("SELECT v.position, count(*) FROM api.votes v WHERE v.member_id IN (SELECT member_id FROM api.evidence "
                             "WHERE evidence_type = %s) GROUP BY 1", [kind]).fetchall())
    f = S.merge_filters({}, {**router.empty_route("q"), "evidence_types": [kind]})
    t = R.run_table(st, {"target": "votes", "metric": "count", "group_by": "position"}, f)
    assert not t.get("refused") and not t.get("not_applied"), t.get("description")
    got = collections.Counter()
    for r in t["rows"]:   # (one row per vote file and position: summed over the files)
        got[r["position"]] += r["n"]
    assert dict(got) == want and want


def test_relevance_verdicts_are_kept(monkeypatch):
    """retriever.judge_topic keeps its verdicts per topic, item and text: the same topic again makes no model call and gives the same
    result; a changed text is judged again; a failed batch keeps its items but no verdict (2 Dec 2026)."""
    REAL = REAL_JUDGE
    calls = []

    async def fake(messages, schema, name=None, **kw):
        calls.append(name)
        n = messages[-1]["content"].count("\n[")
        return {"keep": list(range(0, n + 1, 2))}   # every other item is on the topic
    monkeypatch.setattr(llm, "complete_json", fake)
    monkeypatch.setattr(R, "_VERDICTS", collections.OrderedDict())
    items = [{"id": f"c{i}", "kind": "comment", "text": f"comment {i} about vaping", "md": {"platform": "X", "text_original": ""}} for i in range(6)]
    rx = re.compile("vaping")
    kept1, info1 = asyncio.run(REAL("q", ["vaping"], items, rx))
    n1 = len(calls)
    kept2, info2 = asyncio.run(REAL("another wording, same topic", ["Vaping"], items, rx))
    assert n1 > 0 and len(calls) == n1 and kept2 == kept1 and info2["known"] == len(items)
    changed = [{**items[0], "text": "comment 0, edited"}] + items[1:]
    asyncio.run(REAL("q", ["vaping"], changed, rx))
    assert len(calls) == n1 + 1   # only the changed one judged again

    async def down(*a, **k):
        raise RuntimeError("model down")
    monkeypatch.setattr(llm, "complete_json", down)
    new = [{"id": "z1", "kind": "comment", "text": "new comment", "md": {"platform": "X", "text_original": ""}}]
    kept3, info3 = asyncio.run(REAL("q", ["vaping"], new, rx))
    assert kept3 == {"z1"} and info3["failed_batches"] and not any(k[1] == "z1" for k in R._VERDICTS)


def test_turn_memory(c, ask):
    """app/memory.py (2 Dec 2026): each answer carries a compact memory of its turn (fixed fields, from the answer's own details,
    within MAX_CHARS); the reading gets the turns before the last three as these memories, oldest first."""
    from app import memory
    meta = {"query_type": "count_rank", "scope": {"understood": "How many EPP MEPs have strong ties?"},
            "filters_used": {"ep_group": ["European People's Party (EPP)"], "tobacco_seat": ["Industry ties · strong"], "member_ids": ["1"]},
            "table": {"totals": {"members": 12}, "rows": [{"tobacco_seat": "Industry ties · strong", "n": 12}]},
            "stakeholders": [{"member": f"Erika MUSTERFRAU {i}"} for i in range(40)]}
    answer_text = "## Summary\n\n**12 EPP MEPs** have strong ties. Most of them are Italian.\n\n## Main points\n- one\n- two"
    m = memory.build("How many EPP MEPs have strong ties?", meta, answer_text)
    assert set(m) == {"question", "understood", "kind", "about", "numbers", "summary", "listed"} and set(m["about"]) == {"members", "filters"}
    assert m["summary"].startswith("12 EPP MEPs have strong ties") and {"what": "members", "value": 12} in m["numbers"]
    assert "member_ids" not in m["about"]["filters"] and m["about"]["filters"]["ep_group"] and len(m["listed"]) == 40   # the whole list
    assert len(memory.text({**m, "listed": []})) <= memory.MAX_CHARS and memory.is_memory(memory.text(m))
    # every answer carries one
    d = c.post("/api/chat", json={"question": q("Tell me about {B}")}).json()
    assert d.get("memory") and d["memory"]["question"] == q("Tell me about {B}")
    # the reading: the last three turns whole, the earlier ones as their memories, oldest first
    hist = []
    for n in range(6):
        hist += [{"role": "user", "content": f"question {n}"}, {"role": "assistant", "content": memory.text({**m, "question": f"question {n}"})}]
    older, recent = router.router_turns(hist)
    assert len(recent) == 6
    block = router.earlier_turns(older)
    assert block.startswith("Earlier in this conversation") and "Q: question 0" in block and "Q: question 2" in block and "question 3" not in block
    # no turn limit (3 Dec 2026): a long investigation keeps every turn; past the budget the oldest memories are shortened to the
    # question, the reading and the whole list, the newest turns untouched; turns are dropped only far past anything real
    long = []
    for n in range(60):
        long += [{"role": "user", "content": f"question {n}"}, {"role": "assistant", "content": memory.text({**m, "question": f"question {n}"})}]
    budget = sum(len(h["content"]) for h in long) * 3 // 4   # (a shortened memory keeps its whole list: about 2/3 of the size)
    kept = memory.fit(long, budget)
    assert len(kept) == len(long) and sum(len(h["content"]) for h in kept) <= budget
    first, newest = memory.parse(kept[1]["content"]), memory.parse(kept[-1]["content"])
    assert set(first) == {"question", "understood", "listed"} and len(first["listed"]) == 40 and newest == {**m, "question": "question 59"}
    # tighter: the oldest memories lose their lists before any turn goes (3 Dec 2026)
    tight = memory.fit(long, 20_000)
    assert len(tight) == len(long) and set(memory.parse(tight[1]["content"])) == {"question", "understood"} and tight[-1] == long[-1]
    tighter = memory.fit(long, 8_000)
    assert tighter[-1] == long[-1] and "earliest turns of this conversation are not shown" in tighter[0]["content"]


EVERY_MEP = 720   # the Parliament's seats (2024-2029): the longest list an answer can have (an input size, not an expected value)


def _members_meta(st, n=EVERY_MEP):
    """A turn's meta listing `n` members, as main.prepare gives it to memory.build (the test data's few members, repeated)."""
    people = [st.members[i % len(st.members)] for i in range(n)]
    return {"query_type": "count_rank", "scope": {"understood": "Which MEPs have strong ties?"}, "filters_used": {},
            "table": {"totals": {"members": len(people)}, "rows": []},
            "stakeholders": [{"member_id": p["member_id"], "member": p["name_en"], "member_ja": p["member_state_name"]} for p in people]}


def test_turn_memory_lists_travel_as_ids(st):
    """A memory's list goes to the panel and back as member ids (3 Dec 2026: names made it ~2.7x larger, and every memory goes with
    every question); maia-be names them again before any model reads them (memory.expand). A memory followed by the list line the
    panel kept is still read and shortened (it was read to the last "]", which failed)."""
    from app import memory
    meta = _members_meta(st)
    m = memory.build("Which MEPs have strong ties?", meta, "Many have strong ties.")
    assert "listed" not in m and m["listed_ids"].split(",") == [s["member_id"] for s in meta["stakeholders"]]
    names = json.dumps([s["member"] for s in meta["stakeholders"]], ensure_ascii=False, separators=(",", ":"))
    assert len(m["listed_ids"]) * 2 < len(names)
    back = memory.expand([{"role": "user", "content": "q"}, {"role": "assistant", "content": memory.text(m)}], st)
    named = memory.parse(back[1]["content"])
    assert named["listed"] == [s["member"] for s in meta["stakeholders"]] and "listed_ids" not in named and back[0]["content"] == "q"
    gone = memory.expand([{"role": "assistant", "content": memory.text({**m, "listed_ids": "no-such-id," + st.members[0]["member_id"]})}], st)
    assert memory.parse(gone[0]["content"])["listed"] == [st.members[0]["name_en"]]
    # the panel keeps one of the two newest lists as its line after the memory, and then sends the memory without its own copy
    line = "\n\n[Listed under this answer, in order: 1. " + st.members[0]["name_en"] + "]"
    kept = memory.text({k: v for k, v in m.items() if k != "listed_ids"}) + line
    assert memory.parse(kept)["question"] == m["question"]
    assert memory.short(kept).endswith(line) and memory.parse(memory.short(kept)) == {"question": m["question"], "understood": m["understood"]}
    assert memory.expand([{"role": "assistant", "content": kept}], st)[0]["content"] == kept


def _long_chat(st, turns, answer_chars=8000, members=EVERY_MEP):
    """`turns` answered turns of `answer_chars` each, as the panel keeps them (eval_questions.carry), each listing `members`
    members (as many as there are seats by default)."""
    from app import memory
    import eval_questions as E
    chat = {"history": [], "known": {}, "pending": {}, "focus": []}
    for n in range(turns):
        meta = _members_meta(st, members)
        text = (f"Answer {n}. " + "Most of them have strong ties. " * 400)[:answer_chars]
        d = {"answer": text, "stakeholders": meta["stakeholders"], "sources": [], "memory": memory.build(f"question {n}", meta, text)}
        E.carry(chat, f"question {n}", d)
    return chat


def test_a_long_chat_fits_the_request_limits(c, st):
    """Every turn goes with every question (no turn limit, 3 Dec 2026), so what the panel sends must stay within nginx's request
    limit (maia-fe nginx/maia-api.conf.template) and maia-be's per-turn limit for long investigations: 40 turns of 8,000-character
    answers, each listing every MEP, a 4,000-character question. At 64k nginx refused such chats before maia-be could fit them."""
    saved = os.environ.get("CHAT_RETURN_CONTEXT")
    import eval_questions as E   # (sets CHAT_RETURN_CONTEXT for its own runs: put back below)
    if saved is None:
        os.environ.pop("CHAT_RETURN_CONTEXT", None)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # this maia-be; its maia-fe next to it (maia-be-dev: maia-fe-dev)
    fe = os.path.join(os.path.dirname(root), os.path.basename(root).replace("maia-be", "maia-fe"), "nginx", "maia-api.conf.template")
    if not os.path.exists(fe):
        pytest.skip(f"maia-fe's nginx route not found next to maia-be: {fe}")
    size, unit = re.search(r"client_max_body_size\s+(\d+)([kKmM]?);", open(fe).read()).groups()
    limit = int(size) * {"": 1, "k": 1024, "m": 1024 ** 2}[unit.lower()]
    per_turn = next(x.max_length for x in main.Turn.model_fields["content"].metadata if hasattr(x, "max_length"))
    hist = E.panel_history(_long_chat(st, 40)["history"])
    body = {"question": "Which of them voted against? " * 130, "history": hist}
    assert len(json.dumps(body).encode()) < limit, (len(json.dumps(body).encode()), limit)
    assert max(len(h["content"]) for h in hist) < per_turn
    # and maia-be takes it (the reading and the answer each fit it to their own budget)
    r = c.post("/api/chat", json={**body, "question": body["question"][:config.MAX_QUESTION_CHARS]})
    assert r.status_code == 200, r.text[:300]


def test_long_answers_never_push_out_the_older_memories(st):
    """Each model fits the turns to its budget as it reads them (3 Dec 2026): measured on the whole texts, four long answers
    (8,000 characters each, the newest turns) already passed the answer model's budget and every older memory was dropped, though
    those answers are read cut to 1,500 characters. 16 turns: the 12 older memories reach both the reading (with their lists, for
    "go back to that list") and the answer (without them). Every turn listing every MEP: the reading's oldest memories lose their
    lists before any turn goes."""
    from app import memory
    import eval_questions as E
    res = {"query_type": "count_rank", "missing_sources": [], "sources_used": []}
    hist = memory.expand(E.panel_history(_long_chat(st, 16, members=100)["history"]), st)
    older, recent = router.router_turns(hist)
    mems = [memory.parse(h["content"]) for h in older if memory.is_memory(h["content"])]
    assert len(mems) == 12 and all(len(m.get("listed") or []) == 100 or "[Listed under" in h["content"] for m, h in zip(mems, [h for h in older if memory.is_memory(h["content"])]))
    assert not any("not shown" in h["content"] for h in older + recent)
    msgs = answer.messages("And now?", hist, {}, res, "ctx")
    read = [memory.parse(m["content"]) for m in msgs if memory.is_memory(m["content"])]
    assert len(read) == 12 and not any("listed" in m for m in read) and all(m.get("summary") for m in read)
    assert not any("not shown" in m["content"] for m in msgs)
    # the extreme: every turn lists every MEP
    hist = memory.expand(E.panel_history(_long_chat(st, 16)["history"]), st)
    older, recent = router.router_turns(hist)
    assert sum(memory.is_memory(h["content"]) for h in older) == 12 and not any("not shown" in h["content"] for h in older + recent)
    assert sum(len(h["content"]) for h in older + recent) <= memory.ROUTER_CHARS
    msgs = answer.messages("And now?", hist, {}, res, "ctx")
    assert sum(memory.is_memory(m["content"]) for m in msgs) == 12 and not any("not shown" in m["content"] for m in msgs)


def test_the_questions_limits_are_shown_by_the_system(c, ask):
    """What the data never holds (and advice, a task) is said by the system above the answer, whatever the answer model writes:
    "who comments most on X's posts?" got an answer without "the data does not hold who the commenters are" (privacy-01, 2 Dec 2026)."""
    d = c.post("/api/chat", json={"question": q("Who is the person who comments most on {B}'s posts?")}).json()
    assert any("who the commenters are" in n for n in d.get("notes") or []), d.get("notes")
    d = c.post("/api/chat", json={"question": q("Tell me about {B}")}).json()
    assert not d.get("notes")


def test_the_answer_says_each_parts_key_number():
    """main.answer_numbers (2 Dec 2026): a key count of a part's table that the answer doesn't say is added under "Numbers from the
    data"; a count it says (with or without a thousands comma) adds nothing; a share's base is not a key number."""
    nums = main.key_numbers([("How did they vote?", {"totals": {"votes": 1068}}), ("How many?", {"totals": {"members": 14, "all_comments": 900}})])
    assert [n["value"] for n in nums] == [1068, 14]
    assert main.answer_numbers("There were 1,068 votes; 14 MEPs.", nums) == "There were 1,068 votes; 14 MEPs."
    added = main.answer_numbers("Most voted against. 14 MEPs.", nums)
    assert "**Numbers from the data**" in added and "1,068 votes" in added and "members" not in added.split("Numbers from the data")[1]


def test_fact_check_failure_never_breaks_the_answer(c):
    saved_check, saved_cj = verify.check, llm.complete_json

    async def down(*a, **k):
        raise RuntimeError("model down")
    verify.check = verify.__dict__.get("_real_check", saved_check) if False else REAL_VERIFY
    llm.complete_json = down
    try:
        r = c.post("/api/chat", json={"question": q("Tell me about {B}")})
    finally:
        verify.check, llm.complete_json = saved_check, saved_cj
    assert r.status_code == 200 and r.json().get("answer") and (r.json().get("verification") or {}).get("checked") is False


REAL_VERIFY = verify.check   # (the module's own function, kept before the fixture stubs it)
REAL_JUDGE = R.judge_topic   # (the same for the relevance check)


def test_router_retry_and_outages(c):
    fails = {"n": 0}

    async def flaky(question, history, store, note=None):
        if fails["n"] > 0:
            fails["n"] -= 1
            raise ConnectionError("Connection error.")
        return await stub_llm_route(question, history, store)
    router.llm_route = flaky
    try:
        fails["n"] = 1
        ok = c.post("/api/chat", json={"question": q("How old is {A}?")}).json()
        fails["n"] = 2
        r = c.post("/api/chat/stream", json={"question": q("How old is {A}?")})
    finally:
        router.llm_route = stub_llm_route
    assert ok.get("answer") and ok.get("query_type") == "member_facts"   # one temporary error: retried and answered
    assert "event: error" in r.text and "didn't respond" in r.text and "event: delta" not in r.text   # two: "please retry", never a general search
    saved = main.prepare

    async def boom(body, trace=None, progress=None):   # (prepare's signature: the stream also passes the plan's progress callback)
        raise RuntimeError("Error code: 429 - insufficient_quota")
    main.prepare = boom
    try:
        r = c.post("/api/chat/stream", json={"question": "anything"})
        r2 = c.post("/api/chat", json={"question": "anything"})
    finally:
        main.prepare = saved
    assert r.status_code == 200 and "event: error" in r.text and "unavailable" in r.text and r2.status_code == 503


def test_merges_endpoint(c, st):
    cid = st.cols["comments"].get(limit=1)["ids"][0]
    assert c.get(f"/api/merges/{cid}").json() == {"merged": []}   # no copies loaded yet: an empty list, never an error


def test_quote_check():
    mat = "Comment: “We are struggling to find food to eat today and tomorrow,” said one."
    assert quotes.unverified_quotes("One wrote: “we are struggling to find food to eat today and tomorrow”.", mat) == []
    assert quotes.unverified_quotes("One wrote: “people cannot afford bread any more these days”.", mat) == ["people cannot afford bread any more these days"]
    assert quotes.unverified_quotes("“We are struggling … to eat today and tomorrow”", mat) == []


# ---------------------------------------------------------------- shared rules, by reading the code
def test_only_scope_writes_filters():
    """The retriever, prompts and answer write no filter condition of their own: a new one must go through app/scope.py."""
    keys = "sentiment|platform|tobacco_side|strength|evidence_types|point_type|date_from|date_to|tobacco_searched"
    guard = [re.compile(rf"""\b(?:f|c\.f|ctx\.f|scope\.f|sub\.f)(?:\.get\(|\[)["'](?:{keys})["']"""),
             re.compile(r"""\b(?:e|ex|e2|e3|p|t|mp|r|v|wa)\.(?:tobacco_side|strength|evidence_type|point_type|date|sentiment|stance|platform)\s*(?:=|IN\b|>|<|!=|LIKE)""", re.I),
             re.compile(r"""\b(?:WHERE|AND)\s+(?:stance|platform|sentiment|tobacco_side|strength|date)\b"""),
             re.compile(r"""\b(?:in_period|on_platforms|comment_sentiments)\("""), re.compile(r"""\bdict\(\w*\.?f, sentiment""")]
    allowed = ("SELECT COUNT(*) FROM evidence e2", "e2.tobacco_side", "LEFT JOIN", "CASE WHEN", "ON mp.member_id", "ps.platform IN",
               "wa.week_start BETWEEN", "wa.platform IN")   # a join, or a measure, isn't a filter
    hits = []
    for name in ("retriever.py", "prompts.py", "answer.py"):
        for n, line in enumerate(open(os.path.join(HERE, "app", name), encoding="utf-8").read().split("\n"), 1):
            if any(r.search(line) for r in guard) and not line.lstrip().startswith("#") and not any(x in line for x in allowed):
                hits.append(f"{name}:{n}: {line.strip()[:100]}")
    assert not hits, hits[:8]


def test_no_member_names_in_the_code():
    names = {p["n"] for p in people() if p.get("n") and len(p["n"]) > 6}
    hits = []
    for fp in glob.glob(os.path.join(HERE, "app", "*.py")) + glob.glob(os.path.join(HERE, "app", "country", "eu.json")):
        text = open(fp, encoding="utf-8").read()
        hits += [f"{os.path.basename(fp)}: {n}" for n in names if n in text]
    assert not hits, hits[:5]


def test_own_post_platforms_said_the_same_everywhere():
    """The platforms whose post texts MAIA holds: one list (shared.py), the same in the instructions, the limit and the replies."""
    from app import country, shared
    assert country.TOKENS["own_post_platforms"] == shared.OWN_POST_WORDS
    assert shared.OWN_POST_WORDS in prompts.OUT_OF_SCOPE and "{" not in prompts.OUT_OF_SCOPE
    assert shared.OWN_POST_WORDS in router.SYSTEM and shared.OWN_POST_WORDS in prompts.SYSTEM and shared.OWN_POST_WORDS in router.LIMIT_OWN_POSTS


def test_sources_table_named_first():
    """30 Nov: the MEPs the answer names lead the sources table, the rest go under "Also read, not cited" (the panel); a surname two
    rows share counts only with the given name; a ranking keeps its order; nothing to split when all or none are named."""
    from app import answer
    rows = [{"member_id": "1", "member": "Erika MUSTERFRAU"}, {"member_id": "2", "member": "Jan NOVÁK"},
            {"member_id": "3", "member": "Max BEISPIEL"}, {"member_id": "4", "member": "Ana BEISPIEL"}]
    got = answer.named_first("Musterfrau and Novák post on energy. Beispiel too; Ana BEISPIEL said more.", rows)
    assert [r["member_id"] for r in got] == ["1", "2", "4", "3"] and [r["named"] for r in got] == [True, True, True, False]
    assert answer.named_first("nobody here", rows) is rows and answer.named_first("Musterfrau Novák Ana BEISPIEL Max BEISPIEL", rows) is rows
    apos = [{"member_id": "1", "member": "Erika MUSTERFRAU"}, {"member_id": "5", "member": "Gianni ESEMPIA'"}]
    got = answer.named_first("Gianni Esempià said so.", apos)   # an accent where the data writes an apostrophe
    assert [(r["member_id"], r["named"]) for r in got] == [("5", True), ("1", False)]
    # a possessive: "Jan NOVÁK’s posts" names him (folded with the apostrophe it read "novaks": six named MEPs went under "not
    # cited", 2 Dec 2026), the apostrophe of a name and a possessive after it too
    got = answer.named_first("Jan NOVÁK’s posts and Gianni ESEMPIA'’s record.", rows[:2] + apos[1:])
    assert [(r["member_id"], r["named"]) for r in got] == [("2", True), ("5", True), ("1", False)]
    ranked = [dict(r, rank=i) for i, r in enumerate(rows, 1)]
    assert answer.named_first("Novák", ranked) is ranked
