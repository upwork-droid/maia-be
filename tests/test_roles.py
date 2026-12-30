"""The Commissioners (app/roles.py, maia-db 027): a role of their own, never mixed with the MEPs, on the tests' database (which holds a
few of them: maia-db local_db.sh test-db). Expected values come from the tables themselves, by SQL. No paid calls.

  ../.venv/bin/python -m pytest tests/test_roles.py -q"""
import asyncio
import os

import psycopg
import pytest

URL = os.environ["MAIA_DATABASE_URL"] = os.environ.get("MAIA_TEST_DATABASE_URL", "postgresql://maia_read:local-read@localhost:5433/maia_test")
try:
    with psycopg.connect(URL, connect_timeout=2) as _c:
        HELD = _c.execute("SELECT to_regprocedure('api.shown_role()') IS NOT NULL").fetchone()[0] \
            and _c.execute("SELECT count(*) FROM public.members WHERE mep_id >= 990001").fetchone()[0]
except psycopg.OperationalError:
    HELD = 0
if not HELD:
    pytest.skip("the tests' database holds no Commissioners (maia-db: bash local_db.sh test-db)", allow_module_level=True)

from app import answer, config, llm, main, prompts, retriever as R, roles, router, scope, store as ST   # noqa: E402
from app.skills import sql_rows   # noqa: E402

config.TOPIC_JUDGE = False


def sql(q, *a):
    with psycopg.connect(URL) as conn:
        return conn.execute(q, a).fetchall()


def one(q, *a):
    return sql(q, *a)[0][0]


def opened(role):
    s = ST.Store(role)
    vec = [float(x) for x in s.pool.rows("SELECT embedding::text AS v FROM api.cards_search WHERE embedding IS NOT NULL LIMIT 1")[0]["v"].strip("[]").split(",")]

    async def stored(text):
        return vec
    s.embed_query = stored
    return s


@pytest.fixture(scope="module")
def meps():
    return opened("mep")


@pytest.fixture(scope="module")
def college():
    s = opened("commissioner")
    roles.describe_college(s)
    return s


@pytest.fixture(autouse=True)
def back_to_meps():
    token = roles.ROLE.set(roles.MEP)
    yield
    roles.ROLE.reset(token)


def route(query_type, **fields):
    r = {**router.empty_route("q"), "query_type": query_type, "by": "test", **fields}
    r["suggested_sources"] = r.get("suggested_sources") or router.DEFAULT_SOURCES.get(query_type, [])
    r["table"] = router.table_from_route(r.get("table"))
    return r


def search(store, r, filters=None):
    return asyncio.run(R.retrieve(store, r, filters or {}, "auto"))


def test_each_store_holds_its_own_people_and_numbers(meps, college):
    for store, cond in ((meps, "< 990001"), (college, ">= 990001")):
        assert {m["member_id"] for m in store.members} == {str(r[0]) for r in sql(f"SELECT mep_id FROM public.members WHERE mep_id {cond}")}
        for view, table in (("comments_search", "comments"), ("platform_posts_search", "platform_posts"), ("themes", "themes"),
                            ("platform_cards_search", "platform_cards"), ("post_topics_search", "post_topics")):
            assert store.q(f"SELECT count(*) AS n FROM {view}")[0]["n"] == one(f"SELECT count(*) FROM public.{table} WHERE mep_id {cond}"), view


CASES = {
    "overview": lambda i: route("overview", member_ids=[i]),
    "facts": lambda i: route("member_facts", member_ids=[i], sql_mode="member"),
    "critical": lambda i: route("public_opinion", member_ids=[i], sentiment=["critical"]),
    "examples, everyone": lambda i: route("comment_examples"),
    "topic, everyone": lambda i: route("topic_search"),
    "own posts, everyone": lambda i: route("topic_search", suggested_sources=["posts"], own_words=True),
    "count": lambda i: route("count_rank", table={"target": "members", "metric": "count"}),
    "ranking": lambda i: route("count_rank", table={"target": "members", "metric": "list", "order_by": "comments_total", "limit": 10}),
    "by state": lambda i: route("count_rank", table={"target": "members", "metric": "count", "group_by": "member_state"}),
    "platforms": lambda i: route("count_rank", table={"target": "member_platforms", "metric": "count", "group_by": "platform"}),
}


@pytest.mark.parametrize("case", CASES)
def test_every_kind_of_question_stays_within_its_role(meps, college, case):
    for store, other in ((college, meps), (meps, college)):
        roles.ROLE.set(store.role)
        most = max(store.members, key=lambda m: one("SELECT count(*) FROM public.comments WHERE mep_id = %s", int(m["member_id"])))["member_id"]
        res = search(store, CASES[case](most))
        assert not res.get("scope_drops"), res["scope_drops"][:3]
        got = {str(p["md"].get("member_id")) for p in res["passages"] + res["comments"] if p["md"].get("member_id")} | {m["id"] for m in res["members"]}
        assert got <= set(store.by_id), case
        assert got or res.get("table"), case
        context, _ = prompts.build_context(res, {m["member_id"]: m["people_index"] for m in store.members})
        assert not any(m["name_en"] in context for m in other.members), case
        if case == "count":
            assert res["table"]["totals"]["members"] == len(store.members)
        if case == "facts" and store.role == "commissioner":
            assert "Commissioner's record" in context and "Committees:" not in context and "not searched for tobacco ties" in context


def test_the_gate_drops_someone_of_another_role(meps, college):
    s = scope.build_scope(meps, route("topic_search"), {}, ["comments"])
    item = {"kind": "comment", "id": "x", "text": "t", "md": {"member_id": college.members[0]["member_id"]}}
    res = {"passages": [], "comments": [item], "members": []}
    assert scope.enforce(s, res, meps)[0]["why"] == "someone of another role" and not res["comments"]


def test_a_commissioner_is_found_by_portfolio(college):
    for m in college.members:
        area = m["leadership_post"].split(", ", 1)[1].split(";")[0]
        ids, _, unmatched = college.resolve_who([{"title": None, "rank": "any", "area": area, "current": None}], [], [], [], [])
        assert m["member_id"] in ids and not unmatched, area


def test_the_sql_tool_reads_one_role(meps, college):
    if not one("SELECT pg_has_role(current_user, 'maia_ask', 'MEMBER')"):
        pytest.skip("maia_read can't act as maia_ask here")
    for store in (meps, college):
        _, rows, _ = sql_rows.execute(store.pool, "SELECT DISTINCT member_id FROM comments LIMIT 100", {})
        assert rows and {str(r["member_id"]) for r in rows} <= set(store.by_id)


def test_the_meps_calls_are_word_for_word_what_they_were(college):
    msgs = [{"role": "system", "content": "instructions"}, {"role": "user", "content": "q"}]
    assert roles.with_note(msgs) is msgs
    roles.ROLE.set(roles.COMMISSIONER)
    out = roles.with_note(msgs)
    assert [m["role"] for m in out] == ["system", "system", "user"] and out[0] is msgs[0] and out[-1] is msgs[-1]
    assert all(m["name_en"] in out[1]["content"] for m in college.members)


def test_every_ai_call_carries_the_note(college, monkeypatch):
    sent = []

    class Chat:
        class chat:   # noqa: N801
            class completions:   # noqa: N801
                @staticmethod
                async def create(messages, **kw):
                    sent.append(messages)
                    raise RuntimeError("stop here")
        def with_options(self, **kw):
            return self
    monkeypatch.setattr(llm, "client", Chat)
    roles.ROLE.set(roles.COMMISSIONER)

    async def calls():
        for call in (llm.complete_json([{"role": "system", "content": "a"}], {}), llm.stream_text([{"role": "system", "content": "a"}]).__anext__()):
            with pytest.raises(RuntimeError):
                await call
    asyncio.run(calls())
    assert len(sent) == 2 and all("WHO THIS IS ABOUT" in m[1]["content"] for m in sent)


def test_a_name_of_the_other_role_is_pointed_to_never_switched_to(meps, college):
    her = college.members[0]
    for question in (f"What do commenters say about {her['name_en']}?", f"What does {her['surname_en'].capitalize()} post about?"):
        said = roles.hint(question, meps, [college])
        assert said and her["name_en"] in said and "Commissioners under Who" in said, question
    assert roles.hint("What do commenters criticise about farm policy?", meps, [college]) is None
    assert roles.hint(f"What does {meps.members[0]['name_en']} post about?", meps, [college]) is None
    assert "MEPs under Who" in roles.hint(f"What does {meps.members[0]['name_en']} post about?", college, [meps])


def test_a_link_to_the_other_roles_post_says_so(meps, college):
    from app.skills.post import find
    url, platform, pid = sql("SELECT url, platform, post_id FROM public.posts WHERE mep_id >= 990001 AND platform = 'x' AND url IS NOT NULL LIMIT 1")[0]
    assert find.lookup(meps, url) == ([], "other_role") and find.load(meps, platform, pid, "link") is None
    found, why = find.lookup(college, url)
    assert found and why is None and find.load(college, platform, pid, "link").member_id in college.by_id


@pytest.fixture()
def client(monkeypatch, meps, college):
    from fastapi.testclient import TestClient

    async def read(question, history, store, note=None, post_note=None):
        asked.append((store.role, roles.ROLE.get()))
        return {**router.empty_route(question), "query_type": "count_rank", "by": "llm", "suggested_sources": ["facts"],
                "table": {"target": "members", "metric": "list", "order_by": None, "limit": 50}}

    async def write(store, msgs, info=None):
        asked.append(("answer", roles.ROLE.get()))
        yield "There are several."

    async def checked(text, msgs):
        asked.append(("check", roles.ROLE.get()))
        return text, None
    asked = []
    for k, v in (("CHAT_MODEL", "stub"), ("RATE_LIMIT_PER_MIN", 1000), ("VERIFY", True)):
        monkeypatch.setattr(config, k, v)
    monkeypatch.setattr(router, "llm_route", read)
    monkeypatch.setattr(ST.Store, "embed_query", lambda self, text: meps.embed_query(text))
    monkeypatch.setattr(answer, "stream", write)
    monkeypatch.setattr(main.verify, "check_and_repair", checked)
    with TestClient(main.app, headers={"x-auth-roles": "eu-admin"}) as c:
        c.asked = asked
        yield c


def test_the_filter_decides_the_role_from_end_to_end(client, meps, college):
    for path in ("/api/chat", "/api/chat/stream"):
        for role, store, other in (("mep", meps, college), ("commissioner", college, meps)):
            client.asked.clear()
            r = client.post(path, json={"question": "List them all", "filters": {} if role == "mep" else {"role": role}})
            assert r.status_code == 200, r.text[:300]
            assert all(m["name_en"] in r.text for m in store.members) and not any(m["name_en"] in r.text for m in other.members)
            assert (f"The {len(store.members)} Commissioners" in r.text) == (role == "commissioner")
            assert set(client.asked) == {(role, role), ("answer", role), ("check", role)}, client.asked


def test_a_list_shows_a_commissioners_office_not_a_tobacco_category(meps, college):
    office = dict(sql("SELECT name, leadership_post FROM public.members WHERE mep_id >= 990001"))
    for store, head, last in ((meps, "Tobacco category", lambda m: m["tobacco_seat"]), (college, "Role", lambda m: office[m["name_en"]])):
        rows = [{"name_en": m["name_en"]} for m in store.members]
        lines = main.member_list({"target": "members", "metric": "list", "rows": rows}, store).splitlines()
        assert lines[2].endswith(f"| {head} |")
        assert all(line.endswith(f"| {last(m)} |") for m, line in zip(store.members, lines[4:], strict=True))


def test_a_refusal_says_where_the_other_people_are(client, monkeypatch):
    async def read(question, history, st, note=None):
        return route("out_of_scope")
    monkeypatch.setattr(router, "llm_route", read)
    say = lambda role: client.post("/api/chat", json={"question": "tell me about the others", "filters": {"role": role}}).json()["answer"]   # noqa: E731
    assert say("mep") == prompts.OUT_OF_SCOPE + " For questions about the Commissioners, choose Commissioners under Who."
    theirs = say("commissioner")
    assert "European Commission" in theirs and theirs.endswith("choose MEPs under Who.") and "their tobacco evidence" not in theirs and "never searched" in theirs   # none offered, and no "none"
    monkeypatch.setitem(main.STATE, "commissioners", None)
    assert say("mep") == prompts.OUT_OF_SCOPE   # a database without them: as before


def test_what_a_conversation_remembers_of_the_other_role_is_left_out(client, meps, college):
    mep, com = meps.members[0]["member_id"], college.members[0]["member_id"]
    body = main.ChatIn(question="q", filters={"role": "commissioner", "member_id": [mep]}, known_names={"a": mep, "b": com},
                       focus_members=[mep, com], cleared_filters=["role"])
    out = main._this_roles(body, [meps])
    assert out.known_names == {"b": com} and out.focus_members == [com] and out.filters.member_id == [] and out.cleared_filters == []


def test_a_database_without_commissioners_says_so(client, monkeypatch):
    monkeypatch.setitem(main.STATE, "commissioners", None)
    r = client.post("/api/chat", json={"question": "List them all", "filters": {"role": "commissioner"}})
    assert r.status_code == 503 and "doesn't hold the Commissioners" in r.text
    assert client.get("/api/filters").json()["roles"] == ["mep"]


def test_a_committee_asked_of_people_without_committees_says_so(client, monkeypatch):
    """"No member matches committee ENVI" read as if it had been checked (30 Dec 2026)"""
    async def read(question, history, st, note=None):
        return route("member_facts", committees=[{"name": "Environment, Climate and Food Safety (ENVI)", "role": "any"}])
    monkeypatch.setattr(router, "llm_route", read)
    said = client.post("/api/chat", json={"question": "who sits on ENVI?", "filters": {"role": "commissioner"}}).json()["answer"]
    assert "holds no committee memberships for any Commissioner" in said and "matches" not in said
