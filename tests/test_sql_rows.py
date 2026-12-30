"""The sql tool over all of MAIA's data (app/skills/sql_rows.py, maia-db 024; 18 Dec 2026). The checks on a query are tested without
a database; the rest on the tests' database, with every expected number counted here by its own SQL (as maia_read, on the tables
themselves), never taken from the code under test. Members and posts are picked from the data, so no MEP is named. No AI calls."""
import asyncio
import os
import time

import psycopg
import pytest

from conftest import meps_rows

URL = os.environ.get("MAIA_DATABASE_URL") or "postgresql://maia_read:local-read@localhost:5433/maia_test"

from app import config, scope, skills   # noqa: E402
from app.route import asks as route_asks   # noqa: E402
from app.skills import sql_rows   # noqa: E402
from app.skills.complex import skill as cx   # noqa: E402
from app.skills.post import dive, find   # noqa: E402


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- the checks on a query (no database)
@pytest.mark.parametrize("query, why", [
    ("", "empty"), ("DELETE FROM posts", "only a SELECT"), ("UPDATE comments SET likes = 0", "only a SELECT"),
    ("SELECT 1; DROP TABLE posts", "one statement"), ("SELECT * FROM public.comments", "plain names"),
    ("SELECT * FROM ask.posts", "plain names"), ("SELECT * FROM api.members", "plain names"),
    ("SELECT * FROM pg_catalog.pg_roles", "plain names"), ("SELECT set_config('role', 'maia_read', true)", "set_config"),
    ("SELECT current_setting('statement_timeout')", "current_setting"), ("SELECT pg_sleep(60)", "pg_sleep"),
    ("SELECT query_to_xml('select 1', true, true, '')", "query_to_xml"),
    ("SELECT post_id FROM near_m2", "near_m2 has no search"),
    ("SELECT post_id FROM posts ORDER BY embedding <=> :m1", "not :m1"),
    ("SELECT * FROM posts WHERE member_id = :this_meps_member_id", "not placeholders"),
    ("SELECT * FROM posts WHERE member_id = ANY(:s1_member_ids)", ":s1_member_ids")])
def test_a_query_that_cant_run_is_sent_back_with_the_reason(query, why):
    assert any(why in p for p in sql_rows.problems(query, ["one phrase"]))


def test_a_search_by_meaning_that_cant_run_is_sent_back():
    one = {"phrase": "fuel", "of": "votes", "member_ids": None, "platform": None, "post_id": None, "closest": None}
    assert any("comments or posts" in p for p in sql_rows.problems("SELECT * FROM near_m1", [one]))
    big = {**one, "of": "comments", "closest": sql_rows.NEAR_MAX + 1}
    assert any("`closest`" in p for p in sql_rows.problems("SELECT * FROM near_m1", [big]))
    assert len(sql_rows.problems("SELECT * FROM near_m1", ["a", "b", "c", "d", "e", "f"])) == 1
    # (a search the query never reads: post-17, 23 Dec 2026, listed near_m1 and read all 12M comments, stopped at 15 s)
    unread = sql_rows.problems("SELECT c.text_en FROM comments c ORDER BY c.comment_id", ["black market"])
    assert any("near_m1 is searched" in p and "doesn't read it" in p for p in unread)
    assert any("near_m2 is searched" in p for p in sql_rows.problems("SELECT * FROM near_m1", ["a", "b"]))
    assert not sql_rows.problems("SELECT n.text_en FROM near_m1 n JOIN near_m2 m USING (comment_id)", ["a", "b"])


@pytest.mark.parametrize("query", [
    "SELECT post_id FROM posts WHERE text_en ILIKE '%fuel; tax%'",   # (a ; inside quotes is text)
    "WITH t AS (SELECT member_id, count(*) AS n FROM posts GROUP BY 1) SELECT * FROM t ORDER BY n DESC",
    "SELECT post_id::text, posted_at::date FROM posts WHERE text_en ILIKE '%a :word in text%'",
    "SELECT n.text_en, p.url FROM near_m1 n JOIN posts p ON p.platform = n.platform AND p.post_id = n.post_id ORDER BY n.distance"])
def test_a_plain_select_over_the_views_passes(query):
    assert sql_rows.problems(query, ["fuel prices"] if "near_m1" in query else None) == []


def test_only_the_views_a_query_names_are_narrowed_and_its_signs_are_kept():
    views = {"posts": ("member_id = ANY(%(scope_members)s::int[])", {"scope_members": [1]}),
             "comments": ("platform = ANY(%(scope_platforms)s::text[])", {"scope_platforms": ["x"]})}
    near = {"near_m1": sql_rows.near_table(1, "posts", [["x", "9", 0.2]])}
    sql, params = sql_rows.prepare("SELECT post_id FROM posts WHERE text_en ILIKE '%fuel%' UNION SELECT post_id FROM near_m1", views, near)
    assert sql.startswith("WITH posts AS NOT MATERIALIZED (SELECT * FROM ask.posts WHERE member_id = ANY(%(scope_members)s::int[])), "
                          "near_m1 AS (SELECT v.*, n.distance FROM unnest(%(near1_platform)s::text[], %(near1_record_id)s::text[], "
                          "%(near1_distance)s::float8[]) AS n(platform, record_id, distance) JOIN ask.posts v ON v.platform = n.platform "
                          "AND v.record_id = n.record_id)")
    assert "'%%fuel%%'" in sql and "ask.comments" not in sql
    assert params["scope_members"] == [1] and params["near1_record_id"] == ["9"] and params["near1_distance"] == [0.2]
    sql, _ = sql_rows.prepare("WITH RECURSIVE r AS (SELECT 1) SELECT * FROM r, comments", views)
    assert sql.startswith("WITH RECURSIVE comments AS NOT MATERIALIZED (SELECT * FROM ask.comments WHERE ") and ", r AS (SELECT 1)" in sql
    assert sql_rows.prepare("SELECT 1", {}) == ("SELECT 1", {})


# ---------------------------------------------------------------- where it sits: the asks, complex mode, the post dive
def test_an_ask_for_the_posts_themselves_is_rows():
    ok = route_asks.checked({"text": "pull up her posts on fuel", "material": "own_posts", "capability": "rows"}, 0, "q")
    assert ok["answerable"] and ok["capability"] == "rows"
    no = route_asks.checked({"text": "list the votes", "material": "votes", "capability": "rows"}, 0, "q")
    assert not no["answerable"]


def test_only_a_sql_step_serves_a_rows_ask():
    ask = {"capability": "rows", "material": "own_posts"}
    assert not cx.serves(ask, [{"tool": "search", "material": "own_posts"}]), "a search reads a sample"
    assert cx.serves(ask, [{"tool": "sql"}])


def test_complex_mode_takes_a_rows_ask(monkeypatch):
    monkeypatch.setattr(config, "TOOL_LOOP", True)
    turn = lambda rt, split=True: skills.Turn(body=None, question="q", rt=rt, history=[], store=None, ticked="auto",  # noqa: E731
                                               user_filters={}, timings={}, t0=0, may_split=split)
    rows = {"asks": [{"text": "q", "capability": "rows", "material": "own_posts", "answerable": True}]}
    assert skills.COMPLEX.applies(turn(rows)) and skills.chosen(turn(rows)) is skills.COMPLEX
    assert not skills.COMPLEX.applies(turn(rows, split=False))
    assert not skills.COMPLEX.applies(turn({"asks": [{"text": "q", "capability": "material_search", "material": "own_posts",
                                                      "answerable": True}]}))


def test_both_planners_read_the_same_tool():
    assert sql_rows.DESCRIPTION in cx.SYSTEM and sql_rows.DESCRIPTION in dive.system(
        find.Post(platform="x", post_id="1", member_id="1", name="Erika Muster", listed=1, stored=1))
    assert {"query", "meaning"} <= set(cx.ORDER) and "sql" in cx.SERVES_ASK


# ---------------------------------------------------------------- on the tests' database
@pytest.fixture(scope="module")
def db():
    try:
        conn = psycopg.connect(URL, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("the tests' database isn't there (maia-db: bash local_db.sh start && bash local_db.sh test-db)")
    if not conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = 'ask'").fetchone():
        pytest.skip("maia-db migration 024 isn't applied to the tests' database")
    yield lambda q, p=(): conn.execute(meps_rows(q), p).fetchall()
    conn.close()


@pytest.fixture(scope="module")
def st(db):
    from app import main, store as ST
    s = ST.Store()

    async def embed(text):   # (no paid call: a fixed vector)
        return [0.01] * 1024
    s.embed_query = embed
    main.STATE["store"], main.STATE["people_index"] = s, {}
    return s


@pytest.fixture(scope="module")
def busy(db):
    """The member with the most posts holding a common word, the word, and how many of their posts hold it (SQL)."""
    word = "european"
    mid, n = db("SELECT mep_id, count(*) FROM public.platform_posts WHERE tsv @@ websearch_to_tsquery('english', %s) "
                "GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 1", [word])[0]
    return mid, word, n


@pytest.mark.parametrize("query", ["SELECT count(*) FROM public.comments", "SELECT count(*) FROM api.members",
                                   "SELECT count(*) FROM public.platform_posts"])
def test_the_tools_role_reads_its_views_and_nothing_else(db, query):
    with psycopg.connect(URL) as c:
        with c.transaction():
            c.execute("SET LOCAL ROLE maia_ask")
            assert c.execute("SELECT count(*) FROM ask.members").fetchone()[0] > 0
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                with c.transaction():
                    c.execute(query)


def test_a_words_query_finds_every_post_and_links_each(st, db, busy):
    mid, word, n = busy
    got, done = run(sql_rows.run_query(st, f"SELECT platform, post_id, posted_at FROM posts WHERE member_id = {mid} AND "
                                           f"tsv @@ websearch_to_tsquery('english', '{word}') ORDER BY posted_at DESC", None, {}))
    assert (done["total"] or 0) == n or (n <= sql_rows.ROWS and done["rows"] == n), "every post the words find, counted"
    assert done["rows"] == min(n, sql_rows.ROWS) and len(got["table"]["rows"]) == done["rows"]
    urls = dict(((p, i), u) for p, i, u in db("SELECT platform, api.comments_post_id(platform, post_id, url), url "
                                              "FROM public.platform_posts WHERE mep_id = %s", [mid]))
    assert len(got["passages"]) == done["rows"], "each post a row names is a card"
    assert all(c["md"]["post_url"] == urls[(c["md"]["platform_key"], c["md"]["post_id"])] for c in got["passages"])
    assert f"{n:,} rows in all" in got["table"]["description"] and "member" not in got["table"]["columns"]


def test_the_count_is_said_when_there_are_more_rows_than_read(st, db):
    n = db("SELECT count(*) FROM public.comments WHERE tsv @@ websearch_to_tsquery('english', 'thank')")[0][0]
    if n <= sql_rows.ROWS:
        pytest.skip("too few comments in the tests' data")
    got, done = run(sql_rows.run_query(st, "SELECT comment_id, member_id, likes FROM comments WHERE tsv @@ "
                                           "websearch_to_tsquery('english', 'thank')", None, {}))
    assert done["rows"] == sql_rows.ROWS and done["total"] == n and got["table"]["partial"]
    assert "member" in got["table"]["columns"], "each MEP's name next to their id"
    assert f"{n:,}" in got["coverage_note"]


def test_the_panels_filters_hold_whatever_the_query_names(st, db, busy):
    mid, word, _ = busy
    plat = db("SELECT platform FROM public.platform_posts WHERE mep_id = %s GROUP BY 1 ORDER BY count(*) DESC LIMIT 1", [mid])[0][0]
    f = scope.merge_filters({"member_id": [str(mid)], "platform": [scope.PLATFORM_NAMES[plat]]}, {})
    got, done = run(sql_rows.run_query(st, "SELECT DISTINCT member_id, platform FROM posts", None, f))
    assert [(r["member_id"], r["platform"]) for r in got["table"]["rows"]] == [(mid, plat)]
    n = db("SELECT count(*) FROM public.comments WHERE mep_id = %s AND platform = %s", [mid, plat])[0][0]
    got, _ = run(sql_rows.run_query(st, "SELECT count(*) AS n FROM comments", None, f))
    assert got["table"]["rows"][0]["n"] == n
    # a search by meaning too, whatever it names: every row within the panel
    got, _ = run(sql_rows.run_query(st, "SELECT member_id, platform FROM near_m1", [{"phrase": "fuel", "of": "comments"}], f))
    assert got["table"]["rows"] and {(r["member_id"], r["platform"]) for r in got["table"]["rows"]} == {(mid, plat)}


def test_a_group_narrows_the_panel_never_widens_it(st, db):
    a, b = [r[0] for r in db("SELECT mep_id FROM public.platform_posts GROUP BY 1 ORDER BY count(*) DESC LIMIT 2")]
    f = scope.merge_filters({"member_id": [str(a)]}, {})
    got, _ = run(sql_rows.run_query(st, "SELECT DISTINCT member_id FROM posts", None, f, [str(a), str(b)]))
    assert [r["member_id"] for r in got["table"]["rows"]] == [a]
    out = {"phrase": "fuel", "of": "posts", "member_ids": [b]}   # (a search by meaning asking for a member outside: nothing)
    got, done = run(sql_rows.run_query(st, "SELECT member_id FROM near_m1", [out], f, [str(a), str(b)]))
    assert got["table"]["rows"] == [] and done["meaning"][0]["read"] == 0


STUB = "[" + ",".join(["0.01"] * 1024) + "]"   # (the fixture's embedding of every phrase)


def test_a_search_by_meaning_in_one_post_is_its_closest_comments(st, db):
    """One post's comments: a narrow set, ranked exactly, so the rows are SQL's own closest, in order."""
    mid, plat, pid, n = db("SELECT mep_id, platform, post_id, count(*) FROM public.comments GROUP BY 1, 2, 3 ORDER BY 4 DESC LIMIT 1")[0]
    want = [f"{m}:{p}:{k}" for m, p, k in db(
        "SELECT mep_id, platform, comment_key FROM public.comments WHERE platform = %s AND post_id = %s "
        "ORDER BY embedding <=> %s::halfvec(1024), comment_key LIMIT 20", [plat, pid, STUB])]
    one = {"phrase": "fuel prices", "of": "comments", "platform": plat, "post_id": pid, "closest": 20}   # (no member: the code finds it)
    got, done = run(sql_rows.run_query(st, "SELECT comment_id, post_id, distance FROM near_m1 ORDER BY distance", [one], {}))
    rows = got["table"]["rows"]
    assert [r["comment_id"] for r in rows] == want[:len(rows)] and len(rows) == min(20, n)
    assert {r["post_id"] for r in rows} == {pid} and done["meaning"][0]["read"] == len(rows)
    assert "20 comments closest in meaning to “fuel prices”" in got["coverage_note"]
    # every column of the comments view is in a near table (post-17 selected text_original, 21 Dec 2026)
    got, _ = run(sql_rows.run_query(st, "SELECT comment_id, text_original, time_known, theme FROM near_m1 ORDER BY distance LIMIT 1",
                                    [one], {}))
    m, p_, k = want[0].split(":", 2)
    assert got["table"]["rows"][0]["text_original"] == db(
        "SELECT text_original FROM public.comments WHERE mep_id = %s AND platform = %s AND comment_key = %s", [int(m), p_, k])[0][0][:sql_rows.CELL]


def test_a_search_by_meaning_over_all_comments_reads_the_closest(st, db):
    """All comments: through the vector index (the chatbot's search), the closest asked for, each at its true distance."""
    got, done = run(sql_rows.run_query(st, "SELECT comment_id, distance FROM near_m1 ORDER BY distance",
                                       [{"phrase": "fuel prices", "of": "comments", "closest": 300}], {}))
    assert done["meaning"][0]["read"] == 300 and done["total"] == 300
    d = [r["distance"] for r in got["table"]["rows"]]
    assert d == sorted(d)
    m, p, k = got["table"]["rows"][0]["comment_id"].split(":", 2)
    true = db("SELECT embedding <=> %s::halfvec(1024) FROM public.comments WHERE mep_id = %s AND platform = %s AND comment_key = %s",
              [STUB, int(m), p, k])[0][0]
    assert abs(true - d[0]) < 1e-3
    assert "the 300 comments closest in meaning" in got["coverage_note"] and "not every one on the topic" in got["coverage_note"]


def test_a_search_by_meaning_of_posts_joins_the_posts(st, db, busy):
    mid = busy[0]
    want = [(p, i) for p, i in db("SELECT platform, api.comments_post_id(platform, post_id, url) FROM public.platform_posts WHERE mep_id = %s AND embedding IS NOT NULL "
                                  "ORDER BY (embedding <=> %s::halfvec(1024)) + 0, post_id LIMIT 5", [mid, STUB])]   # (+ 0: ranked exactly, not by the approximate index)
    got, done = run(sql_rows.run_query(st, "SELECT n.platform, n.post_id, p.url FROM near_m1 n JOIN posts p ON p.platform = n.platform "
                                           "AND p.post_id = n.post_id ORDER BY n.distance",
                                       [{"phrase": "fuel prices", "of": "posts", "member_ids": [mid], "closest": 5}], {}))
    assert [(r["platform"], r["post_id"]) for r in got["table"]["rows"]] == want
    assert len(got["passages"]) == len(want), "each post linked"


def test_the_join_to_posts_finds_a_reels_comments_and_links_it(st, db):
    """(28 Dec 2026: posts and comments have different numbers for a Facebook reel, so the planner's join found none.)"""
    reel, url, n = db("SELECT r.id, r.url, (SELECT count(*) FROM public.comments c WHERE c.platform = 'facebook' AND c.post_id = r.id) "
                      "FROM (SELECT substring(url from '/reel/([0-9]+)') AS id, url FROM public.platform_posts WHERE platform = "
                      "'facebook') r WHERE r.id IS NOT NULL ORDER BY 3 DESC, 1 LIMIT 1")[0]
    assert n, "no reel with comments in the test data"
    got, _ = run(sql_rows.run_query(st, "SELECT p.platform, p.post_id, count(*) AS n FROM posts p JOIN comments c ON c.member_id = "
                                        "p.member_id AND c.platform = p.platform AND c.post_id = p.post_id WHERE p.post_id = "
                                        f"'{reel}' GROUP BY 1, 2", [], {}))
    assert [(r["post_id"], r["n"]) for r in got["table"]["rows"]] == [(reel, n)]
    assert [c["md"]["post_url"] for c in got["passages"]] == [url], "the reel is linked"
    # one post's posts by meaning: the same id
    got, _ = run(sql_rows.run_query(st, "SELECT platform, post_id FROM near_m1", [{"phrase": "x", "of": "posts", "platform": "facebook",
                                                                                 "post_id": reel}], {}))
    assert [r["post_id"] for r in got["table"]["rows"]] == [reel]


def test_a_runaway_query_is_stopped_and_said(st, db, monkeypatch):
    monkeypatch.setattr(sql_rows, "SECONDS", 1)
    t = time.monotonic()
    with pytest.raises(ValueError, match="longer than 1 s"):
        run(sql_rows.run_query(st, "SELECT count(*) FROM comments a CROSS JOIN comments b", None, {}))
    assert time.monotonic() - t < 5


def test_a_query_postgres_refuses_comes_back_in_its_words(st, db):
    with pytest.raises(ValueError, match="nope"):
        run(sql_rows.run_query(st, "SELECT nope FROM posts", None, {}))


def test_every_mep_the_rows_name_is_in_the_sources_table(st, db, busy):
    """The sources table under the answer lists every MEP the table lists (eval's check on every answer; post-11, 21 Dec 2026): the
    MEPs whose posts are linked, and those a count per MEP names without a post."""
    mid = busy[0]
    got, _ = run(sql_rows.run_query(st, f"SELECT platform, post_id FROM posts WHERE member_id = {mid} LIMIT 3", None, {}))
    assert [s["member_id"] for s in got["stakeholders"]] == [str(mid)] and got["stakeholders"][0]["posts"]
    top = [r[0] for r in db("SELECT mep_id FROM public.platform_posts GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 3")]
    got, _ = run(sql_rows.run_query(st, "SELECT member_id, count(*) AS n FROM posts GROUP BY 1 ORDER BY n DESC, 1 LIMIT 3", None, {}))
    assert [s["member_id"] for s in got["stakeholders"]] == [str(i) for i in top]
    assert {r["member"] for r in got["table"]["rows"]} == {s["member"] for s in got["stakeholders"]}


def test_the_planner_is_told_the_panels_filters(st, busy):
    """Complex mode's planner reads who the panel is about ("this MEP": post-14 wrote name = 'this MEP', 21 Dec 2026)."""
    mid = busy[0]
    f = scope.merge_filters({"member_id": [str(mid)], "platform": ["X"], "date_from": "2026-01-01", "date_to": "2026-03-31"}, {})
    text = sql_rows.panel_text(st, f)
    assert f"{st.by_id[str(mid)]['name_en']} (member_id {mid})" in text and "platforms: X" in text and "2026-01-01 to 2026-03-31" in text
    assert sql_rows.panel_text(st, scope.merge_filters({}, {})) is None


def test_each_ask_tells_the_planner_which_steps_give_it():
    """The planner reads, per ask, the steps the check wants (one table: complex.serving; c-time-02 planned sql for "what
    commenters said" twice, 21 Dec 2026)."""
    said = {"capability": "material_search", "material": "comments"}
    assert cx.serving_text(said) == " (given by: a search step on comments)"
    assert cx.serving_text({"capability": "rows", "material": "comments"}) == " (given by: a sql step)"
    assert not cx.serves(said, [{"tool": "sql"}]) and cx.serves(said, [{"tool": "search", "material": "comments"}])
