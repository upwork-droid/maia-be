"""The whole retrieval pipeline on the local 5-MEP sample, for every question type: route -> scope -> strategies -> gate ->
the answer model's context. No paid calls: the routes are written here (the router is an AI call), the question vector is a
stored one, and the AI relevance check is off. Checks that each type runs on Postgres, that the gate drops nothing (a drop
means a path did not apply the scope), and that the context is EU (no Japan-only wording).

  ../.venv/bin/python -m pytest tests/test_pipeline.py -q      (needs maia-db/local_db.sh start + the sample loaded)
"""
import asyncio
import os
import re

import psycopg
import pytest

# the tests' own database (maia-db: bash local_db.sh test-db), never the real data: set here, whatever MAIA_DATABASE_URL says
URL = os.environ["MAIA_DATABASE_URL"] = os.environ.get("MAIA_TEST_DATABASE_URL", "postgresql://maia_read:local-read@localhost:5433/maia_test")
try:
    psycopg.connect(URL, connect_timeout=2).close()
except psycopg.OperationalError:
    pytest.skip("the tests' database isn't there (maia-db: bash local_db.sh start && bash local_db.sh test-db)", allow_module_level=True)

from app import prompts, retriever as R, router, store as ST   # noqa: E402
from app import config   # noqa: E402

config.TOPIC_JUDGE = False   # (also when another test file loaded the settings first)

JAPAN = re.compile(r"[぀-ヿ一-鿿]|\bJapan(?! Tobacco)|\bDiet\b|\bLDP\b|prefecture|Yahoo|¥|\byen\b|caucus", re.I)


@pytest.fixture(scope="module", autouse=True)
def no_relevance_check():
    """The relevance check is an AI call: off for these tests, on app.config (an environment setting would only hold if this file
    loaded the app first; tests/conftest.py)."""
    saved = config.TOPIC_JUDGE
    config.TOPIC_JUDGE = False
    yield
    config.TOPIC_JUDGE = saved


@pytest.fixture(scope="module")
def st():
    s = ST.Store()
    row = s.pool.rows("SELECT embedding::text AS v FROM api.cards_search WHERE embedding IS NOT NULL LIMIT 1")[0]
    vec = [float(x) for x in row["v"].strip("[]").split(",")]

    async def stored_vector(text):   # the question's vector: a stored one, no embedding call
        return vec
    s.embed_query = stored_vector
    return s


def route(st, query_type, **fields):
    r = {**router.empty_route("q"), "query_type": query_type, "by": "test", **fields}
    r["suggested_sources"] = r.get("suggested_sources") or router.DEFAULT_SOURCES.get(query_type, [])
    r["table"] = router.table_from_route(r.get("table"))
    return r


def run(st, r, filters=None):
    res = asyncio.run(R.retrieve(st, r, filters or {}, "auto"))
    context, sources = prompts.build_context(res, {m["member_id"]: m["people_index"] for m in st.members})
    return res, context


def big(st):
    return max(st.members, key=lambda m: m.get("comments_total") or 0)


CASES = {
    "overview": lambda st: route(st, "overview", member_ids=[big(st)["member_id"]]),
    "member_facts": lambda st: route(st, "member_facts", member_ids=[big(st)["member_id"]], sql_mode="member"),
    "public_opinion, critical": lambda st: route(st, "public_opinion", member_ids=[big(st)["member_id"]], sentiment=["critical"]),
    "public_opinion, LinkedIn": lambda st: route(st, "public_opinion", member_ids=[big(st)["member_id"]], platform=["LinkedIn"]),
    "comment_examples": lambda st: route(st, "comment_examples", member_ids=[big(st)["member_id"]]),
    "tobacco_position": lambda st: route(st, "tobacco_position", member_ids=[m["member_id"] for m in st.members], about_tobacco=True),
    "count by member state": lambda st: route(st, "count_rank", sql_mode="table",
                                              table={"target": "members", "metric": "count", "group_by": "member_state"}),
    "ranking by tobacco ties + evidence": lambda st: route(st, "count_rank", sql_mode="table", about_tobacco=True, explain_listed_members=True,
                                                           table={"target": "members", "metric": "list", "rank_by": "tie_score",
                                                                  "direction": "highest_first", "limit": 5}),
    "most Instagram posts": lambda st: route(st, "count_rank", sql_mode="table", platform=["Instagram"],
                                             table={"target": "members", "metric": "list", "rank_by": "posts", "direction": "highest_first"}),
    "topic search": lambda st: route(st, "topic_search", topic_keywords=["defence", "Ukraine", "war"]),
    "compare": lambda st: route(st, "compare", member_ids=[m["member_id"] for m in st.members[:2]]),
    "change over time": lambda st: route(st, "change_over_time", change={"measures": ["sentiment", "activity"], "a_from": None,
                                                                         "a_to": None, "b_from": None, "b_to": None, "direction": None}),
    "member state filter, opinion": lambda st: route(st, "public_opinion", member_state=[big(st)["member_state_name"]]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_question_types(st, name):
    res, context = run(st, CASES[name](st))
    assert not res.get("scope_drops"), res.get("scope_drops")   # the gate dropped nothing: every path applied the scope
    assert res.get("table") or res["passages"] or res["comments"] or res["members"], "nothing retrieved"
    assert context.strip()
    hit = JAPAN.search(context)
    assert not hit, f"Japan-only wording in the context: {context[max(0, hit.start() - 80): hit.end() + 80]!r}"


def test_platform_filter_holds(st):
    res, _ = run(st, CASES["public_opinion, LinkedIn"](st))
    plats = {p["md"].get("platform") for p in res["passages"] + res["comments"]} - {None}
    assert plats <= {"LinkedIn"}, plats


def test_stance_filter_holds(st):
    res, _ = run(st, CASES["public_opinion, critical"](st))
    assert {p["md"].get("sentiment") for p in res["comments"]} <= {"criticised", "mixed"}


# ---------------------------------------------------------------- the MEPs' own posts (source "posts")
def linkedin_mep(st):
    mid = st.q("SELECT member_id FROM platform_posts_search GROUP BY member_id ORDER BY count(*) DESC LIMIT 1")[0]["member_id"]
    return str(mid)


def platform_without_posts(st, mid):
    """A platform the data holds own posts on, none of them this member's (from the data: the sample grows platforms, as
    Instagram and TikTok did in December 2026)."""
    rows = st.q("SELECT DISTINCT platform FROM platform_posts_search WHERE platform NOT IN "
                "(SELECT platform FROM platform_posts_search WHERE member_id = ?) ORDER BY platform", [int(mid)])
    if not rows:
        pytest.skip(f"member {mid} has own posts on every platform in the sample")
    return rows[0]["platform"]


def own(items):
    return [p for p in items if p["md"].get("source") == "own_posts"]


def test_every_item_is_named(st):
    for name in ("overview", "public_opinion, critical", "topic search"):
        res, _ = run(st, CASES[name](st))
        for p in res["passages"] + res["comments"]:
            assert p["md"].get("name_en"), (name, p["id"])


def test_named_mep_gets_their_posts(st):
    mid = linkedin_mep(st)
    res, context = run(st, route(st, "overview", member_ids=[mid]))
    posts = own(res["passages"])
    assert {p["md"]["category"] for p in posts} >= {"post", "posts_about", "who_engages"}
    assert all(p["md"]["member_id"] == mid for p in posts) and "own_posts" in context
    assert not res.get("scope_drops")
    rows = {r["member_id"]: r for r in res["stakeholders"]}
    have = set(st.q("SELECT DISTINCT platform AS p FROM platform_posts_search WHERE member_id = ?", [int(mid)]) and
               [r["p"] for r in st.q("SELECT DISTINCT platform AS p FROM platform_posts_search WHERE member_id = ?", [int(mid)])])
    assert set(rows[mid]["posts"].split(", ")) <= have and rows[mid]["posts"]   # their own column in the sources table


def test_own_posts_rules(st):
    mid = linkedin_mep(st)
    assert not own(run(st, route(st, "overview", member_ids=[mid], sentiment=["critical"]))[0]["passages"])   # a stance is the commenters'
    none = platform_without_posts(st, mid)
    assert not own(run(st, route(st, "overview", member_ids=[mid], platform=[none]))[0]["passages"])   # a platform without own posts
    xonly = own(run(st, route(st, "overview", member_ids=[mid], platform=["X"]))[0]["passages"])
    assert all(p["md"]["platform"] == "X" for p in xonly)                                                       # one platform: only its posts
    res, _ = run(st, route(st, "overview", member_ids=[mid], date_from="2026-03-01", date_to="2026-06-30"))
    posts = own(res["passages"])
    assert posts and all(p["md"]["category"] == "post" and "2026-03-01" <= p["md"]["date"] <= "2026-06-30" for p in posts)
    only, _ = run(st, route(st, "overview", member_ids=[mid], point_type=["own_posts"]))
    assert only["passages"] and all(p["md"].get("source") == "own_posts" for p in only["passages"]) and not only["comments"]


def test_topic_words_find_posts(st):
    mid = linkedin_mep(st)
    word = st.q("SELECT document FROM platform_posts_search WHERE member_id = ? AND document ILIKE '%defen%' LIMIT 1", [int(mid)])
    if not word:
        pytest.skip("no post on defence in the sample")
    res, _ = run(st, route(st, "topic_search", topic_keywords=["defence", "defense"]))
    hits = [p for p in own(res["passages"]) if p["md"]["category"] == "post"]
    assert hits and all(re.search(r"defen[cs]e", p["text"], re.I) for p in hits if p.get("via") == "own posts" and p["distance"] is None)


def test_named_mep_gets_all_their_post_topics(st):
    """30 Nov: the topics of an MEP's own posts are records of their own (maia-db 021), as the dashboard shows them."""
    mid = st.q("SELECT member_id FROM post_topics_search GROUP BY member_id ORDER BY count(*) DESC LIMIT 1")[0]["member_id"]
    res, context = run(st, route(st, "overview", member_ids=[mid]))
    topics = [p for p in own(res["passages"]) if p["md"]["category"] == "post_topic"]
    assert len(topics) == st.q("SELECT count(*) AS n FROM post_topics_search WHERE member_id = ?", [mid])[0]["n"] > 0
    assert all(p["md"]["member_id"] == mid for p in topics) and not res.get("scope_drops")
    assert next(r for r in res["stakeholders"] if r["member_id"] == mid)["posts"]   # counted in "Own posts on"
    # a period: a topic covers the whole period, so it leaves (as a platform card does)
    dated, _ = run(st, route(st, "overview", member_ids=[mid], date_from="2026-03-01", date_to="2026-06-30"))
    assert not [p for p in own(dated["passages"]) if p["md"]["category"] == "post_topic"]


def test_topic_words_find_post_topics_and_their_posts(st):
    """A topic's words find the post topics that name it (label or description, never the MEP's name) on every platform; a
    Facebook / X topic found brings its own posts."""
    row = st.q("SELECT label, member_id FROM post_topics_search WHERE platform_key <> 'linkedin' AND posts > 2 ORDER BY posts DESC LIMIT 1")
    if not row:
        pytest.skip("no Facebook / X post topic in the sample")
    word = max(re.findall(r"[A-Za-z]{6,}", row[0]["label"]), key=len)
    res, _ = run(st, route(st, "topic_search", topic_keywords=[word.lower()]))
    topics = [p for p in own(res["passages"]) if p["md"]["category"] == "post_topic"]
    assert topics and all(re.search(word, p["text"].split("|", 2)[-1], re.I) for p in topics if p["distance"] is None)
    keys = {p["id"] for p in topics if p["md"]["platform_key"] != "linkedin"}
    under = [p for p in own(res["passages"]) if p["md"]["category"] == "post" and p["md"].get("topic_key") in keys]
    assert under, "a Facebook / X topic brings its posts"
    assert all(sum(1 for q in under if q["md"]["topic_key"] == k) <= R.TOPIC_POSTS for k in keys)


# ---------------------------------------------------------------- votes, country background, checked notes (step 4)
ADMIN = os.environ.get("MAIA_ADMIN_URL", "postgresql://postgres:maia-local@localhost:5433/maia_test")   # local only: a test note


def test_votes_table(st):
    f = R.build_scope(st, route(st, "count_rank"), {}, ["facts"]).f
    t = R.run_table(st, {"target": "votes", "metric": "count", "group_by": "position"}, f)
    got = {}
    for r in t["rows"]:   # no file named: one row per file and position (28 Nov), added up here
        got[r["position"]] = got.get(r["position"], 0) + r["n"]
    assert got == {r["position"]: r["n"] for r in st.q("SELECT position, count(*) AS n FROM votes GROUP BY 1")}
    refused = R.run_table(st, {"target": "votes", "metric": "count"}, R.build_scope(st, route(st, "count_rank", platform=["X"]), {}, ["facts"]).f)
    assert "platform" in refused["not_applied"]   # a vote has no platform: the table is refused, never shown unfiltered


def test_votes_in_the_record(st):
    voter = st.q("SELECT member_id FROM votes GROUP BY member_id ORDER BY count(*) DESC LIMIT 1")[0]["member_id"]
    assert "Votes on tobacco files (" in R.member_context(st, voter, f={})["text"]
    other = next(m for m in st.members if m["member_state_name"] not in R.INST["searched_countries"])
    assert "not collected for this member's country" in R.member_context(st, other["member_id"], f={})["text"]


def test_country_background(st):
    m = big(st)
    res, context = run(st, route(st, "overview", member_ids=[m["member_id"]]))
    assert res["country_facts"] and {f["section"] for f in res["country_facts"]} <= {"politics", "languages"}   # not about tobacco
    assert "[C] Country background" in context and m["member_state_name"] in context
    res, context = run(st, route(st, "tobacco_position", member_ids=[m["member_id"]], about_tobacco=True))
    sections = {f["section"] for f in res["country_facts"]}
    assert "laws" in sections and any(f["code"] == "EU" for f in res["country_facts"])   # tobacco: the laws and EU vs national law
    _, sources = prompts.build_context(res, {})
    assert any(s["kind"] == "country" and s["source_url"] for s in sources)


def test_checked_notes(st):
    m = big(st)
    with psycopg.connect(ADMIN, autocommit=True) as conn:
        conn.execute("INSERT INTO edge_cases (case_id, mep_id, applies_to, match_terms, note) VALUES "
                     "('test-note', NULL, 'topic', ARRAY['snus'], 'TEST NOTE: snus is legal only in Sweden.')")
    try:
        res, context = run(st, route(st, "topic_search", standalone_question="What do MEPs say about snus?", topic_keywords=["snus"]))
        assert "TEST NOTE" in context
        res, context = run(st, route(st, "overview", member_ids=[m["member_id"]]))
        assert "TEST NOTE" not in context   # not its words, not its MEP
    finally:
        with psycopg.connect(ADMIN, autocommit=True) as conn:
            conn.execute("DELETE FROM edge_cases WHERE case_id = 'test-note'")


def test_specific_comments_first(st):
    _, vec = None, None
    row = st.pool.rows("SELECT embedding::text AS v FROM api.comments_search WHERE tag_kind = 'P' LIMIT 1")[0]
    vec = [float(x) for x in row["v"].strip("[]").split(",")]
    got = R._query(st, R.COMMENTS, vec, {"member_id": {"$in": [m["member_id"] for m in st.members]}}, 30)
    keys = [p["distance"] + (0 if p["md"].get("tag_kind") == "S" else R.config.SPECIFIC_FIRST) for p in got]
    assert keys == sorted(keys) and {p["md"].get("tag_kind") for p in got} & {"S"}


# ---------------------------------------------------------------- averages per group and more measures beside a list (30 Nov)
def test_average_per_group(st):
    """metric avg: each MEP counts once, those without a value are left out and counted (with_<measure>); the numbers are SQL's."""
    t = R.run_table(st, {"target": "members", "metric": "avg", "group_by": "gender", "order_by": "pct_critical", "ranked": True, "desc": True}, {})
    want = {r["g"]: (r["a"], r["w"], r["n"]) for r in st.pool.rows(
        "SELECT gender AS g, ROUND(AVG(pct_critical)::numeric, 1) AS a, COUNT(pct_critical) AS w, COUNT(*) AS n FROM members GROUP BY gender")}
    assert {r["gender"]: (r["avg_pct_critical"], r["with_pct_critical"], r["members"]) for r in t["rows"]} == want
    assert "each MEP counts once" in t["description"]
    whole = R.run_table(st, {"target": "members", "metric": "avg", "order_by": "age"}, {})["rows"][0]
    assert (whole["avg_age"], whole["with_age"]) == tuple(st.pool.rows("SELECT ROUND(AVG(age)::numeric, 1) AS a, COUNT(age) AS w FROM members")[0].values())


def test_average_never_over_votes(st):
    """An average over vote rows would count an MEP once per vote and lose the vote's filters: a count of the votes instead."""
    t = R.run_table(st, {"target": "votes", "metric": "avg", "group_by": "position", "order_by": "age"}, {})
    assert t["description"].startswith("grouped by position over votes") and all("avg_age" not in r for r in t["rows"])


def test_list_shows_more_measures(st):
    """also_show: more member measures beside each MEP of a list, as SQL gives them."""
    t = R.run_table(st, {"target": "members", "metric": "list", "order_by": "comments_total", "ranked": True, "desc": True,
                         "also_show": ["pct_critical", "evidence_items"]}, {})
    assert {"comments_total", "pct_critical", "evidence_items"} <= set(t["columns"])
    sql = {r["name_en"]: (r["pct_critical"], r["evidence_items"]) for r in st.pool.rows("SELECT name_en, pct_critical, tobacco_evidence_items AS evidence_items FROM members")}
    assert all((r["pct_critical"], r["evidence_items"]) == sql[r["name_en"]] for r in t["rows"])
