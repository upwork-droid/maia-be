"""The post deep dive (app/skills/post, maia-db 023; 17 Dec 2026), on the tests' database: no AI calls (the planner and the
embedding are stubbed). Every expected number is counted here by its own SQL, never taken from the code under test; the posts
are picked from the data, so no MEP is named."""
import asyncio
import hashlib
import json
import os
import time

import psycopg
import pytest

from conftest import meps_rows

URL = os.environ["MAIA_DATABASE_URL"] = os.environ.get("MAIA_TEST_DATABASE_URL", "postgresql://maia_read:local-read@localhost:5433/maia_test")
try:
    psycopg.connect(URL, connect_timeout=2).close()
except psycopg.OperationalError:
    pytest.skip("the tests' database isn't there (maia-db: bash local_db.sh start && bash local_db.sh test-db)", allow_module_level=True)

from app import answer_cache, llm, main, router, skills, store as ST   # noqa: E402
from app.route import asks as route_asks   # noqa: E402
from app.skills.post import POST, dive, find, sql, summary   # noqa: E402
from app.skills.post import skill as post_skill   # noqa: E402

NULLS = {"text": None, "theme": None, "reception": None, "date_from": None, "date_to": None, "min_likes": None}


@pytest.fixture(scope="module")
def st():
    s = ST.Store()

    async def embed(text):   # (no paid call: a fixed vector; the word match still finds by the words)
        return [0.01] * 1024
    s.embed_query = embed
    main.STATE["store"], main.STATE["people_index"] = s, {}
    return s


@pytest.fixture(scope="module")
def db():
    with psycopg.connect(URL) as c:
        yield lambda sql_, p=(): c.execute(meps_rows(sql_), p).fetchall()


@pytest.fixture(scope="module")
def big(db):
    """The post (not Facebook: its comments carry times) with the most comments, and its record."""
    pl, pid, n = db("SELECT platform, post_id, count(*) FROM public.comments WHERE platform <> 'facebook' GROUP BY 1, 2 "
                    "ORDER BY 3 DESC, 2 LIMIT 1")[0]
    return pl, pid, n


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- finding the post from its link (maia-db api.post_lookup)
@pytest.mark.parametrize("platform", ["x", "instagram", "tiktok", "linkedin", "facebook"])
def test_a_stored_posts_link_finds_it_whatever_it_carries(st, db, platform):
    rows_ = db("SELECT s.post_id, s.url FROM public.posts s WHERE s.platform = %s AND EXISTS (SELECT 1 FROM public.comments c "
               "WHERE c.platform = s.platform AND c.post_id = replace(s.post_id, 'urn:li:activity:', '')) ORDER BY 1 LIMIT 3", [platform])
    assert rows_, f"no {platform} post with comments in the test data"
    for post_id, url in rows_:
        want = post_id.removeprefix("urn:li:activity:")
        for link in (url, url + "?utm_source=share&igsh=abc", url.replace("https://www.", "https://m.") + "/"):
            found, why = find.lookup(st, link)
            assert [(p, i) for p, i, _ in found] == [(platform, want)], (link, why)


def test_a_facebook_share_link_names_no_post_and_says_so(st):
    for link in ("https://www.facebook.com/share/p/1AbCdEfGh/", "https://fb.watch/abcDEF/"):
        found, why = find.lookup(st, link)
        assert not found and why == "share_link"


def test_an_unknown_or_unreadable_link_says_why(st, db):
    top = db("SELECT max(post_id::numeric) FROM public.posts WHERE platform = 'x'")[0][0]
    assert find.lookup(st, f"https://x.com/someone/status/{int(top) + 1}") == ([], "not_found")
    assert find.lookup(st, "https://example.com/a/b") == ([], "unread")


def test_links_are_read_from_the_question_without_trailing_punctuation():
    q = "What do people say under https://x.com/a/status/123?s=20. And (https://www.instagram.com/p/AbC_1/)!"
    assert find.links(q, {}) == ["https://x.com/a/status/123?s=20", "https://www.instagram.com/p/AbC_1/"]
    assert find.links("this one", {"post_link": "https://x.com/a/status/1"}) == ["https://x.com/a/status/1"]


def test_a_linkedin_post_is_loaded_with_its_record_and_words(st, db):
    pid = db("SELECT replace(s.post_id, 'urn:li:activity:', '') FROM public.posts s JOIN public.platform_posts p ON p.platform = "
             "s.platform AND p.post_id = replace(s.post_id, 'urn:li:activity:', '') WHERE s.platform = 'linkedin' AND EXISTS (SELECT 1 "
             "FROM public.comments c WHERE c.platform = 'linkedin' AND c.post_id = p.post_id) LIMIT 1")[0][0]
    p = find.load(st, "linkedin", pid, "id")
    listed, words, stored = db("SELECT s.comments, p.text_en, (SELECT count(*) FROM public.comments c WHERE c.platform = 'linkedin' "
                               "AND c.post_id = %s) FROM public.posts s JOIN public.platform_posts p ON p.platform = s.platform "
                               "AND p.post_id = %s WHERE s.platform = 'linkedin' AND s.post_id = %s",
                               [pid, pid, "urn:li:activity:" + pid])[0]
    assert (p.listed, p.text, p.stored, p.has_record) == (listed, words, stored, True)


def test_a_facebook_reel_has_its_comments_whichever_of_its_two_ids_finds_it(st, db):
    """(28 Dec 2026: the posts table has the page's post id, the comments the reel's number: the deep dive said MAIA held none.)"""
    got = db("SELECT s.post_id, r.id, s.url, s.comments, (SELECT count(*) FROM public.comments c WHERE c.platform = 'facebook' AND "
             "c.post_id = r.id) FROM public.posts s, LATERAL (SELECT substring(s.url from '/reel/([0-9]+)') AS id) r WHERE "
             "s.platform = 'facebook' AND r.id <> s.post_id ORDER BY 5 DESC, 1 LIMIT 5")
    assert got and all(n for *_, n in got), "no reel with comments in the test data"
    for record, reel, url, listed, n in got:
        for link in (url, url + "?mibextid=abc", f"https://www.facebook.com/watch?v={reel}"):
            assert [(p, i) for p, i, _ in find.lookup(st, link)[0]] == [("facebook", reel)], link
        for pid in (record, reel):   # (a source and the post search carry the record's id, the comments the reel's)
            p = find.load(st, "facebook", pid, "id")
            assert (p.post_id, p.url, p.listed, p.stored, p.has_record) == (reel, url, listed, n, True)
        assert {r[0] for r in db("SELECT DISTINCT post_url FROM api.comments_search WHERE platform_key = 'facebook' AND post_id = %s",
                                 [reel])} == {url}, "its comments link to it"


def test_facebook_comments_find_their_post(db):
    """The whole sample: a comment without a post is the exception, for each MEP whose posts are a full delivery (one test MEP's posts
    table holds a dozen posts for hundreds with comments: no id can match those)."""
    held, lost = db("WITH full_ AS (SELECT s.mep_id FROM public.posts s WHERE s.platform = 'facebook' GROUP BY 1 HAVING count(*) >= "
                    "(SELECT count(DISTINCT c.post_id) FROM public.comments c WHERE c.platform = 'facebook' AND c.mep_id = s.mep_id)) "
                    "SELECT count(*), count(*) FILTER (WHERE NOT EXISTS (SELECT 1 FROM public.posts s WHERE s.platform = c.platform AND "
                    "api.comments_post_id(s.platform, s.post_id, s.url) = c.post_id)) FROM public.comments c WHERE c.platform = 'facebook' "
                    "AND c.mep_id IN (SELECT mep_id FROM full_)")[0]
    assert held and lost < held / 100, f"{lost} of {held} Facebook comments have no post"
    assert not db("SELECT 1 FROM public.posts GROUP BY platform, api.comments_post_id(platform, post_id, url) HAVING count(*) > 1"), \
        "one id names one post"


# ---------------------------------------------------------------- the summary: every number from its own SQL
def test_the_summary_counts_reception_as_the_dashboard_does(st, db, big):
    pl, pid, n = big
    p = find.load(st, pl, pid, "id")
    parts = summary.pack(st, p, {})
    table = next(r["res"]["table"] for r in parts if r["part"]["question"].startswith("How commenters"))
    got = {r["reception"]: r["comments on this post"] for r in table["rows"]}
    want = dict(db("SELECT CASE t.sentiment WHEN 'praised' THEN 'supportive' WHEN 'criticised' THEN 'critical' ELSE t.sentiment END, "
                   "count(*) FROM public.comments c JOIN api.themes t ON t.theme_key = c.theme_key WHERE c.platform = %s AND "
                   "c.post_id = %s GROUP BY 1", [pl, pid]))
    assert {k: v for k, v in got.items() if v} == want
    usual = db("SELECT pct_supportive, pct_neutral, pct_mixed, pct_critical FROM api.members m JOIN public.comments c ON "
               "c.mep_id::text = m.member_id WHERE c.platform = %s AND c.post_id = %s LIMIT 1", [pl, pid])[0]
    assert [r[[k for k in r if k.startswith("% usually")][0]] for r in table["rows"]] == list(usual)


def test_the_summary_themes_add_up_to_the_posts_themed_comments(st, db, big):
    pl, pid, _ = big
    parts = summary.pack(st, find.load(st, pl, pid, "id"), {})
    table = next(r["res"]["table"] for r in parts if r["part"]["question"].startswith("What the comments"))
    want = db("SELECT t.label, count(*) FROM public.comments c JOIN public.themes t ON t.theme_key = c.theme_key WHERE c.platform = %s "
              "AND c.post_id = %s GROUP BY 1", [pl, pid])
    assert sorted((r["theme"], r["comments on this post"]) for r in table["rows"]) == sorted(want)


def test_the_summary_quotes_the_most_liked_and_states_coverage(st, db, big):
    pl, pid, n = big
    p = find.load(st, pl, pid, "id")
    parts = summary.pack(st, p, {})
    quoted = {c["id"].split(":")[-1] for r in parts for c in r["res"]["comments"]}
    top = {r[0] for r in db("SELECT comment_key FROM public.comments WHERE platform = %s AND post_id = %s ORDER BY likes DESC "
                            "LIMIT 3", [pl, pid])
           if db("SELECT count(*) FROM public.comments WHERE platform = %s AND post_id = %s AND likes > (SELECT likes FROM "
                 "public.comments WHERE comment_key = %s AND platform = %s AND post_id = %s)", [pl, pid, r[0], pl, pid])[0][0] < 3}
    assert top <= quoted, "the most-liked comments are quoted"
    assert f"MAIA holds {n:,} comment" in parts[0]["res"]["coverage_note"]


def test_repeated_texts_count_the_copies_beyond_the_first(st, db, big):
    pl, pid, _ = big
    texts, copies = db("SELECT count(*) FILTER (WHERE repeat_copies > 1), coalesce(sum(repeat_copies - 1) FILTER (WHERE "
                       "repeat_copies > 1), 0) FROM public.comments WHERE platform = %s AND post_id = %s", [pl, pid])[0]
    timing = summary.section_timing(st, find.load(st, pl, pid, "id"))
    note = (timing or {}).get("res", {}).get("coverage_note") or ""
    assert (f"{texts:,} of these comment texts" in note and f"({copies:,} further copies" in note) if texts else "None of these" in note


def test_a_post_with_no_repeated_texts_says_so(st, db):
    """(local test, 17 Dec 2026: the answer said "the findings do not show which texts were posted more than once")"""
    pl, pid = db("SELECT platform, post_id FROM public.comments WHERE platform <> 'facebook' GROUP BY 1, 2 HAVING max(repeat_copies) <= 1 "
                 "ORDER BY count(*) DESC, 2 LIMIT 1")[0]
    note = summary.section_timing(st, find.load(st, pl, pid, "id"))["res"]["coverage_note"]
    assert note.startswith("None of these comment texts was posted more than once")


def test_a_post_with_few_comments_gets_them_whole_and_no_shares(st, db):
    pl, pid, n = db("SELECT platform, post_id, count(*) FROM public.comments GROUP BY 1, 2 HAVING count(*) BETWEEN 2 AND %s "
                    "ORDER BY 3 DESC, 2 LIMIT 1", [summary.FEW])[0]
    parts = summary.pack(st, find.load(st, pl, pid, "id"), {})
    assert not any(r["res"]["table"] for r in parts), "no shares of a handful"
    assert sum(len(r["res"]["comments"]) for r in parts) == n


def test_facebook_comment_times_are_not_claimed(st, db):
    pid = db("SELECT post_id FROM public.comments WHERE platform = 'facebook' GROUP BY 1 HAVING count(*) > %s ORDER BY count(*) DESC "
             "LIMIT 1", [summary.FEW])[0][0]
    timing = summary.section_timing(st, find.load(st, "facebook", pid, "id"))
    assert timing is not None and not timing["res"]["table"] and "keeps no time" in timing["res"]["limits"][0]


# (the sql tool, now over all of MAIA's data: tests/test_sql_rows.py)


# ---------------------------------------------------------------- the plan: checked, sent back once, references wait
def _step(sid, tool, **kw):
    base = {"count": {"by": ["theme"], "sort": "count", **NULLS}, "comments": {"sort": "likes", **NULLS}, "sql": {"query": "SELECT 1", "meaning": None}}
    return {"id": sid, "tool": tool, **base[tool], **kw}


def test_the_plan_check_says_what_cant_run():
    plan = [_step("s1", "count", by=["reception"]), _step("s2", "comments", theme="s1.top"), _step("s3", "comments", theme="s9.top"),
            _step("s4", "comments", sort="relevance"), _step("s5", "sql", query="DROP TABLE comments"), {"id": "s5", "tool": "nope"}]
    got = " | ".join(dive.check(plan))
    for want in ("step 2 (s2): s1.top: only a count by theme makes .top", "step 3 (s3): s9.top names no earlier step",
                 "step 4 (s4): sort relevance needs text", "step 5 (s5): only a SELECT can run", "step 6 (s5): each step needs its own id",
                 "unknown tool nope"):
        assert want in got
    assert dive.check([_step("s1", "count"), _step("s2", "comments", theme="s1.top:2")]) == []


def test_the_planner_reads_each_tool_from_its_own_file(st):
    p = find.Post(platform="x", post_id="1", member_id="1", name="Erika Muster", listed=10, stored=8)
    text = dive.system(p)
    for t in dive.TOOL_LIST:
        assert t.description in text and t.description.startswith(t.name + " (")
        assert t.run.__module__ == f"app.skills.post.{t.name}"
    schema = dive.plan_schema(st)["properties"]["steps"]["items"]["anyOf"]
    assert [s["properties"]["tool"]["enum"] for s in schema] == [[t.name] for t in dive.TOOL_LIST]
    for s, t in zip(schema, dive.TOOL_LIST):
        assert set(s["properties"]) == {"id", "tool"} | set(t.fields), "a step has only its own tool's settings"


def _turn(st, q, rt, post=None, progress=None):
    body = main.ChatIn(question=q, post=post)
    return skills.Turn(body=body, question=q, rt=rt, history=[], store=st, ticked="auto", user_filters={}, timings={},
                       t0=time.perf_counter(), may_split=True, pieces=[], trace={}, kit=main._kit(), progress=progress)


def test_a_specific_question_is_planned_and_top_hands_on_the_theme(st, db, big, monkeypatch):
    pl, pid, _ = big
    first_bad = [_step("s1", "count", sort="likes"), _step("s2", "comments", theme="s1.top"), _step("s3", "comments", theme="s7.top")]
    good = [_step("s1", "count", sort="likes"), _step("s2", "comments", theme="s1.top"),
            _step("s3", "sql", query=f"SELECT text_en, repeat_copies FROM comments WHERE platform = '{pl}' AND post_id = '{pid}' "
                                     "AND repeat_copies > 1")]
    sent = []

    async def plan(msgs, schema, name="route", **kw):
        sent.append(msgs)
        return {"steps": first_bad if len(sent) == 1 else good}
    monkeypatch.setattr(llm, "complete_json", plan)
    q = "Which theme got the most likes, and what did they say? Any repeated comments?"
    events = []
    turn = _turn(st, q, {"about_one_post": "specific", "asks": [{"text": q, "about_post": True}]}, {"platform": pl, "post_id": pid},
                 events.append)
    meta, fixed, msgs, _ = run(POST.run(turn))
    assert len(sent) == 2 and "s7.top names no earlier step" in sent[1][-1]["content"], "sent back once, with the reason"
    top = db("SELECT t.label FROM public.comments c JOIN public.themes t ON t.theme_key = c.theme_key WHERE c.platform = %s AND "
             "c.post_id = %s GROUP BY 1 ORDER BY sum(coalesce(c.likes, 0)) DESC, count(*) DESC LIMIT 1", [pl, pid])[0][0]
    s2 = next(x for x in meta["search_steps"] if x["id"] == "s2")
    assert f"theme {top}" in s2["text"], "s1.top is the theme with the most likes"
    n = db("SELECT count(*) FROM public.comments c JOIN public.themes t ON t.theme_key = c.theme_key WHERE c.platform = %s AND "
           "c.post_id = %s AND t.label = %s", [pl, pid, top])[0][0]
    assert s2["result"].startswith(f"{n:,} match")
    assert [x["id"] for x in meta["search_steps"]] == ["find", "s1", "s2", "s3"]
    assert meta["post"]["ref"] == {"platform": pl, "post_id": pid} and meta["plan_checks"]["sent_back"]
    assert meta["stakeholders"], "a specific answer has its sources table (the post and the comments quoted)"
    assert [e["kind"] for e in events][0] == "plan"


# ---------------------------------------------------------------- the skill: when it applies, which post, what it sets aside
def test_the_post_skill_is_asked_first_and_only_on_a_post_question():
    assert skills.SKILLS[0] is POST
    assert POST.applies(skills.Turn(body=None, question="q", rt={"about_one_post": "overview"}, history=[], store=None, ticked="auto",
                                    user_filters={}, timings={}, t0=0, may_split=True))
    assert not POST.applies(skills.Turn(body=None, question="q", rt={"about_one_post": None}, history=[], store=None, ticked="auto",
                                        user_filters={}, timings={}, t0=0, may_split=True))


def test_a_share_link_asks_which_post_and_never_guesses(st):
    turn = _turn(st, "what about https://www.facebook.com/share/p/1AbC/", {"about_one_post": "overview", "asks": []})
    meta, fixed, msgs, _ = run(POST.run(turn))
    assert msgs is None and fixed.startswith(find.WHY["share_link"]) and meta["result_shape"] == "post_choice"


def test_a_description_offers_the_members_posts_to_pick(st, db, big):
    mid = db("SELECT mep_id::text FROM public.comments WHERE platform = %s AND post_id = %s LIMIT 1", [big[0], big[1]])[0][0]
    turn = _turn(st, "her post about the fires", {"about_one_post": "overview", "asks": [], "member_ids": [mid],
                                                 "standalone_question": "her post about the fires"})
    meta, fixed, msgs, _ = run(POST.run(turn))
    cards = meta["post_choices"]
    assert 0 < len(cards) <= find.CANDIDATES and all(c["member_id"] == mid for c in cards)
    assert fixed.endswith(post_skill.PICK)


def test_an_ask_not_about_the_post_is_said_not_answered(st, big):
    rt = {"about_one_post": "overview", "asks": [{"text": "what's in the comments?", "about_post": True},
                                                 {"text": "how did the Greens vote on the excise?", "about_post": False}]}
    meta, fixed, msgs, _ = run(POST.run(_turn(st, "x", rt, {"platform": big[0], "post_id": big[1]})))
    assert "isn't about the post: \"how did the Greens vote on the excise?\"" in msgs[-1]["content"]
    rt["asks"][1]["about_post"] = rt["asks"][0]["about_post"] = False   # a reading that contradicts itself: nothing set aside
    meta, fixed, msgs, _ = run(POST.run(_turn(st, "x", rt, {"platform": big[0], "post_id": big[1]})))
    assert "isn't about the post" not in msgs[-1]["content"]


# ---------------------------------------------------------------- the router, the request and the cache
def test_each_ask_says_whether_it_is_about_the_post(st):
    props = router.schema(st.enums)["properties"]["asks"]["items"]
    assert "about_post" in props["required"]
    assert route_asks.checked({"text": "x", "about_post": True}, 0, "x")["about_post"] is True
    assert route_asks.checked({"text": "x"}, 0, "x")["about_post"] is False


def test_the_cache_key_is_unchanged_without_a_post_and_differs_with_one():
    plain = main.ChatIn(question="What do people say?")
    on = main.ChatIn(question="What do people say?", post={"platform": "x", "post_id": "1"})
    other = main.ChatIn(question="What do people say?", post={"platform": "x", "post_id": "2"})
    assert len({answer_cache.key(b, "v1") for b in (plain, on, other)}) == 3
    # the answers kept before 17 Dec keep their keys: the key as it was built then
    before = json.dumps({"q": "what do people say", "sources": "auto", "filters": plain.filters.model_dump(), "ignore": [],
                         "member_from": None, "data": "v1"}, sort_keys=True, default=str)
    assert answer_cache.key(plain, "v1") == hashlib.sha256(before.encode()).hexdigest()


def test_the_router_is_told_about_the_post_the_chat_is_on(st, big, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "CHAT_MODEL", "stub-model")
    seen = {}

    async def fake(question, history, store, note=None, post_note=None):
        seen["note"] = post_note
        return {**router.empty_route(question), "query_type": "out_of_scope"}
    monkeypatch.setattr(router, "llm_route", fake)
    try:
        run(main.prepare(main.ChatIn(question="and the critics?", post={"platform": big[0], "post_id": big[1]})))
    except Exception:   # noqa: BLE001 - only the reading matters here
        pass
    assert seen["note"] and "ONE post" in seen["note"]
    seen.clear()
    try:
        run(main.prepare(main.ChatIn(question="and the critics?")))
    except Exception:   # noqa: BLE001
        pass
    assert seen.get("note") is None


# ---------------------------------------------------------------- "+N similar": the other copies, never the comment itself
def test_similar_counts_only_the_other_copies(st, db):
    from app import prompts
    from app.shared import COMMENTS
    ids = [r[0] for r in db("(SELECT member_id || ':' || platform_key || ':' || comment_key FROM api.comments_search WHERE similar_count = 1 "
                            "LIMIT 1) UNION ALL (SELECT member_id || ':' || platform_key || ':' || comment_key FROM api.comments_search "
                            "WHERE similar_count > 1 ORDER BY similar_count DESC LIMIT 1)")]
    got = st.cols[COMMENTS].get(ids=ids, include=["documents", "metadatas"])
    once, repeated = ({"kind": "comment", "id": i, "text": d, "md": m, "distance": None} for i, d, m in zip(got["ids"], got["documents"], got["metadatas"]))
    copies = repeated["md"]["similar_count"]
    ctx, srcs = prompts.build_context({**summary.blank(comments=[once, repeated])}, {})
    assert "similar" not in ctx.split("\n\n")[0], "a comment posted once has no similar ones"
    assert f"+{copies - 1} similar" in ctx and [s["similar_count"] for s in srcs] == [0, copies - 1]


def test_a_count_by_reception_states_the_zeros(st, db, big):
    from types import SimpleNamespace
    from app.skills.post import count, rows
    pl, pid, _ = big
    p = find.load(st, pl, pid, "id")
    got = dict(db("SELECT CASE t.sentiment WHEN 'praised' THEN 'supportive' WHEN 'criticised' THEN 'critical' ELSE t.sentiment END, "
                  "count(*) FROM public.comments c JOIN api.themes t ON t.theme_key = c.theme_key WHERE c.platform = %s AND "
                  "c.post_id = %s GROUP BY 1", [pl, pid]))
    added = {}
    ctx = SimpleNamespace(store=st, post=p, themes=rows.themes_of(st, p), made={}, embed=st.embed_query, fetch=lambda ids: [],
                          add=lambda k, s, heading, **res: added.update(res))
    run(count.run(ctx, 1, _step("s1", "count", by=["day", "reception"])))
    assert {w: added["table"]["totals"][f"{w} comments"] for w in rows.RECEPTION} == {w: got.get(w, 0) for w in rows.RECEPTION}


def test_a_description_searches_the_member_ticked_in_the_filter(st, db, big):
    mid = db("SELECT mep_id::text FROM public.comments WHERE platform = %s AND post_id = %s LIMIT 1", [big[0], big[1]])[0][0]
    turn = _turn(st, "her post about the fires", {"about_one_post": "overview", "asks": [], "member_ids": [],
                                                 "standalone_question": "her post about the fires"})
    turn.user_filters = {"member_id": [mid]}
    meta, fixed, msgs, _ = run(POST.run(turn))
    assert meta["post_choices"] and all(c["member_id"] == mid for c in meta["post_choices"])


# ---------------------------------------------------------------- links in answers come from the data (answer.check_links)
SRC = [{"n": 1, "post_url": "https://x.com/someone/status/111"}, {"n": 2, "post_url": None},
       {"n": 3, "post_url": "https://www.facebook.com/a/posts/9 | https://www.facebook.com/b"}]


def test_a_post_mark_is_kept_only_where_the_data_has_the_posts_link():
    from app import answer
    out = answer.check_links("On X [post 1], then [Post 2], and on Facebook [post 3]; a ghost [post 9].", SRC)
    assert out == "On X [post 1], then, and on Facebook [post 3]; a ghost."


def test_web_addresses_the_answer_writes_are_removed():
    """(local test, 17 Dec 2026: "[Open post](https://t.co/…)" copied from the post's own text)"""
    from app import answer
    out = answer.check_links("- X, 31 August 2026. Fuel taxes must fall. [Open post](https://t.co/aQqSKKj3fk)\n"
                             "- See https://t.co/xyz and www.example.org/page.\n"
                             "- Linked right: [the post](https://x.com/someone/status/111/)", SRC)
    assert "http" not in out and "www." not in out and "t.co" not in out and "Open post" not in out
    assert out.splitlines() == ["- X, 31 August 2026. Fuel taxes must fall.", "- See and.", "- Linked right: [post 1]"]


def test_an_answer_without_links_is_left_exactly_as_written():
    from app import answer
    text = "## Summary\n\n  - indented point  with spaces\n| a | b |\n|---|---|\n| 1 | 2 |"
    assert answer.check_links(text, SRC) == text


def test_earlier_answers_reach_the_model_without_their_post_marks():
    from app import answer
    hist = [{"role": "user", "content": "posts on fuel?"}, {"role": "assistant", "content": "On X [post 4], he writes about fuel."}]
    msgs = answer.messages("and the next?", hist, {}, {"query_type": "text", "missing_sources": [], "shape": None}, "ctx")
    assert all("[post" not in m["content"] for m in msgs[1:])


def test_the_terminal_shows_a_post_mark_as_its_link():
    from app import prompts
    assert prompts.label_citations("He writes [post 1].", SRC) == "He writes (post: https://x.com/someone/status/111)."


# ---------------------------------------------------------------- a follow-up picks a post an earlier answer linked (shared.earlier_posts)
def _hist():
    return [{"role": "user", "content": "her posts on fuel?"},
            {"role": "assistant", "content": "Fuel taxes. On X on 17 September [post 4]. Petition. On Facebook [post 9].",
             "posts": [{"n": 4, "platform": "x", "post_id": "111", "member": "Erika MUSTERFRAU", "date": "2026-09-17", "words": "Cut VAT on fuel"},
                       {"n": 9, "platform": "facebook", "post_id": "222", "member": "Erika MUSTERFRAU", "date": "2026-05-12", "words": "Sign the petition"}]},
            {"role": "user", "content": "and on farming?"},
            {"role": "assistant", "content": "Farming. On X [post 2], and again [post 7].",
             "posts": [{"n": 2, "platform": "x", "post_id": "333", "member": "Erika MUSTERFRAU", "date": "2026-03-01", "words": "Farmers"},
                       {"n": 7, "platform": "x", "post_id": "111", "member": "Erika MUSTERFRAU", "date": "2026-09-17", "words": "Cut VAT on fuel"}]}]


def test_the_conversations_posts_are_listed_newest_answer_first_each_once():
    from app import shared
    got = shared.earlier_posts(_hist())
    assert [(p["label"], p["post_id"]) for p in got] == [("P1", "333"), ("P2", "111"), ("P3", "222")]
    assert got[1]["marks"] == [(3, 7), (1, 4)]   # linked in both answers: each answer's mark names it
    assert shared.post_labels(got) == {3: {"2": "P1", "7": "P2"}, 1: {"4": "P2", "9": "P3"}}
    assert shared.find_earlier_post(_hist(), "P3")["post_id"] == "222" and shared.find_earlier_post(_hist(), "P9") is None


def test_the_router_reads_the_posts_by_their_labels(st, monkeypatch):
    seen = {}

    async def fake(msgs, schema, *a, **k):
        seen["msgs"], seen["schema"] = msgs, schema
        return {"query_type": "overview", "about_one_post": "overview", "earlier_post": "P3"}
    monkeypatch.setattr(llm, "complete_json", fake)
    out = run(router.llm_route("the petition one", _hist(), st))
    assert out["earlier_post"] == "P3"
    prop = seen["schema"]["properties"]["earlier_post"]
    assert "earlier_post" in seen["schema"]["required"] and ["P1", "P2", "P3"] in [x.get("enum") for x in prop.get("anyOf", [prop])]
    text = "\n".join(m["content"] for m in seen["msgs"])
    assert "P3 = Erika MUSTERFRAU · Facebook · 2026-05-12: Sign the petition" in text
    assert "On X on 17 September [P2]" in text and "again [P2]" in text and "[post" not in text
    # no posts in the conversation: no such field, nothing said
    run(router.llm_route("the petition one", [], st))
    assert "earlier_post" not in seen["schema"]["properties"]


@pytest.mark.parametrize("ask, label, kept", [("overview", "P2", "P2"), ("overview", "P9", None), (None, "P2", None)])
def test_the_reading_keeps_only_a_label_the_conversation_has(st, monkeypatch, ask, label, kept):
    async def fake(question, history, store, note=None, post_note=None):
        return {**router.empty_route(question), "query_type": "overview", "about_one_post": ask, "earlier_post": label}
    monkeypatch.setattr(router, "llm_route", fake)
    assert run(router.route("that one", _hist(), st))["earlier_post"] == kept


def _posts_of_one_member(db, big):
    mid = db("SELECT mep_id::text FROM public.comments WHERE platform = %s AND post_id = %s LIMIT 1", [big[0], big[1]])[0][0]
    other = db("SELECT platform, post_id FROM public.comments WHERE mep_id::text = %s AND NOT (platform = %s AND post_id = %s) "
               "GROUP BY 1, 2 ORDER BY count(*) DESC LIMIT 1", [mid, big[0], big[1]])[0]
    hist = [{"role": "user", "content": "her posts?"},
            {"role": "assistant", "content": "One [post 1], another [post 2].",
             "posts": [{"n": 1, "platform": big[0], "post_id": big[1]}, {"n": 2, "platform": other[0], "post_id": other[1]}]}]
    return mid, other, hist


def test_a_post_an_earlier_answer_linked_is_taken_by_its_id(st, db, big):
    mid, other, hist = _posts_of_one_member(db, big)
    turn = _turn(st, "the second one", {"about_one_post": "overview", "asks": [], "earlier_post": "P2", "member_ids": [mid]})
    turn.history = hist
    p, choice = run(post_skill.find_post(turn))
    assert choice is None and (p.platform, p.post_id, p.how) == (other[0], other[1], "earlier")


def test_when_the_reading_names_none_the_conversations_posts_lead_the_choice(st, db, big):
    mid, other, hist = _posts_of_one_member(db, big)
    turn = _turn(st, "that one", {"about_one_post": "overview", "asks": [], "member_ids": [mid], "standalone_question": "that post"})
    turn.history = hist
    p, (message, cands) = run(post_skill.find_post(turn))
    refs = [(c.platform, c.post_id) for c in cands]
    assert p is None and refs[:2] == [(big[0], big[1]), (other[0], other[1])] and len(refs) == len(set(refs))


def test_the_request_takes_each_answers_posts():
    body = main.ChatIn(question="that one", history=[{"role": "assistant", "content": "x [post 1]",
                                                      "posts": [{"n": 1, "platform": "x", "post_id": "111", "date": "2026-09-17"}]}])
    assert body.history[0].posts[0].post_id == "111"
    assert main.ChatIn(question="q", history=[{"role": "assistant", "content": "x"}]).history[0].posts == []


def test_a_mark_in_an_answer_in_parts_is_a_link_too():
    """(paid check, 18 Dec 2026: a deep dive's answer in parts wrote [post 1.1], its sources numbered 1.1, 4.2 … by parts.py)"""
    from app import answer, shared
    src = [{"n": "1.1", "post_url": "https://www.facebook.com/a/posts/1"}, {"n": "4.2", "post_url": None}]
    assert answer.check_links("His post [post 1.1], a comment [post 4.2].", src) == "His post [post 1.1], a comment."
    hist = [{"role": "assistant", "content": "His post [post 1.1].", "posts": [{"n": "1.1", "platform": "facebook", "post_id": "1"}]}]
    assert shared.post_labels(shared.earlier_posts(hist)) == {0: {"1.1": "P1"}}
    assert main.ChatIn(question="q", history=hist).history[0].posts[0].n == "1.1"
