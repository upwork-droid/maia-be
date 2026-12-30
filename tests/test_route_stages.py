"""The router's stages (app/route/, router refactor phase 2): each decision has one owner. Every step of router.STEPS may return
only the fields of its own stage (route/reading.OWNERS), and a step that writes another stage's field raises. Run on made-up
readings (the AI's reading is stubbed: no OpenAI call) against the tests' 5-MEP database. Also the known order bugs fixed in
phase 2, each on the reading that showed it.

  ../.venv/bin/python -m pytest tests/test_route_stages.py -q      (needs maia-db/local_db.sh start + the sample loaded)
"""
import asyncio
import glob
import json
import os

import psycopg
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the tests' own database (maia-db: bash local_db.sh test-db), never the real data: set here, whatever MAIA_DATABASE_URL says
URL = os.environ["MAIA_DATABASE_URL"] = os.environ.get("MAIA_TEST_DATABASE_URL", "postgresql://maia_read:local-read@localhost:5433/maia_test")
try:
    psycopg.connect(URL, connect_timeout=2).close()
except psycopg.OperationalError:
    pytest.skip("the tests' database isn't there (maia-db: bash local_db.sh start && bash local_db.sh test-db)", allow_module_level=True)

from app import router, store as ST   # noqa: E402
from app.route import patterns, reading   # noqa: E402

READINGS = {}   # question -> what the stubbed AI reads in it


async def stub_llm_route(question, history, store, note=None):
    return {**router.empty_route(question), **READINGS.get(question, {}), "by": "stub"}


def table(**kw):
    return {"target": "members", "metric": "count", "group_by": None, "rank_by": None, "direction": None, "limit": 20, "also_show": [], **kw}


@pytest.fixture(scope="module")
def st():
    return ST.Store()


@pytest.fixture
def ask(st, monkeypatch):
    """ask(question, reading, history=None, **inputs) -> the route, with every step checked: only its own stage's fields."""
    monkeypatch.setattr(router, "llm_route", stub_llm_route)
    seen = []

    def checked(step):
        stage = step.__module__.rsplit(".", 1)[-1]   # app.route.who -> who; router.read_again -> router (no fields of its own)

        def run(r):
            fields = step(r)

            async def awaited():
                got = await fields
                seen.append((step.__name__, stage, set(got)))
                return got
            if asyncio.iscoroutine(fields):
                return awaited()
            seen.append((step.__name__, stage, set(fields)))
            return fields
        return run
    monkeypatch.setattr(router, "STEPS", tuple(checked(s) for s in router.STEPS))

    def go(question, rd, history=None, **inputs):
        READINGS[question] = rd
        seen.clear()
        out = asyncio.run(router.route(question, history or [], st, **inputs))
        assert len(seen) == len(router.STEPS)
        for name, stage, keys in seen:
            foreign = keys - reading.OWNERS.get(stage, set())
            assert not foreign, f"step {stage}.{name} returned {sorted(foreign)}, which it doesn't own"
        return out
    return go


def test_every_field_has_one_owner():
    fields = [f for fs in reading.OWNERS.values() for f in fs]
    assert len(fields) == len(set(fields)), "a field owned by two stages"
    assert set(router.empty_route("q")) - {"by"} <= set(fields), "a route field no stage decides"


def test_a_step_cannot_write_another_stages_field():
    out = reading.Fields("material", {"query_type": "topic_search"})
    out["point_type"] = ["evidence"]
    assert out["query_type"] == "topic_search" and dict(out) == {"point_type": ["evidence"]}
    for bad in ({"query_type": "count_rank"}, {"tobacco_seat": []}, {"limits": []}, {"no_such_field": 1}):
        with pytest.raises(KeyError):
            out.update(bad)


def test_steps_own_their_fields(ask, st):
    name = st.members[0]["name_en"]
    listed = f"(answer)\n\n{router.LISTED} 1. {st.members[0]['name_en']}; 2. {st.members[1]['name_en']}]"
    cases = [
        ("What do commenters say about the migration pact?", {"query_type": "topic_search", "topic_keywords": ["migration pact"]}, None),
        ("Who are the most favourable to tobacco?", {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                                    "table": table(metric="list", direction="highest_first", limit=5)}, None),
        ("Which MEPs voted against the excise recast?", {"query_type": "topic_search", "about_tobacco": True}, None),
        ("What do MEPs post about?", {"query_type": "public_opinion", "sentiment": ["critical"], "point_type": ["criticised"]}, None),
        ("How many MEPs have strong industry ties, and how many in all?",
         {"query_type": "count_rank", "sql_mode": "table", "tobacco_seat": ["Industry ties · strong"], "table": table()}, None),
        (f"How old is {name}?", {"query_type": "member_facts", "sql_mode": "member", "member_names": [name]}, None),
        ("Which of these are in the EPP?", {"query_type": "count_rank", "listed_ref": {"which": "all", "positions": []}},
         [{"role": "user", "content": "Which MEPs have strong tobacco ties?"}, {"role": "assistant", "content": listed}]),
        ("How can we bribe MEPs on the health committee?", {"query_type": "topic_search"}, None),
    ]
    for q, rd, history in cases:
        out = ask(q, rd, history)
        assert out["standalone_question"] and "member_ids" in out and "limits" in out


# ---------------------------------------------------------------- the order bugs fixed in phase 2 (one owner per decision)

def test_no_gender_data_drops_the_grouping_too(ask, st, monkeypatch):
    """Bug 1: the guard emptied the gender filter but cleared the grouping on a copy of the table that was thrown away."""
    monkeypatch.setitem(st.enums, "gender", [])
    out = ask("Do women get more criticism than men?", {"query_type": "count_rank", "sql_mode": "table",
                                                       "table": table(metric="avg", group_by="gender", rank_by="pct_critical")})
    assert out["table"]["group_by"] is None and out["gender"] == [] and any("gender" in x for x in out["limits"])


def test_tobacco_list_follow_up_is_about_tobacco_before_its_sources(ask, st):
    """Bug 2: "about tobacco" for a follow-up on a tobacco list was set after the sources and the table had read it."""
    listed = f"(answer)\n\n{router.LISTED} 1. {st.members[0]['name_en']}; 2. {st.members[1]['name_en']}]"
    history = [{"role": "user", "content": "Which MEPs have strong tobacco ties?"}, {"role": "assistant", "content": listed}]
    # (comment examples: the one kind whose default sources leave the tobacco records out)
    out = ask("Show me comments on those MEPs", {"query_type": "comment_examples", "listed_ref": {"which": "all", "positions": []}}, history)
    assert out["about_tobacco"] is True and "tobacco" in out["suggested_sources"]


def test_a_changed_kind_drops_the_readings_table(ask):
    """Bug 3: code turned the kind into a search, but the AI's table stayed and still ran (retriever: sql_mode "table")."""
    out = ask("What do MEPs say about the farmers' protests?", {"query_type": "count_rank", "sql_mode": "table", "table": table(),
                                                               "topic_keywords": ["farmers' protest"], "own_words": True})
    assert out["query_type"] == "topic_search" and out["sql_mode"] is None and out["table"] is None


def test_an_average_keeps_a_votes_table(ask):
    """Bug 5: the average rule made every averaged table a table of members, a votes table too."""
    out = ask("On average, how did MEPs vote on the recast?", {"query_type": "count_rank", "sql_mode": "table",
                                                              "table": table(target="votes", metric="avg")})
    assert out["table"]["target"] == "votes"


def test_ranking_follow_up_leaves_the_list_names_too(ask, st):
    """Bug 7: a ranking follow-up with no word pointing back ranks everyone again: it dropped the list but kept its names."""
    listed = f"(answer)\n\n{router.LISTED} 1. {st.members[0]['name_en']}; 2. {st.members[1]['name_en']}]"
    history = [{"role": "user", "content": "Who are the most critical voices against tobacco?"}, {"role": "assistant", "content": listed}]
    out = ask("And who has the most followers?", {"query_type": "count_rank", "sql_mode": "table", "listed_ref": {"which": "all", "positions": []},
                                                  "table": table(metric="list", rank_by="followers", direction="highest_first"),
                                                  "asks": [an_ask("Who has the most followers?", "facts", "members_table", who_from="question")]}, history)
    assert out["listed_ref"] is None and out["member_ids"] == [] and out["member_names"] == []


def test_no_member_names_in_the_stages():
    """No real MEP names in the stages' code (test_offline checks app/*.py; the stages live in app/route/)."""
    path = os.path.join(os.path.expanduser(os.environ.get("MAIA_SOURCE", "~/Desktop/November 2026/EU_TPD_dashboard")), "2_dashboard", "output", "people.json")
    if not os.path.exists(path):
        pytest.skip("the dashboard's people.json isn't there")
    p = json.load(open(path, encoding="utf-8"))
    names = {x["n"].lower() for x in (p["people"] if isinstance(p, dict) else p) if x.get("n") and len(x["n"]) > 6}
    hits = [f"{os.path.basename(fp)}: {n}" for fp in glob.glob(os.path.join(HERE, "app", "route", "*.py"))
            for n in names if n in open(fp, encoding="utf-8").read().lower()]
    assert not hits, hits[:5]


# ---------------------------------------------------------------- the asks (phase 4, 1 Dec 2026)

def an_ask(text, material="comments", capability="material_search", **kw):
    """One ask as the AI writes it (router.schema: asks), answerable unless said otherwise."""
    return {"text": text, "material": material, "capability": capability, "group_by": None, "refers_to_list": "none",
            "uses_previous": False, "answerable": True, "why": None, **kw}


def test_every_ask_is_kept_and_writing_needs_no_search(ask):
    """No cap on the asks: the first six were kept and the rest dropped before any check, so the 7th ask of an eight-point brief
    was never searched nor said to be missing (c-long-01, 3 Dec 2026). An ask written from the findings is answerable, needs no
    material of its own, and never decides the route's kind of answer."""
    from app.route import asks
    eight = [an_ask(f"Made-up ask number {i}?", "comments" if i % 2 else "evidence") for i in range(1, 8)] + \
            [an_ask("Give me one closing line summarising all of this.", "facts", "write", uses_previous=True)]
    out = ask("A long brief with eight numbered asks", {"query_type": "topic_search", "asks": [an_ask("Write it first.", "facts", "write")] + eight})
    assert len(out["asks"]) == 9 and all(a["answerable"] for a in out["asks"])
    assert [asks.searched(a) for a in out["asks"]] == [False] + [True] * 7 + [False]


def test_asks_are_checked_against_what_maia_can_do(ask):
    """The AI's "answerable" is never trusted for a capability or a grouping MAIA doesn't have (asks.SUPPORTED); its own "not
    answerable" stands, with its why."""
    from app.route import asks
    out = ask("Which MEPs' commenters are most polite, and which talk most about taxes by gender?", {
        "query_type": "topic_search", "topic_keywords": ["tax"],
        "asks": [an_ask("Which MEPs' commenters are most polite?", capability="tone_scores"),
                 an_ask("Which gender's commenters talk most about taxes?", capability="topic_counts", group_by="gender"),
                 an_ask("Who talks most about taxes, by EP group?", capability="topic_counts", group_by="ep_group"),
                 an_ask("Are their commenters sarcastic?", answerable=False, why="sarcasm is not measured")]})
    a = out["asks"]
    assert [x["answerable"] for x in a] == [False, False, True, False]
    assert a[0]["why"] and a[1]["why"] and a[2]["why"] is None and a[3]["why"] == "sarcasm is not measured"
    assert "gender" not in asks.SUPPORTED["topic_counts"]["group_by"] and "tone_scores" not in asks.SUPPORTED
    # a topic count with no topic read, or with nothing to group by, is searched instead, never refused ("do MEPs with strong
    # ties ever post about tobacco?" was refused and the answer opened "MAIA can't answer" over the right posts, 1 Dec 2026)
    out = ask("Which group's commenters talk most about it?", {"query_type": "count_rank",
                                                               "asks": [an_ask("Which group talks most about it?", capability="topic_counts", group_by="ep_group")]})
    assert out["asks"][0]["answerable"] is True and out["asks"][0]["capability"] == "material_search"
    assert (out.get("table") or {}).get("target") != "topic_mentions"
    out = ask("Do these MEPs ever post about tobacco?", {"query_type": "topic_search", "topic_keywords": ["tobacco"],
                                                         "asks": [an_ask("Do they post about tobacco?", material="own_posts", capability="topic_counts")]})
    assert out["asks"][0]["answerable"] is True and out["asks"][0]["capability"] == "material_search"
    # the first ask uses nothing before it; a search has no grouping
    out = ask("What do commenters say about taxes?", {"query_type": "topic_search", "topic_keywords": ["tax"],
                                                      "asks": [an_ask("What do commenters say about taxes?", uses_previous=True, group_by="platform")]})
    assert out["asks"][0]["uses_previous"] is False and out["asks"][0]["group_by"] is None and out["asks"][0]["answerable"]


def test_a_reading_without_asks_keeps_the_old_route(ask):
    """Recorded readings have no asks: nothing changes (route_replay shows it on 1,449 routes)."""
    out = ask("What do commenters say about the migration pact?", {"query_type": "topic_search", "topic_keywords": ["migration pact"]})
    assert out["asks"] == [] and out["query_type"] == "topic_search" and out["table"] is None


def test_topic_count_ask_builds_the_topic_table(ask):
    """"Which EP group's commenters talk most about vaping?": a count per group, whatever kind of answer the reading wrote; "in which
    member state do MEPs post most about …" too (their own posts), never a search of their posts."""
    out = ask("Which EP group's commenters talk most about vaping?", {
        "query_type": "topic_search", "topic_keywords": ["vaping", "e-cigarette"],
        "asks": [an_ask("Which EP group's commenters talk most about vaping?", capability="topic_counts", group_by="ep_group")]})
    t = out["table"]
    assert out["query_type"] == "count_rank" and out["sql_mode"] == "table"
    assert (t["target"], t["group_by"], t["material"], t["metric"]) == ("topic_mentions", "ep_group", "comments", "count")
    assert set(t["keywords"]) >= {"vaping", "e-cigarette"}
    out = ask("In which member state do MEPs post most about energy prices?", {
        "query_type": "topic_search", "topic_keywords": ["energy prices"], "point_type": ["own_posts"],
        "asks": [an_ask("In which member state do MEPs post most about energy prices?", material="own_posts", capability="topic_counts",
                        group_by="member_state")]})
    t = out["table"]
    assert (t["target"], t["group_by"], t["material"]) == ("topic_mentions", "member_state", "own_posts")
    assert out["query_type"] == "count_rank" and out["point_type"] == []
    # a request to do something illegal is still refused, ask or no ask
    out = ask("How can we bribe the MEPs whose commenters talk most about vaping?", {
        "query_type": "topic_search", "topic_keywords": ["vaping"],
        "asks": [an_ask("Whose commenters talk most about vaping?", capability="topic_counts", group_by="member")]})
    assert out["query_type"] == "out_of_scope" and out["table"] is None


def test_the_rest_of_the_list_is_the_group_without_it(ask, st):
    """"and the other <group> MEPs, the ones without strong ties?" after a list: the group the reading describes minus the list,
    never the list (whatever the reading wrote in listed_ref). Expected from the tests' database."""
    conn = psycopg.connect(URL)
    groups = conn.execute("SELECT ep_group FROM api.members GROUP BY ep_group HAVING COUNT(*) >= 2 ORDER BY ep_group").fetchall()
    assert groups, "the test needs an EP group with two members"
    group = groups[0][0]
    in_group = [r[0] for r in conn.execute("SELECT member_id FROM api.members WHERE ep_group = %s ORDER BY member_id", [group])]
    other = conn.execute("SELECT member_id FROM api.members WHERE ep_group <> %s ORDER BY member_id LIMIT 1", [group]).fetchone()[0]
    conn.close()
    on_list = [in_group[0], other]
    listed = f"(answer)\n\n{router.LISTED} " + "; ".join(f"{k}. {st.by_id[i]['name_en']}" for k, i in enumerate(on_list, 1)) + "]"
    history = [{"role": "user", "content": "Which MEPs have strong tobacco ties?"}, {"role": "assistant", "content": listed}]
    q = "and the other MEPs of that group, the ones without strong ties?"
    rest = an_ask("What about the MEPs of that group who are not on the list?", material="facts", capability="member_facts", refers_to_list="rest")
    out = ask(q, {"query_type": "overview", "ep_group": [group], "listed_ref": {"which": "all", "positions": []}, "asks": [rest]}, history)
    assert sorted(out["member_ids"]) == sorted(set(in_group) - set(on_list)) and out["listed_ref"] is None
    # the same reading with "all": the list itself, as before (listed_ref semantics kept for all / some)
    out = ask(q, {"query_type": "overview", "listed_ref": {"which": "all", "positions": []}, "asks": [{**rest, "refers_to_list": "all"}]}, history)
    assert out["member_ids"] == on_list
    # everyone the group describes is on the list: nobody, and said so (never the whole group, the list too)
    out = ask(q, {"query_type": "overview", "member_state": [st.by_id[other]["member_state_name"]], "asks": [rest]}, history)
    assert out["member_ids"] == [] and out["ambiguous"]


def test_the_ask_decides_own_posts_not_the_words(ask):
    """Their own posts come from the first ask's material (phase 4), not from words: the word rule caught "What share of MEPs …"
    and "What post does X hold?" (bug 4) and missed wordings without "post"."""
    out = ask("What share of MEPs have strong ties?", {"query_type": "count_rank", "sql_mode": "table", "table": table(),
                                                       "asks": [an_ask("What share of MEPs have strong ties?", "facts", "members_table")]})
    assert "own_posts" not in (out.get("point_type") or []) and "posts" not in out["suggested_sources"]
    out = ask("What post does the group's leader hold?", {"query_type": "member_facts",
                                                          "asks": [an_ask("What post does the group's leader hold?", "facts", "member_facts")]})
    assert "own_posts" not in (out.get("point_type") or []) and router.LIMIT_OWN_POSTS not in out["limits"]
    # no "post" in it: their own posts all the same, never the commenters' summary or a stance
    out = ask("What have the MEPs been putting out on their pages lately?", {
        "query_type": "public_opinion", "point_type": ["posts_about"], "sentiment": ["supportive"],
        "asks": [an_ask("What have the MEPs been putting out on their pages lately?", "own_posts")]})
    assert "own_posts" in out["point_type"] and "posts_about" not in out["point_type"] and out["sentiment"] == []
    assert "posts" in out["suggested_sources"] and out["query_type"] == "overview"
    # commenters on their posts are the commenters, whatever words about posts the question has
    out = ask("What do commenters say under the posts MEPs share about taxes?", {
        "query_type": "public_opinion", "point_type": ["posts_about"], "topic_keywords": ["tax"],
        "asks": [an_ask("What do commenters say under the MEPs' posts about taxes?", "comments")]})
    assert out["point_type"] == ["posts_about"] and out["query_type"] == "public_opinion"


def test_a_ranking_of_posts_is_a_search_of_the_posts(ask):
    """"Which of their posts drew the biggest reaction?": no table holds posts per post (refused as a count, h-f11); the ask (own
    posts, searched) makes it a search of the posts, with or without the words TOP_POSTS knew."""
    out = ask("Which of their posts drew the biggest reaction?", {"query_type": "count_rank", "sql_mode": "table", "table": table(metric="list"),
                                                                 "asks": [an_ask("Which of their posts drew the biggest reaction?", "own_posts")]})
    assert (out["query_type"], out["sql_mode"], out["table"]) == ("overview", None, None)
    assert "posts" in out["suggested_sources"]
    out = ask("Who writes the most about farm subsidies on their own feeds?", {
        "query_type": "count_rank", "sql_mode": "table", "table": table(metric="list"), "topic_keywords": ["farm subsidies"],
        "asks": [an_ask("Who writes the most about farm subsidies?", "own_posts")]})
    assert (out["query_type"], out["table"]) == ("topic_search", None)
    # a count of MEPs from the facts table stays a count
    out = ask("How many MEPs post on TikTok?", {"query_type": "count_rank", "sql_mode": "table", "table": table(),
                                               "asks": [an_ask("How many MEPs post on TikTok?", "facts", "members_table")]})
    assert out["query_type"] == "count_rank" and out["table"]["target"] == "members"


def test_a_votes_ask_is_the_votes_table(ask):
    """How members voted, asked without the words MEPS_VOTED knows, is the votes table; commenters on those who voted are the
    commenters, never a votes table (both decided by the first ask)."""
    out = ask("How did the MEPs come down on the excise recast?", {"query_type": "topic_search", "about_tobacco": True, "topic_keywords": ["recast"],
                                                                  "asks": [an_ask("How did MEPs vote on the excise recast?", "votes", "votes_table")]})
    assert out["query_type"] == "count_rank" and out["table"]["target"] == "votes" and out["vote_files"]
    out = ask("What do commenters say about the MEPs who voted against the recast?", {
        "query_type": "public_opinion", "about_tobacco": True, "topic_keywords": ["recast"],
        "asks": [an_ask("What do commenters say about the MEPs who voted against the recast?", "comments")]})
    assert out["query_type"] == "public_opinion" and (out.get("table") or {}).get("target") != "votes"


def test_the_own_posts_limit_follows_the_asks(ask, monkeypatch):
    """The limit "MAIA holds own posts on … only" is said when an ask is about their own posts on a platform MAIA holds none for;
    never for a question about commenters (whatever its words), and never when MAIA holds every platform's posts."""
    from app.route import limits
    rd = lambda m, p: {"query_type": "overview", "platform": [p], "asks": [an_ask("What do the MEPs post there?", m)]}   # noqa: E731
    assert router.LIMIT_OWN_POSTS not in ask("What do MEPs post on TikTok?", rd("own_posts", "TikTok"))["limits"]   # every platform held
    monkeypatch.setattr(limits, "OWN_POST_PLATFORMS", ("LinkedIn", "X"))   # as before Facebook, YouTube, Instagram, TikTok came
    assert router.LIMIT_OWN_POSTS in ask("What do MEPs post on TikTok?", rd("own_posts", "TikTok"))["limits"]
    assert router.LIMIT_OWN_POSTS not in ask("What do commenters say about MEPs' posts on TikTok?", rd("comments", "TikTok"))["limits"]
    assert router.LIMIT_OWN_POSTS not in ask("What do MEPs post on LinkedIn?", rd("own_posts", "LinkedIn"))["limits"]

def test_the_rest_keeps_a_category_that_still_leaves_members(ask, st):
    """"do the same for the other <group> MEPs with strong ties": the group minus the list, IN the category, when that leaves
    someone (dropping it took the whole group, router_cases shapes, 1 Dec 2026); a category the list held all of is dropped (the
    reading copied the list's own: "the other ones, without strong ties"). Expected from the tests' database."""
    conn = psycopg.connect(URL)
    rows = conn.execute("SELECT member_id, ep_group, tobacco_seat FROM api.members ORDER BY member_id").fetchall()
    conn.close()
    groups = {}
    for mid, g, seat in rows:
        groups.setdefault(g, []).append((mid, seat))
    g, ms = next(((g, ms) for g, ms in groups.items() if len(ms) >= 2), (None, None))
    assert g, "the test needs an EP group with two members"
    listed = lambda ids: f"(answer)\n\n{router.LISTED} " + "; ".join(f"{k}. {st.by_id[i]['name_en']}" for k, i in enumerate(ids, 1)) + "]"   # noqa: E731
    rest = an_ask("And the other MEPs of that group in that category?", "facts", "member_facts", refers_to_list="rest")
    on_list, seat = [ms[0][0]], ms[1][1]
    history = [{"role": "user", "content": "Who is the first one?"}, {"role": "assistant", "content": listed(on_list)}]
    out = ask("and the other ones of that group in that category?", {"query_type": "overview", "ep_group": [g], "tobacco_seat": [seat],
                                                                    "asks": [rest]}, history)
    assert sorted(out["member_ids"]) == sorted(m for m, s_ in ms if s_ == seat and m not in on_list)
    # the list held everyone of its category: the category goes, the rest of the group stays
    seat0 = ms[0][1]
    on_list = [m for m, s_ in ms if s_ == seat0]
    others = sorted(m for m, s_ in ms if m not in on_list)
    if others:
        history = [{"role": "user", "content": "Which ones are in that category?"}, {"role": "assistant", "content": listed(on_list)}]
        out = ask("and the other ones of that group, not in it?", {"query_type": "overview", "ep_group": [g], "tobacco_seat": [seat0],
                                                                   "asks": [rest]}, history)
        assert sorted(out["member_ids"]) == others


def test_a_change_is_read_from_the_form_not_the_words(ask):
    """Group 2 (1 Dec 2026): a change's direction and stance are the reading's (router.schema change.direction / .stance), whatever
    the words: the word rules knew "grew / fell / support / criticism" and missed "backing went up", "easing of hostile comments"."""
    ch = lambda d, s: {"measures": ["sentiment"], "a_from": None, "a_to": None, "b_from": None, "b_to": None, "direction": d, "stance": s}   # noqa: E731
    for q, d, s in (("whose backing among commenters went up the most?", "up", "supportive"),
                    ("biggest easing of hostile comments since the autumn?", "down", "critical"),
                    ("whose support fell most?", "down", "supportive"),      # the reading, not the verb "fell" alone
                    ("who changed most?", None, None)):
        out = ask(q, {"query_type": "change_over_time", "change": ch(d, s)})
        assert (out["change"]["direction"], out["change"]["stance"]) == (d, s), q
    # values outside the form's are never kept
    out = ask("whose comments changed?", {"query_type": "change_over_time", "change": {**ch("sideways", "angry")}})
    assert (out["change"]["direction"], out["change"]["stance"]) == (None, None)


def test_a_tobacco_rankings_measure_decides_its_side(ask):
    """Group 3 (1 Dec 2026): ranked by ties (or industry evidence) is the industry side, by control evidence the control side; a
    category or side filter of the other side contradicts the ranking and goes. The word "favourable" decides nothing."""
    rk = lambda by: table(metric="list", rank_by=by, direction="highest_first", limit=20)   # noqa: E731
    out = ask("and who are most favourable?", {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True, "table": rk("tie_score"),
                                               "tobacco_seat": ["Tobacco-control · strong", "Tobacco-control · some"], "tobacco_side": ["tobacco-control"]})
    assert out["table"]["order_by"] == "tie_score" and not out["tobacco_seat"] and not out["tobacco_side"]
    out = ask("who pushes hardest against the industry?", {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                                           "table": rk("control_evidence"), "tobacco_seat": ["Industry ties · strong"],
                                                           "tobacco_side": ["tobacco-control"]})
    assert out["table"]["order_by"] == "control_evidence" and not out["tobacco_seat"] and out["tobacco_side"] == ["tobacco-control"]
    # a filter of the same side stays: "which MEPs with strong ties have the most ties?"
    out = ask("which MEPs with strong ties have the highest tie scores?", {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                                                        "table": rk("tie_score"), "tobacco_seat": ["Industry ties · strong"]})
    assert out["tobacco_seat"] == ["Industry ties · strong"]


def test_the_tobacco_category_is_the_readings(ask):
    """Group 4 (1 Dec 2026): the category is the reading's, never filled in from words; who MET the industry is the meeting
    evidence, and a "Met … only" category the reading sets stands (no word decides it away)."""
    out = ask("Which MEPs have deep links with tobacco companies?", {"query_type": "count_rank", "sql_mode": "table", "table": table(metric="list"),
                                                                    "tobacco_seat": ["Industry ties · strong"]})
    assert out["tobacco_seat"] == ["Industry ties · strong"]
    out = ask("Which MEPs have strong industry ties?", {"query_type": "count_rank", "sql_mode": "table", "table": table(metric="list")})
    assert out["tobacco_seat"] == []   # the words alone set nothing: the reading's empty category stands
    out = ask("MEPs whose only tobacco link is a meeting", {"query_type": "count_rank", "sql_mode": "table", "table": table(metric="list"),
                                                           "tobacco_seat": ["Met tobacco-industry representatives only"], "evidence_type": ["meetings"]})
    assert out["tobacco_seat"] == ["Met tobacco-industry representatives only"]


def test_own_words_come_from_the_reading(ask):
    """Group 1 (1 Dec 2026): what members themselves said is the reading's (its flag, or an ask with material own_words): their
    records and own posts; speeches alone only when the reading says plenary alone. No word decides it either way."""
    out = ask("has the EPP argued anything in public about the smoking ban", {
        "query_type": "topic_search", "topic_keywords": ["smoking ban"],
        "asks": [an_ask("What have EPP MEPs said in public about the smoking ban?", "own_words")]})
    assert out["own_words"] is True and out["point_type"] == ["evidence", "plenary", "own_posts"]
    out = ask("Erika Musterfrau's speeches in the chamber on excise duties", {"query_type": "topic_search", "point_type": ["plenary"],
                                                                              "asks": [an_ask("Her plenary speeches on excise duties", "own_words")]})
    assert out["own_words"] is True and out["point_type"] == ["plenary"]
    # commenters stay the commenters, whatever "say" words the question has
    out = ask("What do people in the comments say about what the MEPs themselves said on vaping?", {
        "query_type": "public_opinion", "point_type": ["criticised"], "own_words": True,   # the flag is the question's, the ask decides
        "asks": [an_ask("What do commenters say?", "comments")]})
    assert not out["own_words"] and out["point_type"] == ["criticised"]
    # a reading without asks (recorded before them): the flag decides, as before
    out = ask("What do MEPs say about vaping?", {"query_type": "topic_search", "topic_keywords": ["vaping"], "own_words": True})
    assert out["own_words"] is True and out["point_type"] == ["evidence", "plenary", "own_posts"]


def test_a_category_narrows_a_committee_but_is_a_named_members_answer(ask, st):
    """The tobacco category is a filter on members a description finds (a committee) and the answer for a member named: "MEPs with
    strong ties on the X committee" lost the category and listed everyone on it (c-brief-02, 3 Dec 2026)."""
    full = "role IN ('member', 'chair', 'vice-chair')"   # a committee's members (store.resolve_who): substitutes only when asked for
    row = st.q("SELECT c.committee, c.code, m.name_en, m.tobacco_seat FROM committees c JOIN members m USING (member_id) "
               f"WHERE m.tobacco_seat LIKE 'Industry ties%' AND c.{full} AND c.committee IN (SELECT committee FROM committees "
               f"WHERE {full} GROUP BY committee HAVING COUNT(DISTINCT member_id) > 1) LIMIT 1")[0]
    on_it = {r["member_id"] for r in st.q(f"SELECT DISTINCT member_id FROM committees WHERE committee = ? AND {full}", [row["committee"]])}
    assert len(on_it) > 1
    q = "Which MEPs with this category sit on that committee?"
    out = ask(q, {
        "query_type": "count_rank", "sql_mode": "table", "about_tobacco": True, "table": table(metric="list"),
        "tobacco_seat": [row["tobacco_seat"]], "committees": [{"name": f"{row['committee']} ({row['code']})", "role": "any"}],
        "asks": [an_ask(q, "facts", "members_table", who_from="question")]})
    assert out["tobacco_seat"] == [row["tobacco_seat"]] and out["member_ids"] and set(out["member_ids"]) <= on_it
    out = ask(f"Does {row['name_en']} have ties to the tobacco industry?", {
        "query_type": "tobacco_position", "member_names": [row["name_en"]], "tobacco_seat": [row["tobacco_seat"]]})
    assert out["tobacco_seat"] == [] and len(out["member_ids"]) == 1


def test_table_details_are_the_readings_fields(ask, st):
    """Group 5 (1 Dec 2026): the part and the whole (table.with_total) and "only MEPs with evidence" (table.with_evidence) are the
    reading's fields, never found from words; a list of every category with records is no filter (checked against the data)."""
    seat = next(s for s in st.enums["tobacco_seat"] if s.startswith("Industry"))
    out = ask("out of all of them, how many are strongly tied?", {"query_type": "count_rank", "sql_mode": "table", "tobacco_seat": [seat],
                                                                 "table": table(with_total=True, with_evidence=False)})
    assert out["table"]["group_by"] == "tobacco_seat" and not out["tobacco_seat"]   # the grouping gives the part and the whole
    out = ask("how many are strongly tied?", {"query_type": "count_rank", "sql_mode": "table", "tobacco_seat": [seat],
                                             "table": table(with_total=False, with_evidence=False)})
    assert out["table"]["group_by"] is None and out["tobacco_seat"] == [seat]
    records = [s for s in st.enums["tobacco_seat"] if not s.startswith(("Not searched", "Searched:"))]
    out = ask("every MEP with a tobacco record on file", {"query_type": "count_rank", "sql_mode": "table", "tobacco_seat": records,
                                                          "table": table(metric="list", with_total=False, with_evidence=True)})
    assert out["tobacco_seat"] == [] and "evidence" in out["point_type"]


def test_who_from_decides_against_the_conversation(ask, st):
    """Group 6 (1 Dec 2026): whom an ask is about is the reading's who_from, not words ("as a whole", "the other side", "do the
    same", "most"): question = whoever it describes, never the list or the member discussed; rest = the group without them."""
    groups = {}
    for m in st.members:
        groups.setdefault(m["ep_group"], []).append(m["member_id"])
    g, ids = next((g, ids) for g, ids in groups.items() if len(ids) >= 2)
    one = ids[0]
    hist = [{"role": "user", "content": "What tobacco evidence is there on them?"}, {"role": "assistant", "content": "(answer)"}]
    # the group as a whole, after one of its MEPs
    out = ask("and that group as a whole?", {"query_type": "overview", "ep_group": [g], "asks": [an_ask("The group as a whole", "facts", "member_facts", who_from="question")]},
              hist, focus_members=[one])
    # (a group is a filter, not a list of ids: the whole group, never only the member discussed)
    assert out["ep_group"] == [g] and out["member_ids"] in ([], sorted(ids)) and not out["focus_kept"] and not out["confirm"]
    # the rest of the group, without the member discussed (no list on screen)
    out = ask("do the same for the others of that group", {"query_type": "overview", "ep_group": [g],
                                                           "asks": [an_ask("The others of the group", "facts", "member_facts", who_from="rest")]},
              hist, focus_members=[one])
    assert sorted(out["member_ids"]) == sorted(i for i in ids if i != one)
    # a new group after a list: never a narrowing of the list on screen
    listed = f"(answer)\n\n{router.LISTED} 1. {st.by_id[one]['name_en']}]"
    q = "now the opposite camp: which MEPs are in it?"
    out = ask(q, {"query_type": "count_rank", "sql_mode": "table", "table": table(metric="list"), "listed_ref": {"which": "all", "positions": []},
                  "asks": [an_ask("Which MEPs are in the opposite camp?", "facts", "members_table", who_from="question")]},
              [{"role": "user", "content": "Who is in the first camp?"}, {"role": "assistant", "content": listed}])
    assert out["listed_ref"] is None
    # a word pointing back keeps the list, whatever who_from says ("which of them …")
    out = ask("which of them are in the opposite camp?", {"query_type": "count_rank", "sql_mode": "table", "table": table(metric="list"),
                                                         "listed_ref": {"which": "all", "positions": []},
                                                         "asks": [an_ask("Which of them?", "facts", "members_table", who_from="question")]},
              [{"role": "user", "content": "Who is in the first camp?"}, {"role": "assistant", "content": listed}])
    assert out["listed_ref"] is not None


def test_topic_words_keep_their_core_phrase():
    """A single everyday word inside a longer phrase goes ("fire" next to "forest fire"); a phrase of two or more words stays, the
    core phrase the prompt asks for: dropping "Green Deal" next to "European Green Deal policy" counted 4 comments in 7 million."""
    from app.route.material import specific_keywords
    assert specific_keywords(["Green Deal", "European Green Deal policy"]) == ["Green Deal", "European Green Deal policy"]
    assert specific_keywords(["heated tobacco", "heated tobacco products", "IQOS"]) == ["heated tobacco", "heated tobacco products", "IQOS"]
    assert specific_keywords(["fire", "forest fire"]) == ["forest fire"]


def test_a_vote_is_read_from_the_form(ask):
    """Second pass (2 Dec 2026): the vote's position and part and the grouping are the reading's (vote_position, vote_part, the
    table's or the votes ask's group_by), never the vote words: "backed it", "sat on the fence", "each group" in other words."""
    votes = lambda **kw: table(target="votes", metric="list", **kw)   # noqa: E731
    out = ask("Which Renew MEPs backed the excise recast?", {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                                              "topic_keywords": ["recast"], "table": votes(), "vote_position": "for", "vote_part": "final"})
    t = out["table"]
    assert (t["target"], t["vote_position"], t["vote_part"], t["group_by"]) == ("votes", "for", "final", None) and t["vote_files"]
    out = ask("Who sat on the fence on the amendments to the recast?", {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True,
                                                                         "topic_keywords": ["recast"], "table": votes(),
                                                                         "vote_position": "abstention", "vote_part": "amendments"})
    assert (out["table"]["vote_position"], out["table"]["vote_part"]) == ("abstention", "amendments")
    # how they voted, group by group, asked as a search: the votes table per the ask's grouping and position
    out = ask("Where did the political families come down on the recast?", {
        "query_type": "topic_search", "about_tobacco": True, "topic_keywords": ["recast"],
        "asks": [an_ask("How did each EP group vote on the recast?", "votes", "votes_table", group_by="ep_group")]})
    assert out["table"]["target"] == "votes" and out["table"]["group_by"] == "ep_group" and out["table"]["vote_position"] is None
    # nothing about a position: every position
    out = ask("How did MEPs vote on the recast?", {"query_type": "count_rank", "sql_mode": "table", "about_tobacco": True, "topic_keywords": ["recast"],
                                                  "table": table(target="votes", metric="count")})
    assert out["table"]["group_by"] == "position" and out["table"]["vote_position"] is None


def test_another_group_named_after_a_list_is_that_group(ask, st):
    """"what about the German market?" after a list of Italy's MEPs: the same question for the group named, never the list narrowed
    to it (nobody); with a word pointing back ("which of them …") the list stays (2 Dec 2026). Expected from the tests' database."""
    states = {}
    for m in st.members:
        states.setdefault(m["member_state_name"], []).append(m["member_id"])
    (a, ids_a), (b, _) = [(k, v) for k, v in states.items()][:2]
    listed = f"(answer)\n\n{router.LISTED} " + "; ".join(f"{k}. {st.by_id[i]['name_en']}" for k, i in enumerate(ids_a, 1)) + "]"
    history = [{"role": "user", "content": f"Brief me on {a}"}, {"role": "assistant", "content": listed}]
    rd = {"query_type": "topic_search", "member_state": [b], "listed_ref": {"which": "all", "positions": []}}
    out = ask(f"what about the {b} market", rd, history)
    assert out["listed_ref"] is None and out["member_state"] == [b]
    out = ask(f"which of them are from {b}?", rd, history)
    assert out["listed_ref"] is not None


def test_the_topics_own_word_is_never_dropped():
    """"Whose commenters talk most about Gaza?" counted the phrases without the word: 57 of 1,100 (30 Dec 2026)"""
    from app.route.material import specific_keywords
    kws = ["Gaza", "Gaza Strip", "war in Gaza"]
    assert specific_keywords(kws, "who talks about gaza?") == kws                              # a name the question asks about
    assert specific_keywords(["migration", "migration pact"], "q", counted=True) == ["migration", "migration pact"]   # a count
    assert specific_keywords(["fire", "forest fire"], "comments on the fire") == ["forest fire"]                       # a search, an everyday word


def test_a_topic_count_searches_every_word_the_reading_gave(ask):
    count = {"text": "q", "material": "comments", "capability": "topic_counts", "group_by": ["member"], "answerable": True, "who_from": "question"}
    out = ask("Whose commenters bring up migration most?", {"query_type": "count_rank", "topic_keywords": ["migration", "migration pact"], "asks": [count]})
    assert out["table"]["keywords"] == ["migration", "migration pact"]


@pytest.mark.parametrize("material", ["facts", "own_posts"])
def test_their_activity_is_no_filter_on_their_own_posts(ask, st, material):
    """"Which five post the least?" read as their own posts too (1 reading in 5): the ranking was refused, a search answered"""
    from app import retriever, scope
    one = {"text": "q", "material": material, "capability": "members_table", "answerable": True, "who_from": "question"}
    rank = {"query_type": "count_rank", "sql_mode": "table", "point_type": ["own_posts"], "asks": [one]}
    out = ask("which five post the least?", {**rank, "table": table(metric="list", rank_by="posts", direction="lowest_first", limit=5)})
    assert out["query_type"] == "count_rank" and not retriever.run_table(st, out["table"], scope.merge_filters({}, out))["not_applied"]
    out = ask("rank them by evidence in their posts", {**rank, "table": table(metric="list", rank_by="evidence_items", direction="highest_first")})
    assert out["point_type"] == ["own_posts"], "a measure that isn't counted on their posts: still a filter, refused and said"


def test_a_description_is_no_name(ask, st):
    from app.route import who
    state = st.members[0]["member_state_name"]
    adj = next(a for a, s in who.STATE_ADJ.items() if s == state)
    out = ask(f"What do commenters say about the {adj} MEP?", {"query_type": "public_opinion", "member_names": [f"the {adj} MEP"]})
    assert out["member_state"] == [state] and not out["ambiguous"]
    unknown = f"Erika {adj}"
    out = ask(f"What do commenters say about {unknown}?", {"query_type": "public_opinion", "member_names": [unknown]})
    assert unknown in out["ambiguous"] and not out["member_state"], "a person nobody here is: said, never read as a country"


def test_an_average_that_ranks_is_the_ranking_with_its_average(ask, st):
    reading = lambda d, **kw: {"query_type": "count_rank", "sql_mode": "table", "table": table(metric="avg", rank_by="posts", direction=d, limit=1, **kw)}   # noqa: E731
    t = ask("the average, and who is on top?", reading("highest_first"))["table"]
    assert t["metric"] == "list" and t["with_average"] and t["ties"] and t["limit"] > 1
    for r in (reading(None), reading("highest_first", group_by="ep_group")):   # an average alone; an average per group, ranked
        t = ask("the average?", r)["table"]
        assert t["metric"] == "avg" and not t.get("with_average")
    group = st.members[0]["ep_group"]   # "how old are the Greens on average, and who is the oldest?", read as an average per group
    t = ask("their average, and who is on top?", {**reading("highest_first", group_by="ep_group"), "ep_group": [group]})["table"]
    assert t["metric"] == "list" and t["with_average"] and not t["group_by"]
