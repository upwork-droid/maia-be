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
os.environ.setdefault("OPENAI_API_KEY", "not-used")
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
                                                               "topic_keywords": ["farmers' protest"]})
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
                                                  "table": table(metric="list", rank_by="followers", direction="highest_first")}, history)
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


def test_the_own_posts_limit_follows_the_asks(ask):
    """The limit "MAIA holds own posts on … only" is said when an ask is about their own posts on a platform MAIA holds none for;
    never for a question about commenters (whatever its words)."""
    from app import shared
    missing = next((p for p in ("Threads", "Bluesky", "Mastodon") if p not in shared.OWN_POST_PLATFORMS), None)
    rd = lambda m: {"query_type": "overview", "platform": [missing], "asks": [an_ask("What do the MEPs post there?", m)]}   # noqa: E731
    assert router.LIMIT_OWN_POSTS in ask(f"What do MEPs post on {missing}?", rd("own_posts"))["limits"]
    assert router.LIMIT_OWN_POSTS not in ask(f"What do commenters say about MEPs' posts on {missing}?", rd("comments"))["limits"]
    held = {"query_type": "overview", "platform": list(shared.OWN_POST_PLATFORMS), "asks": [an_ask("What do the MEPs post?", "own_posts")]}
    assert router.LIMIT_OWN_POSTS not in ask("What do MEPs post on their channels?", held)["limits"]
