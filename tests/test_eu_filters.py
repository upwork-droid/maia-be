"""The EU who-filters and the SQL paths behind them (step 3b), on the local 5-MEP sample: no AI calls. Every number is checked
against a direct count, so a filter that is not applied, or applied twice, fails here.

  ../.venv/bin/python -m pytest tests/test_eu_filters.py -q      (needs maia-db/local_db.sh start + the sample loaded)
"""
import os

import psycopg
import pytest

# the tests' own database (maia-db: bash local_db.sh test-db), never the real data: set here, whatever MAIA_DATABASE_URL says
URL = os.environ["MAIA_DATABASE_URL"] = os.environ.get("MAIA_TEST_DATABASE_URL", "postgresql://maia_read:local-read@localhost:5433/maia_test")
os.environ.setdefault("OPENAI_API_KEY", "not-used")
try:
    psycopg.connect(URL, connect_timeout=2).close()
except psycopg.OperationalError:
    pytest.skip("the tests' database isn't there (maia-db: bash local_db.sh start && bash local_db.sh test-db)", allow_module_level=True)

from app import retriever as R, router, scope as S, store as ST   # noqa: E402

SOURCES = ["tobacco", "comment_cards", "comments", "facts"]


@pytest.fixture(scope="module")
def st():
    return ST.Store()


def scope_of(st, **filters):
    return S.build_scope(st, {**router.empty_route("q"), **filters}, {}, SOURCES)


def ids_where(st, sql, params=()):
    return sorted(r["member_id"] for r in st.q(f"SELECT member_id FROM members WHERE {sql}", params))


def test_who_filters(st):
    m = st.members[1]
    assert sorted(scope_of(st, member_state=[m["member_state_name"]]).ids) == ids_where(st, "member_state_name = ?", [m["member_state_name"]])
    assert sorted(scope_of(st, ep_group=[m["ep_group"]]).ids) == ids_where(st, "ep_group = ?", [m["ep_group"]])
    assert sorted(scope_of(st, party=[m["party"]]).ids) == ids_where(st, "party = ?", [m["party"]])
    assert sorted(scope_of(st, tobacco_searched=True).ids) == ids_where(st, "tobacco_searched")
    assert sorted(scope_of(st, tobacco_searched=False).ids) == ids_where(st, "NOT tobacco_searched")
    both = scope_of(st, member_state=[m["member_state_name"]], ep_group=[m["ep_group"]])
    assert both.ids == [m["member_id"]] or m["member_id"] in both.ids
    assert scope_of(st).ids is None   # no who filter: everyone
    assert scope_of(st, member_state=["Atlantis"]).ids == []


def test_scope_describes_the_eu(st):
    m = st.members[0]
    sc = scope_of(st, member_state=[m["member_state_name"]], tobacco_searched=False, platform=["LinkedIn"])
    parts = {p["key"]: p["value"] for p in S.describe(sc, st, "q")["parts"]}
    assert parts["member_state"] == m["member_state_name"] and parts["platform"] == "LinkedIn"
    assert parts["tobacco_searched"] == "not searched for tobacco ties"
    assert "from " + m["member_state_name"] in S.describe_filters(sc.f)


def test_tables_grouped_and_ranked(st):
    f = scope_of(st).f
    by_state = R.run_table(st, {"target": "members", "metric": "count", "group_by": "member_state"}, f)
    assert sum(r["n"] for r in by_state["rows"]) == len(st.members) and not by_state["not_applied"]
    assert all(r["all_members"] >= r["n"] for r in by_state["rows"])
    by_group = R.run_table(st, {"target": "members", "metric": "count", "group_by": "ep_group"}, f)
    assert sum(r["n"] for r in by_group["rows"]) == len(st.members)
    ties = R.run_table(st, {"target": "members", "metric": "list", "order_by": "tie_score", "desc": True, "ranked": True}, f)
    assert ties["rows"] and "tie_score" in ties["rows"][0]
    ev = R.run_table(st, {"target": "evidence", "metric": "list"}, f)
    assert len(ev["rows"]) == st.q("SELECT count(*) AS n FROM evidence WHERE point_type = 'evidence'")[0]["n"]


def test_platform_measures_are_rows(st):
    """followers / posts / reactions: summed over the chosen platforms, from platform_stats (KAI: a column per platform)."""
    f = scope_of(st, platform=["Instagram"]).f
    t = R.run_table(st, {"target": "members", "metric": "list", "order_by": "posts", "desc": True, "ranked": True}, f)
    assert not t["not_applied"]   # the measure applies the platform filter
    want = {r["member_id"]: r["posts"] for r in st.q("SELECT member_id, posts FROM platform_stats WHERE platform = 'Instagram' "
                                                     "AND period = 'all' AND posts IS NOT NULL")}
    got = {st.names.full[ST.name_key(r["name_en"])][0]: r["posts"] for r in t["rows"]}
    assert got == want
    every = R.run_table(st, {"target": "members", "metric": "list", "order_by": "posts", "desc": True, "ranked": True}, scope_of(st).f)
    assert sum(r["posts"] or 0 for r in every["rows"]) == st.q("SELECT sum(posts) AS n FROM platform_stats WHERE period = 'all'")[0]["n"]
    per_state = R.run_table(st, {"target": "members", "metric": "list", "group_by": "member_state", "order_by": "posts"}, f)
    assert sum(r["posts"] or 0 for r in per_state["rows"]) == sum(want.values())


def test_stance_tables(st):
    f = scope_of(st, platform=["Facebook"]).f
    t = R.run_table(st, {"target": "members", "metric": "list", "order_by": "pct_critical", "desc": True, "ranked": True}, f)
    assert t["target"] == "themes" and all(r["platform"] == "Facebook" and r["platform_comments"] >= R.FEW_COMMENTS for r in t["rows"])
    crit = scope_of(st, sentiment=["critical"]).f
    themes = R.run_table(st, {"target": "themes", "metric": "count"}, crit)
    assert themes["rows"][0]["themes"] == st.q("SELECT count(*) AS n FROM themes WHERE sentiment = 'criticised'")[0]["n"]


def test_member_records_and_cards(st):
    for m in st.members:
        rec = R.member_context(st, m["member_id"], with_evidence=True, f={})
        text = rec["text"]
        assert m["name_en"] in text and m["member_state_name"] in text and "searched for tobacco ties" in text
        for word in ("prefecture", "Diet", "LDP", "¥", "Yahoo", "caucus"):
            assert word not in text, (word, text)
    mid = next(m["member_id"] for m in st.members if m["analysis_id"])
    card = R.member_card(st, mid, {})
    assert card and card[0]["md"]["point_type"] == "overview" and "()" not in card[0]["text"]
    assert {p["md"]["point_type"] for p in card} >= {"overview", "theme"}
    li = R.member_card(st, mid, scope_of(st, platform=["LinkedIn"]).f)
    assert all(p["md"].get("platform") in (None, "LinkedIn") for p in li)


def test_change_over_time(st):
    f = scope_of(st).f
    t = R.change_table(st, {"measures": ["sentiment", "activity"]}, f)
    assert t["totals"]["comments_a"] > 0 and t["totals"]["comments_b"] > 0 and "first 3 months" in t["description"]
    assert "posts_a" in t["totals"] and not t["not_applied"]
    a, b = R.dashboard_periods(st)
    assert R._days(a) == 91 and R._days(b) == 92   # the dashboard's windows: 90 and 91 days after / before the ends
    one = R.change_table(st, {"measures": ["activity"]}, scope_of(st, platform=["Instagram"]).f)
    assert not one["not_applied"]
    mid = max(st.members, key=lambda m: m.get("comments_total") or 0)["member_id"]   # a named member: the themes that moved most
    named = R.change_table(st, {"measures": ["sentiment"]}, scope_of(st, member_ids=[mid]).f)
    assert named["rows"] and all(n.startswith("- ") for n in named["notes"])


def test_who_lookups(st):
    ids, log, unmatched = st.resolve_who(committees=[{"name": "Foreign Affairs", "role": "member"}])
    want = sorted(r["member_id"] for r in st.q("SELECT member_id FROM committees WHERE committee = 'Foreign Affairs' AND role = 'member'"))
    assert sorted(ids) == want and not unmatched
    ids, log, unmatched = st.resolve_who(posts=[{"title": None, "rank": "quaestor", "area": None, "current": None}])
    assert ids == [] and unmatched   # nobody in the sample holds one: said, not guessed
    ids, _, _ = st.resolve_who(committees=[{"name": "Space Travel", "role": "any"}])
    assert ids == []


def test_router_schema_is_eu(st):
    props = router.schema(st.enums)["properties"]
    for gone in ("prefecture", "caucus", "yahoo_lean", "yahoo_searched", "districts", "roles", "issues_overview"):
        assert gone not in props
    assert props["platform"]["items"]["enum"] == ["Facebook", "Instagram", "X", "YouTube", "LinkedIn", "TikTok"]
    assert set(props["member_state"]["items"]["enum"]) == set(st.enums["member_state"])
    assert "plenary" in props["point_type"]["items"]["enum"] and "diet" not in props["point_type"]["items"]["enum"]


def test_a_table_grouped_by_two_things_counts_every_combination(st):
    """group_by + then_by (the reading's list, 7 Dec 2026): one row per EP group AND category, every combination, each count the
    data's; the categories are never merged into one number per group (c-long-02)."""
    cats = sorted({r["tobacco_seat"] for r in st.q("SELECT DISTINCT tobacco_seat FROM members WHERE tobacco_seat IS NOT NULL")})[:5]
    f = scope_of(st, tobacco_seat=cats).f
    t = R.run_table(st, {"target": "members", "metric": "count", "group_by": "ep_group", "then_by": ["tobacco_seat"]}, f)
    marks = ", ".join("?" * len(cats))
    want = {(r["ep_group"], r["tobacco_seat"]): r["n"] for r in st.q(
        f"SELECT ep_group, tobacco_seat, count(*) AS n FROM members WHERE tobacco_seat IN ({marks}) GROUP BY ep_group, tobacco_seat", cats)}
    assert {(r["ep_group"], r["tobacco_seat"]): r["n"] for r in t["rows"]} == want and want
    assert "grouped by ep_group, tobacco_seat" in t["description"]
    one = R.run_table(st, {"target": "members", "metric": "count", "group_by": "ep_group"}, f)
    assert "tobacco_seat" not in (one["rows"][0] if one["rows"] else {}), "one grouping: as before"


def test_a_table_grouped_by_two_things_also_gives_each_ones_totals(st):
    """By EP group AND member state, the per-group totals still come with it (8 Dec 2026: c-brief-01 couldn't say which EP group
    voted against most from the cross table alone)."""
    f = scope_of(st).f
    t = R.run_table(st, {"target": "members", "metric": "count", "group_by": "ep_group", "then_by": ["member_state"]}, f)
    want = {r["ep_group"]: r["n"] for r in st.q("SELECT ep_group, count(*) AS n FROM members GROUP BY ep_group")}
    assert {r["ep_group"]: r["n"] for r in t["by_each"]["ep_group"]} == want
    assert sum(r["n"] for r in t["by_each"]["member_state"]) == len(st.members)
    assert R.run_table(st, {"target": "members", "metric": "count", "group_by": "ep_group"}, f)["by_each"] == {}, "one grouping: none"


def test_votes_per_member_carry_each_members_position(st):
    """"How did each of them vote?" (9 Dec 2026): a vote table grouped by member counted "1 vote" per MEP without the position, as
    any who-grouping but party, EP group and member state did. Per who-grouping, every position is its own row, the data's count."""
    file = st.q("SELECT split_part(file, ' — ', 1) AS f, COUNT(*) AS n FROM votes GROUP BY 1 ORDER BY 2 DESC LIMIT 1")[0]["f"]
    f = scope_of(st).f
    want = {(r["name_en"], r["position"]): r["n"] for r in st.q(
        "SELECT m.name_en, v.position, COUNT(*) AS n FROM votes v JOIN members m USING(member_id) "
        "WHERE split_part(v.file, ' — ', 1) = ? GROUP BY m.name_en, v.position", [file])}
    for gb, col in (("member", "name_en"), ("gender", None), ("tobacco_seat", None)):
        t = R.run_table(st, {"target": "votes", "metric": "count", "group_by": gb, "vote_files": [file]}, f)
        assert t["rows"] and all("position" in r for r in t["rows"]), gb
        if col:
            assert {(r["member"], r["position"]): r["n"] for r in t["rows"]} == want and want
    # position asked again as a further grouping comes once, not twice
    t = R.run_table(st, {"target": "votes", "metric": "count", "group_by": "member", "then_by": ["position"], "vote_files": [file]}, f)
    assert {(r["member"], r["position"]): r["n"] for r in t["rows"]} == want
