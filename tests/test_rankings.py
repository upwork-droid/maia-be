"""A ranking as the reader sees it (30 Dec 2026, "tell me about the Commissioners that are the most active"): the place and the number it
stands on, its top when no number was asked, and the dates it covers. Expected numbers are counted here by SQL, on the tables."""
import os

import psycopg
import pytest

URL = os.environ["MAIA_DATABASE_URL"]
try:
    with psycopg.connect(URL, connect_timeout=2) as _c:
        HELD = _c.execute("SELECT to_regprocedure('api.shown_role()') IS NOT NULL").fetchone()[0]
except psycopg.OperationalError:
    pytest.skip("the tests' database isn't there (maia-db: bash local_db.sh test-db)", allow_module_level=True)

from app import main, retriever as R, roles, store as ST   # noqa: E402
from app.route import shape   # noqa: E402

RANGE = {"mep": "mep_id < 990001", "commissioner": "mep_id >= 990001"}


def sql(q, *a):
    with psycopg.connect(URL) as conn:
        return conn.execute(q, a).fetchall()


@pytest.fixture(params=["mep", "commissioner"])
def store(request):
    if request.param == "commissioner" and not (HELD and sql("SELECT 1 FROM public.members WHERE mep_id >= 990001 LIMIT 1")):
        pytest.skip("no Commissioners in this database")
    return ST.Store(request.param)


def ranking(**kw):
    return {"target": "members", "metric": "list", "group_by": None, "order_by": "posts", "desc": True, "ranked": True, "limit": 10, "ties": True, **kw}


def shown(table, store):
    lines = main.member_list(table, store).splitlines()
    return lines[0], [[c.strip() for c in x.strip("|").split("|")] for x in lines[2:] if not x.startswith("|---")]


@pytest.mark.parametrize("platforms", [[], ["Instagram"]])
def test_a_ranking_shows_the_place_and_the_number(store, platforms):
    """(expected: the dashboard's own counts per member, platform_stats, whole period)"""
    want = dict(sql(f"SELECT m.name, sum(s.posts) FROM public.members m JOIN public.platform_stats s USING (mep_id) WHERE m.{RANGE[store.role]} "
                    "AND s.period = 'all' AND (%s::text[] = '{}' OR s.platform = ANY(%s)) GROUP BY 1", [p.lower() for p in platforms], [p.lower() for p in platforms]))
    head, (cols, *rows) = shown(R._run_table(store, ranking(limit=3, ties=False), {"platform": platforms}), store)
    assert cols[:3] == ["#", "MEP", "Posts"] and "ranked by posts" in head and "highest first" in head
    assert ("on Instagram" in head) == bool(platforms)
    got = [int(r[2].replace(",", "")) for r in rows]
    assert got == sorted(want.values(), reverse=True)[:3] and all(want[r[1]] == n for r, n in zip(rows, got))
    assert [int(r[0]) for r in rows] == [1 + sum(v > n for v in want.values()) for n in got]


def test_the_measures_asked_beside_it_are_columns_too(store):
    """(the comment total is the analysed comments: those with a theme)"""
    t = R._run_table(store, ranking(also_show=["comments_total"]), {})
    _, (cols, *rows) = shown(t, store)
    want = dict(sql(f"SELECT m.name, count(c.theme_key) FROM public.members m LEFT JOIN public.comments c USING (mep_id) WHERE m.{RANGE[store.role]} GROUP BY 1"))
    assert cols[2:4] == ["Posts", "Comments"] and rows and all(int(r[3].replace(",", "")) == want[r[1]] for r in rows)
    assert "rank, posts, comments, name" in main.list_note(main.member_list(t, store), t, store)


def test_a_plain_list_is_as_before(store):
    head, (cols, *rows) = shown(R._run_table(store, ranking(order_by=None, ranked=False), {}), store)
    assert head == f"**The {len(store.members)} MEPs**" and cols[0] == "MEP" and len(rows) == len(store.members)


def test_a_ranking_on_one_platform_by_stance_is_shown_too(store):
    t = R._run_table(store, ranking(order_by="pct_critical"), {"platform": ["Instagram"]})
    if t["rows"]:
        head, (cols, *rows) = shown(t, store)
        assert "on Instagram" in head and cols[2] == "Critical comments (%)" and [r[2] for r in rows] == [str(x["pct_critical"]) for x in t["rows"]]
    both = {**t, "rows": t["rows"] * 2}
    assert main.member_list(both, store) is None, "a row per platform is no list of members"


def test_level_with_the_last_is_never_cut():
    rows = [{"n": x} for x in (5, 4, 2, 2, 2, 1)]
    cut = lambda k, ties=True: [r["n"] for r in R.with_ties(rows, {"order_by": "n", "limit": k, "ties": ties})]   # noqa: E731
    assert cut(3) == [5, 4, 2, 2, 2] and cut(2) == [5, 4] and cut(6) == cut(9) == [5, 4, 2, 2, 2, 1]
    assert R.with_ties([], {"order_by": "n", "limit": 3, "ties": True}) == []


def test_the_dates_are_the_datas_and_said(store):
    a, b = sql(f"SELECT min(posted_at)::date, max(posted_at)::date FROM public.platform_posts WHERE {RANGE[store.role]}")[0]
    words = store.data_dates()
    assert f"{a.day} {a:%B %Y}" in words and f"{b.day} {b:%B %Y}" in words
    t = R._run_table(store, ranking(), {})
    assert words in t["description"] and words in main.member_list(t, store).splitlines()[0]
    assert words not in R._run_table(store, ranking(order_by="age"), {})["description"], "an age has no period"


def test_the_length_is_the_questions_or_the_top():
    from types import SimpleNamespace as NS

    def length(limit, listed=(), group_by=(), **out):
        t = shape.table_from_route({"target": "members", "metric": "list", "group_by": list(group_by), "rank_by": "posts", "direction": "highest_first", "limit": limit})
        r = NS(out={"query_type": "count_rank", "table": t, "date_from": None, "date_to": None, "vote_position": None, **out}, question="q", history=[],
               t=t, listed=list(listed), ask=None, refused=False)
        shape.votes(r)
        return t.get("limit"), bool(t.get("ties"))
    assert length(None) == (shape.TOP_ROWS, True) and length(5) == (5, False) and length(1) == length(None)
    assert length(0, group_by=["member"]) == length(0) and length(None, group_by=["member", "party"]) == length(None), "one row per member either way"
    assert length(0)[0] >= 27 and length(None, listed=range(14)) == (14, False)
    assert length(None, population_protocol=True) == (None, False), "a plan's own step keeps its rows"


@pytest.mark.parametrize("target, group, by", [("member_platforms", ["member"], "posts"), ("member_platforms", [], "posts"), ("members", ["member"], "posts"),
                                               ("evidence", [], "evidence_items"), ("evidence", ["member"], "evidence_items"), ("themes", ["member"], "comments_total")])
def test_a_ranking_is_shown_whichever_table_the_reading_named(store, target, group, by):
    """(2 of 20 readings of the reported question named the table per platform, grouped by member; 30 Dec 2026)"""
    from types import SimpleNamespace as NS
    if target == "evidence" and store.role != "mep":
        pytest.skip("no tobacco evidence was collected for the Commissioners")
    t = shape.table_from_route({"target": target, "metric": "list", "group_by": group, "rank_by": by, "direction": "highest_first", "limit": None})
    shape.votes(NS(out={"query_type": "count_rank", "table": t, "date_from": None, "date_to": None, "vote_position": None}, question="q", history=[], t=t,
                   listed=[], ask=None, refused=False))
    assert (t["limit"], t["ties"]) == (shape.TOP_ROWS, True)
    t["limit"] = 2
    _, (cols, *rows) = shown(R._run_table(store, t, {}), store)
    want = {"posts": f"SELECT m.name, sum(s.posts) FROM public.members m JOIN public.platform_stats s USING (mep_id) WHERE m.{RANGE[store.role]} AND s.period = 'all' GROUP BY 1",
            "evidence_items": f"SELECT m.name, count(*) FROM public.members m JOIN public.evidence e USING (mep_id) WHERE m.{RANGE[store.role]} GROUP BY 1",
            "comments_total": f"SELECT m.name, count(c.theme_key) FROM public.members m JOIN public.comments c USING (mep_id) WHERE m.{RANGE[store.role]} GROUP BY 1"}[by]
    want = dict(sql(want))
    got = [int(r[2].replace(",", "")) for r in rows]
    top = sorted(want.values(), reverse=True)
    assert want and cols[:2] == ["#", "MEP"] and len(rows) >= min(2, len(want)) and got == top[:len(got)] and all(want[r[1]] == n for r, n in zip(rows, got))


def test_reactions_are_whole_numbers(store):
    _, (cols, *rows) = shown(R._run_table(store, ranking(order_by="reactions"), {}), store)
    want = dict(sql(f"SELECT m.name, sum(s.reactions) FROM public.members m JOIN public.platform_stats s USING (mep_id) WHERE m.{RANGE[store.role]} "
                    "AND s.period = 'all' GROUP BY 1"))
    assert cols[2] == "Reactions" and rows and all(r[2] == f"{int(want[r[1]]):,}" for r in rows)


def test_a_share_is_shown_with_its_comments(store):
    _, (cols, *rows) = shown(R._run_table(store, ranking(order_by="pct_critical"), {}), store)
    want = dict(sql(f"SELECT m.name, count(c.theme_key) FROM public.members m JOIN public.comments c USING (mep_id) WHERE m.{RANGE[store.role]} GROUP BY 1"))
    assert cols[2:4] == ["Critical comments (%)", "Comments"] and rows and all(r[3] == f"{want[r[1]]:,}" for r in rows)


def test_the_fewest_says_what_the_bottom_is_when_only_its_top_is_shown(store):
    low = sql(f"SELECT min(n) FROM (SELECT count(theme_key) n FROM public.comments WHERE {RANGE[store.role]} GROUP BY mep_id HAVING count(theme_key) > 0) x")[0][0]
    t = R._run_table(store, ranking(order_by="comments_total", desc=False, limit=1), {})
    assert len(t["rows"]) < t["total_rows"] and f"at least {low:,} analysed comments" in t["description"]


def test_a_group_is_read_as_this_roles_people_carry_it(store):
    """"Which S&D Commissioners …" was answered "there are none": the Parliament's long name had replaced the Commissioners' own"""
    from app.route import who
    from app.route.who import C
    held = dict(sql(f"SELECT ep_group, count(*) FROM public.members WHERE {RANGE[store.role]} AND ep_group IS NOT NULL GROUP BY 1"))
    known = 0
    for g, aliases in C["parties"]["aliases"].items():
        mine = [h for h in held if h == g or h.lower() in aliases]
        read = who.who_words(store, f"which {aliases[0]} people post the most?")["ep_group"]
        assert read == (mine or [g])
        known += len(mine)
    assert known


def test_the_average_asked_with_a_ranking_is_said_over_everyone(store):
    """(the average over every member, not over the rows shown)"""
    n, avg = sql(f"SELECT count(*), round(avg(p), 1) FROM (SELECT sum(s.posts) p FROM public.members m JOIN public.platform_stats s USING (mep_id) "
                 f"WHERE m.{RANGE[store.role]} AND s.period = 'all' GROUP BY m.mep_id) x")[0]
    t = R._run_table(store, ranking(limit=1, ties=False, with_average=True), {})
    assert t["averages"]["posts"] == {"average": float(avg), "members": n} and str(float(avg)) in t["description"]
    text = main.member_list(t, store)
    assert "**Average posts: " in text and f"(all {n} " in text and text.count("\n| ") == 2
    assert not R._run_table(store, ranking(limit=1, ties=False), {})["averages"]
