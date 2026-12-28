"""app/store.py on maia-db: KAI's SQL and Chroma calls answered by Postgres. Runs against the local sample (maia-db's
local_db.sh, 5 MEPs loaded by maia-ingest); skipped when it isn't running. No OpenAI calls: query vectors are taken from
the stored ones.

  ../.venv/bin/python -m pytest tests/test_store.py      (maia-db: bash local_db.sh test-db first)
"""
import os

import psycopg
import pytest

# the tests' own database (maia-db: bash local_db.sh test-db), never the real data: set here, whatever MAIA_DATABASE_URL says
URL = os.environ["MAIA_DATABASE_URL"] = os.environ.get("MAIA_TEST_DATABASE_URL", "postgresql://maia_read:local-read@localhost:5433/maia_test")

try:
    psycopg.connect(URL, connect_timeout=2).close()
except psycopg.OperationalError:
    pytest.skip("the tests' database isn't there (maia-db: bash local_db.sh start && bash local_db.sh test-db)", allow_module_level=True)

from app import store as S   # noqa: E402
from app.shared import CARDS, COMMENTS, PLATFORM_CARDS, PLATFORM_POSTS, POST_TOPICS   # noqa: E402


@pytest.fixture(scope="module")
def st():
    return S.Store()


def vector_of(st, view, where_sql, params=()):
    """A stored vector to search with (so no embedding call): (its id parts, the vector as a list)."""
    row = st.pool.rows(f"SELECT *, embedding::text AS v FROM api.{view} WHERE {where_sql} AND embedding IS NOT NULL LIMIT 1", params)[0]
    return row, [float(x) for x in row["v"].strip("[]").split(",")]


def test_sql_translation():
    assert S.pg_sql("SELECT 1 FROM t WHERE a LIKE ? AND b = ?") == "SELECT 1 FROM t WHERE a ILIKE %s AND b = %s"
    assert S.pg_sql("SELECT '50%' WHERE x NOT LIKE ?") == "SELECT '50%%' WHERE x NOT ILIKE %s"
    assert S.pg_sql("a ILIKE ?") == "a ILIKE %s"   # already Postgres: left alone


def test_members_and_kai_sql(st):
    assert len(st.members) == 5 and all(m["member_id"].isdigit() for m in st.members)
    one = st.members[0]
    # SQLite's LIKE ignored case: so must this
    assert st.q("SELECT member_id FROM members WHERE name_en LIKE ?", [f"%{one['name_en'].lower()}%"])[0]["member_id"] == one["member_id"]
    assert st.q("SELECT in_period('2025-06', ?, ?) AS ok", ["2025-01-01", "2025-12-31"])[0]["ok"] == 1
    assert st.q("SELECT in_period(date, ?, ?) AS ok FROM evidence LIMIT 1", [None, None])[0]["ok"] in (0, 1)
    pct = st.q("SELECT ROUND(SUM(share) * 100, 1) AS pct FROM themes")[0]["pct"]
    assert isinstance(pct, float)   # numeric comes back as float, as from SQLite
    assert st.enums["member_state"] and st.enums["prefecture"] == st.enums["member_state"]
    assert st.build("run_id")


def test_names(st):
    m = st.members[0]
    given, surname = S.name_parts(m["name_en"])
    assert surname and surname == surname.upper()
    assert S.name_parts("Erika MUSTER FRAU") == ("Erika", "MUSTER FRAU")   # (invented names: none of an MEP in tests or code)
    assert S.name_parts("Jan MUSTERMANN") == ("Jan", "MUSTERMANN")
    found, unclear = st.resolve_map([m["name_en"], m["name_en"].lower()])
    assert set(found.values()) == {m["member_id"]} and not unclear
    found, _ = st.resolve_map([surname.title()])
    assert found.get(surname.title()) == m["member_id"]


def test_counts_and_metadata(st):
    counts = st.counts()
    assert counts[CARDS] > 0 and counts[COMMENTS] > 0 and counts[PLATFORM_CARDS] > 0 and counts[PLATFORM_POSTS] > 0 \
        and counts[POST_TOPICS] > 0
    assert st.cols[CARDS].metadata["embed_dims"] == 1024 and st.cols[CARDS].metadata["source_sha"]


def test_comment_search_finds_itself(st):
    row, vec = vector_of(st, "comments_search", "TRUE")
    own_id = f"{row['member_id']}:{row['platform_key']}:{row['comment_key']}"
    for where in (None, {"member_id": str(row["member_id"])},
                  {"$and": [{"member_id": {"$in": [str(row["member_id"]), "1"]}}, {"platform": row["platform"]}]}):
        r = st.cols[COMMENTS].query(query_embeddings=[vec], n_results=5, where=where, include=["documents", "metadatas", "distances"])
        assert r["ids"][0][0] == own_id, where
        assert r["distances"][0][0] < 1e-3 and r["distances"][0] == sorted(r["distances"][0])
        md = r["metadatas"][0][0]
        assert md["member_id"] == str(row["member_id"]) and md["platform"] == row["platform"]
    got = st.cols[COMMENTS].get(ids=[own_id, "999:x:nothing"], include=["documents", "metadatas"])
    assert got["ids"] == [own_id] and got["documents"][0] == row["document"]


def test_comment_search_uses_the_right_index(st):
    _, vec = vector_of(st, "comments_search", "TRUE")
    v = "[" + ",".join(map(str, vec)) + "]"
    coarse = "\n".join(r["QUERY PLAN"] for r in st.pool.rows(
        "EXPLAIN SELECT comment_key FROM api.comments_search WHERE embedding IS NOT NULL "
        "ORDER BY binary_quantize(embedding)::bit(1024) <~> binary_quantize(%s::halfvec(1024))::bit(1024) LIMIT 400", [v]))
    assert "comments_meaning" in coarse   # the binary HNSW index, through the view
    narrow = "\n".join(r["QUERY PLAN"] for r in st.pool.rows(
        "EXPLAIN SELECT comment_key FROM api.comments_search WHERE member_id = ANY(%s) ORDER BY embedding <=> %s::halfvec(1024) LIMIT 5",
        [[256810], v]))
    assert "comments_pkey" in narrow or "Bitmap" in narrow or "Seq Scan" in narrow   # the member's rows, ranked exactly


def test_card_filters(st):
    cards = st.cols[CARDS]
    mid = st.members[0]["member_id"]
    mine = cards.get(where={"member_id": mid})
    assert mine["ids"] and all(md["member_id"] == mid for md in mine["metadatas"])
    themes = cards.get(where={"$and": [{"member_id": mid}, {"point_type": "theme"}]})
    assert themes["ids"] and all(md["point_type"] == "theme" for md in themes["metadatas"])
    # KAI's vocabulary (columns) and keys that live in meta (jsonb): equality, $in, $gte, $or
    supportive = cards.get(where={"sentiment": "praised"})
    assert supportive["ids"] and all(md["sentiment"] == "praised" for md in supportive["metadatas"])
    both = cards.get(where={"sentiment": {"$in": ["praised", "criticised"]}})
    assert len(both["ids"]) >= len(supportive["ids"])
    big = cards.get(where={"share_pct": {"$gte": 10}})
    assert big["ids"] and all(md["share_pct"] >= 10 for md in big["metadatas"])
    either = cards.get(where={"$or": [{"source": "public_record"}, {"point_type": "posts_about"}]})
    assert {md["point_type"] for md in either["metadatas"]} <= {"evidence", "plenary", "posts_about"}
    assert cards.get(where={"comments_total": {"$gte": 1}})["ids"]   # a key only in meta
    assert cards.get(where={"member_id": "not-a-number"})["ids"] == []   # a value the column can't hold: nothing, no error
    assert cards.get(where={"no_such_key": 1})["ids"] == []
    assert cards.get(ids=[]) == {"ids": [], "documents": [], "metadatas": []}
    ids = mine["ids"][:3][::-1]
    assert cards.get(ids=ids)["ids"] == ids   # in the order asked


def test_card_search(st):
    row, vec = vector_of(st, "cards_search", "TRUE")
    r = st.cols[CARDS].query(query_embeddings=[vec], n_results=3, where={"member_id": str(row["member_id"])})
    assert r["ids"][0][0] == row["card_id"] and r["distances"][0][0] < 1e-3


def test_platform_posts_ids_with_colons(st):
    row, vec = vector_of(st, "platform_posts_search", "TRUE")
    own = f"{row['platform_key']}:{row['post_id']}"   # LinkedIn post ids may contain ':'
    r = st.cols[PLATFORM_POSTS].query(query_embeddings=[vec], n_results=1)
    assert r["ids"][0][0] == own
    assert st.cols[PLATFORM_POSTS].get(ids=[own])["ids"] == [own]


def test_kai_vocabulary(st):
    """The data in KAI's words, so app/scope.py's rules and gate apply unchanged (maia-db 009)."""
    pts = st.q("SELECT DISTINCT source, point_type FROM cards_search")
    assert {(r["source"], r["point_type"]) for r in pts} <= {("commenters", p) for p in ("theme", "praised", "criticised", "posts_about")} \
        | {("public_record", p) for p in ("evidence", "plenary")}
    assert {r["v"] for r in st.q("SELECT DISTINCT sentiment AS v FROM cards_search WHERE source = 'commenters'")} \
        <= {"praised", "criticised", "mixed", "neutral", "topic"}
    assert {r["v"] for r in st.q("SELECT DISTINCT tobacco_side AS v FROM evidence")} <= {"industry-aligned", "tobacco-control"}
    assert {r["v"] for r in st.q("SELECT DISTINCT platform AS v FROM comment_text")} <= {"Facebook", "Instagram", "X", "YouTube", "LinkedIn", "TikTok"}
    assert st.q("SELECT count(*) AS n FROM evidence WHERE point_type = 'plenary' AND evidence_type = 'Plenary speeches'")[0]["n"] >= 1
    # comment_days adds up to the themed, dated comments
    days = st.q("SELECT sum(comments) AS n FROM comment_days")[0]["n"]
    themed = st.q("SELECT count(*) AS n FROM comment_text WHERE theme_key IS NOT NULL AND comment_ts IS NOT NULL")[0]["n"]
    assert days == themed
    # a comment found by search is the same row in comment_text (one id everywhere)
    hit = st.cols[COMMENTS].get(where={"member_id": st.members[0]["member_id"]}, limit=1)
    assert st.q("SELECT id FROM comment_text WHERE id = ?", [hit["ids"][0]])


def test_read_only(st):
    with pytest.raises(psycopg.Error):
        st.q("DELETE FROM public.members")


def test_the_legend_values_are_choices_even_when_nobody_holds_them(st):
    """store.enums = the values members hold + the dashboard's legend (country file): on WREN's 6-MP test data "Mixed record" was
    not a choice, so "how many have a mixed record?" was read as a category the data had, 1 instead of 0 (15 Dec 2026)."""
    from app.country import C
    from app import router
    from app.skills.complex import skill as tools
    for key, legend in C["legend"].items():
        held = st.distinct(key)
        assert set(held) <= set(legend), f"a {key} the data holds is not in the country file's legend: {set(held) - set(legend)}"
        assert set(legend) <= set(st.enums[key]) and set(held) == set(st.held[key])
    # what the planner can choose (complex mode's plan_schema, names as router.wire sends them)
    step = tools.plan_schema(st)["properties"]["steps"]["items"]["properties"]
    assert {router.wire(v) for v in C["legend"]["tobacco_seat"]} <= set(step["tobacco_category"]["items"]["enum"])


def test_with_record_is_the_categories_of_meps_with_evidence(st):
    """scope.WITH_RECORD (country file tobacco.with_record) against the data: a member has evidence exactly when their category is
    one of these."""
    from app.scope import WITH_RECORD
    rows = st.q("SELECT tobacco_seat, tobacco_evidence_items FROM members WHERE tobacco_seat IS NOT NULL")
    assert rows
    for r in rows:
        assert (r["tobacco_seat"] in WITH_RECORD) == bool(r["tobacco_evidence_items"]), r
