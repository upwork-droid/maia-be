"""One scope per question: who, which platforms, which period, which stance, which sources. Built once (build_scope), used by
every path that collects material (the Chroma / SQL clauses below), checked once more before the answer (enforce), and shown
under the answer (describe). Plan: docs/retriever_restructure_plan.md.

Everything the answer model reads has a rule here, in code:
  cards, comments, evidence -> RULES (the gate runs them on every item)
  member records            -> RECORD_SECTIONS (a record is built from named sections, each allowed or not)
  evidence                  -> read_evidence, evidence_sql: every read of it, for tables, records and attached evidence
  tables                    -> table_sql: adds each filter's condition and records that it did; a filter it didn't add gets the table refused
The retriever writes no filter condition of its own (tests/test_offline.py fails if it does): a new filter or path goes through here.
tests/test_offline.py reads the final text the model receives and fails when any of these lets through what a filter forbids.
"""
import calendar
import copy
import dataclasses
import datetime
import re

from .country import C
from .shared import PLATFORM_NAMES, SENTIMENT_TO_STANCE, to_sentiment

# the categories that are a tobacco record (country file tobacco.with_record): "MEPs with evidence" is these together. Was a prefix
# test on the names ("Not searched", "Searched:"); the country file names them, as WREN's does (15 Dec 2026)
WITH_RECORD = tuple(C["tobacco"]["with_record"])

# who: national party, EP group, member state, gender, tobacco group (+ tobacco_searched, a yes / no). EU, 24 Nov 2026: KAI's
# prefecture, LDP caucus, Yahoo web search and political-fund payments have no EU counterpart and are gone
FILTER_KEYS = ("party", "ep_group", "member_state", "gender", "tobacco_seat", "tobacco_side", "strength", "point_type", "platform", "sentiment")
PLATFORM_WORD = re.compile(r"\b(Facebook|Instagram|YouTube|X|LinkedIn|TikTok)\b")
CROSS_PLATFORM_POINTS = ("praised", "criticised", "posts_about")   # comment-card points with no platform field
IGNORABLE = ("members", "party", "ep_group", "member_state", "gender", "tobacco_seat", "platform", "sentiment", "period",
             "tobacco_side", "strength", "evidence_types", "point_type", "tobacco_searched")   # parts "✕" can remove


# ---------------------------------------------------------------- dates: one reading of a period and of a record's date
_YMD = re.compile(r"(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?")
_YEARS = re.compile(r"(\d{4})\s*[–—~-]\s*(\d{4})")


def normal_date(d, end=False):
    """'2026' / '2026-02' / '2026-02-08' -> a full date (the first day, or with end=True the last day, of what it names); anything
    else -> None, so a period that can't be read is never claimed in the answer ("2026" used to filter nothing and still be shown)."""
    m = _YMD.fullmatch(str(d or "").strip()[:10])
    if not m:
        return None
    y, mo, da = int(m[1]), int(m[2]) if m[2] else (12 if end else 1), None
    try:
        da = int(m[3]) if m[3] else (calendar.monthrange(y, mo)[1] if end else 1)
        return datetime.date(y, mo, da).isoformat()
    except ValueError:
        return None


def record_span(d):
    """A record's date as printed ('2024-10-15', '2026-05', '2025', '2010–2015') -> (first day, last day); undated -> None."""
    s = str(d or "").strip()
    m = _YEARS.fullmatch(s)
    if m:
        return f"{m[1]}-01-01", f"{m[2]}-12-31"
    lo, hi = normal_date(s), normal_date(s, end=True)
    return (lo, hi) if lo and hi else None


def in_period(d, date_from, date_to):
    """Does a record's date fall in the period? A range counts when it overlaps. None = undated (each use decides what that means)."""
    span = record_span(d)
    if span is None:
        return None
    return not ((date_from and span[1] < date_from) or (date_to and span[0] > date_to))


def in_period_sql(d, date_from, date_to):
    """The same rule in SQL (registered on the connection): 1 only for a dated record in the period."""
    return 1 if in_period(d, date_from, date_to) else 0


# ---------------------------------------------------------------- merging the inputs
def merge_filters(user, route, ignore=()):
    """User-ticked filters win, field by field; the router fills the rest. `ignore`: parts the user removed with ✕ under an
    answer: the router's value for them is dropped (a ticked value is removed by unticking, in the panel)."""
    user = user or {}
    r = dict(route)
    for part in ignore or ():
        if part == "members":
            r["member_ids"] = []
        elif part == "period":
            r["date_from"] = r["date_to"] = None
        elif part == "tobacco_searched":
            r[part] = None
        elif part in IGNORABLE:
            r[part] = []
    f = {k: list(user.get(k) or r.get(k) or []) for k in FILTER_KEYS}
    f["sentiment"] = to_sentiment(f["sentiment"])   # card words (supportive / critical …) or internal ones
    f["member_ids"] = list(user.get("member_id") or r.get("member_ids") or [])
    f["evidence_types"] = list(r.get("evidence_types") or [])
    f["tobacco_searched"] = user.get("tobacco_searched") if user.get("tobacco_searched") is not None else r.get("tobacco_searched")
    points = [p for p in ("praised", "criticised") if p in f["point_type"]]
    if points and not f["sentiment"] and "sentiment" not in (ignore or ()):
        f["sentiment"] = points   # "only what they're praised for" is the stance rule too: for comments, cards and tables alike
    f["date_from"] = normal_date(user.get("date_from") or r.get("date_from"))
    f["date_to"] = normal_date(user.get("date_to") or r.get("date_to"), end=True)
    return f


# kind of active filter -> the material that can't satisfy it, so it is left out of the question altogether
# a stance is the commenters' (an MEP's own post has none); tobacco-evidence filters fit evidence only (24 Nov: own posts)
EXCLUDES = {"platform": ("evidence",), "stance": ("evidence", "post"), "comment_point": ("evidence", "post"), "period": ("comment_card",),
            "evidence": ("comment", "comment_card", "post"), "posts_only": ("comment", "post"), "own_posts_only": ("comment", "comment_card", "evidence")}
SOURCE_OF = {"comment": "comments", "comment_card": "comment_cards", "evidence": "tobacco", "post": "posts"}
SOCIAL_POINTS = {"praised", "criticised", "posts_about", "theme"}   # the comment cards' points
OWN_POINTS = {"own_posts"}                                        # the MEPs' own posts and platform cards
EVIDENCE_POINTS = {"evidence", "plenary"}


def text_sources_for(scope, text_sources):
    """The text sources worth searching under the scope. A question limited to the MEPs' own words (point types evidence, plenary,
    own posts) never searches the comments or comment cards: the gate drops all of it (_rule_point_type), and the topic search
    over 12M comments for 18 topic words took 227 s for nothing ("What do MEPs themselves say about the TED?", 27 Nov)."""
    out = [x for x in scope.sources if x in text_sources]
    points = set(scope.f.get("point_type") or [])
    if points and not points & SOCIAL_POINTS:
        out = [x for x in out if x not in ("comments", "comment_cards")]
    return out
EVIDENCE_FILTERS = ("tobacco_side", "strength", "evidence_types", "point_type")
PLENARY_SUMMARY = "Plenary speeches"   # the summary record per member (maia-db 009); "Plenary speech (…)" items are the dashboard's own


def filter_groups(f):
    """Which kinds of filter are active: the words EXCLUDES and RECORD_SECTIONS speak in."""
    points = set(f.get("point_type") or [])
    on_evidence = points and points <= EVIDENCE_POINTS
    return {name for name, on in (("platform", f.get("platform")), ("stance", f.get("sentiment")), ("period", f.get("date_from") or f.get("date_to")),
                                  ("evidence", f.get("tobacco_side") or f.get("strength") or f.get("evidence_types") or on_evidence),
                                  ("comment_point", points and points <= SOCIAL_POINTS),
                                  ("posts_only", points and points <= {"posts_about"}),
                                  ("own_posts_only", points and points <= OWN_POINTS)) if on}


def compatible_sources(sources, f):
    """Sources whose material can satisfy every active filter (EXCLUDES). Exact SQL tables stay available through "facts"."""
    gone = {SOURCE_OF[m] for g in filter_groups(f) for m in EXCLUDES[g]}
    return [s for s in sources if s not in gone]


def platforms_of(f):
    return (f or {}).get("platform") or []


def stance_on(f):
    return bool((f or {}).get("sentiment"))


def period_of(f):
    """[from, to], or None when no period is active."""
    return [f.get("date_from"), f.get("date_to")] if f and (f.get("date_from") or f.get("date_to")) else None


def asked_stances(f):
    """The stance filter in the comment cards' words (supportive · critical · mixed · neutral): what a ranking by stance ranks on."""
    return [SENTIMENT_TO_STANCE.get(s, s) for s in (f or {}).get("sentiment") or []]


def with_period(f, date_from, date_to):
    """The same filters over one period instead: a change answer's examples come from each of the periods it compares."""
    return {**(f or {}), "date_from": date_from, "date_to": date_to}


def fetch_wider(f):
    """Filters applied after the fetch (a platform named in a card's text, printed dates) need a bigger fetch to keep enough."""
    return bool(platforms_of(f) or period_of(f))


def evidence_filter_on(f):
    return "evidence" in filter_groups(f)


def tobacco_filter_on(f):
    return evidence_filter_on(f) or bool(f.get("tobacco_seat")) or f.get("tobacco_searched") is not None


def describes_group(f):
    return tobacco_filter_on(f) or any(f.get(k) for k in ("party", "ep_group", "member_state", "gender"))


def evidence_asked(f):
    """A question about particular evidence: its cards themselves are the answer."""
    return bool(f.get("evidence_types") or "evidence" in (f.get("point_type") or []))


def _evidence_types(f):
    """The plenary speech items ("Plenary speech (…)") and the summary record together count once: as the dashboard's items."""
    types = list(f.get("evidence_types") or [])
    if len(types) > 1 and any(t.startswith("Plenary speech") for t in types) and "plenary" not in (f.get("point_type") or []):
        return [t for t in types if t != PLENARY_SUMMARY]
    return types


def evidence_sql(f, a="e", items_only=True):
    """Every condition an evidence row must meet, as (conditions, params): the one meaning of side, strength, type, point type and period,
    for tables, groups, records and attached evidence alike. items_only: count the dashboard's items, not the speech summaries, unless
    speeches are asked about. The period is always the last condition."""
    types = _evidence_types(f)
    pts = [p for p in f.get("point_type") or [] if p in EVIDENCE_POINTS]
    if not pts and items_only:
        pts = ["plenary"] if types == [PLENARY_SUMMARY] else ["evidence", "plenary"] if PLENARY_SUMMARY in types else ["evidence"]
    conds, params = [], []
    for col, vals in (("point_type", pts), ("tobacco_side", f.get("tobacco_side")), ("strength", f.get("strength")), ("evidence_type", types)):
        if vals:
            conds.append(f"{a}.{col} IN ({','.join('?' * len(vals))})")
            params += list(vals)
    if period_of(f):
        conds.append(f"in_period({a}.date, ?, ?) = 1")
        params += period_of(f)
    return conds, params


def _evidence_exists(f, alias):
    """The same evidence predicate for member groups and tables; named members keep their identity even when no evidence matches."""
    if not evidence_filter_on(f):
        return None, []
    conds, params = evidence_sql(f, "ex")
    return f"EXISTS (SELECT 1 FROM evidence ex WHERE ex.member_id = {alias}.member_id AND {' AND '.join(conds)})", params

def read_evidence(store, f, member_ids, by="strength"):
    """The evidence rows of these members under the question's filters: the only way evidence is read for records and attached evidence."""
    if not member_ids or not record_allows(f, "evidence_lines"):
        return []
    conds, params = evidence_sql(f, "e", items_only=False)
    order = "(e.strength = 'strong') DESC, e.date DESC" if by == "strength" else "e.date DESC"
    where = [f"e.member_id IN ({','.join('?' * len(member_ids))})"] + conds
    return store.q(f"SELECT e.* FROM evidence e WHERE {' AND '.join(where)} ORDER BY {order}", list(member_ids) + params)


VOTE_FILES = (C.get("votes") or {}).get("files") or {}
FINAL_VOTE_MARKS = (C.get("votes") or {}).get("final_vote_marks") or []


def vote_sql(f, a="v"):
    """The roll-call votes a question means: its files, and the final votes or the amendments (votes.file = '<file> — <part>').
    f["vote_files"] / f["vote_part"]: from the table's spec (router.py), not filters on any material (run_table passes them).
    Without this every vote question counted all 32 votes of three files together (h-num-03: 495 'against' for one file, 27 Nov)."""
    where, params = [], []
    files = [x for x in f.get("vote_files") or [] if x in VOTE_FILES]
    if files:
        where.append(f"split_part({a}.file, ' — ', 1) IN ({','.join('?' * len(files))})")
        params += files
    if f.get("vote_position") in ("for", "against", "abstention", "did not vote"):
        where.append(f"{a}.position = ?")   # "the MEPs who voted against": one position (router.VOTED_HOW)
        params.append(f["vote_position"])
    final = " OR ".join(f"{a}.file LIKE ?" for _ in FINAL_VOTE_MARKS)
    if FINAL_VOTE_MARKS and f.get("vote_part") == "final":
        where.append(f"({final})")
        params += [f"%{m}%" for m in FINAL_VOTE_MARKS]
    elif FINAL_VOTE_MARKS and f.get("vote_part") == "amendments":
        where.append(f"NOT ({final})")
        params += [f"%{m}%" for m in FINAL_VOTE_MARKS]
    return where, params


def votes_counted(f):
    """How a votes table's description names what it counts."""
    files = [x for x in f.get("vote_files") or [] if x in VOTE_FILES] or list(VOTE_FILES)
    part = {"final": "the final vote", "amendments": "the amendment and paragraph votes"}.get(f.get("vote_part"), "every vote (final and amendments)")
    pos = f" (only the MEPs who voted {f['vote_position']})" if f.get("vote_position") in ("for", "against") else (
        f" (only the MEPs recorded as '{f['vote_position']}')" if f.get("vote_position") else "")
    # whose votes: maia-db holds the roll-call votes of the MEPs of the searched countries only, so a total here is not the
    # plenary's (the country background has that): an answer gave the plenary's 439 for a table that said 202 (h-num-03, 29 Nov)
    who = f"; covers only the MEPs of the {len(C['institution'].get('searched_countries') or [])} searched countries, not the whole plenary"
    return f"{part} on " + "; ".join(files) + pos + who


def read_votes(store, f, member_id):
    """The member's votes on tobacco files under the question's filters (the period): the only way votes are read for a record.
    The final votes come first (the record shows the first few): 8 of 32 were otherwise mostly amendment votes."""
    if not record_allows(f, "votes"):
        return []
    where, params = ["v.member_id = ?"], [member_id]
    if period_of(f):
        where.append("in_period(v.date, ?, ?) = 1")
        params += period_of(f)
    final = " OR ".join("v.file LIKE ?" for _ in FINAL_VOTE_MARKS) or "FALSE"
    return store.q(f"SELECT v.file, v.date, v.position FROM votes v WHERE {' AND '.join(where)} "
                   f"ORDER BY ({final}) DESC, v.date DESC, v.file", params + [f"%{m}%" for m in FINAL_VOTE_MARKS])


def platform_rows(f, rows, key="platform"):
    """Rows that hold one platform each (per-platform counts, moods): those on the chosen platforms."""
    return [r for r in rows if not platforms_of(f) or r[key] in platforms_of(f)]


def without_stance(f):
    """The scope's other filters: a theme chosen for its stance already fixes the stance of its comments."""
    return dict(f, sentiment=[])


def theme_stats_allowed(f):
    """A theme's counts cover the whole period: under a date only its name and description are true."""
    return not period_of(f)


def theme_where(f, member_ids):
    """The themes table, under the question's stance and platform: (conditions, params)."""
    where, params = [f"member_id IN ({','.join('?' * len(member_ids))})"], list(member_ids)
    for col, vals in (("sentiment", comment_sentiments(f.get("sentiment"))), ("platform", platforms_of(f))):
        if vals:
            where.append(f"{col} IN ({','.join('?' * len(vals))})")
            params += list(vals)
    return where, params


def who_sql(f, alias="m", for_table=False):
    """WHERE clause on the members table for the "who" filters. An evidence filter narrows a group, and in a table ("which of these have
    strong ties"), but never removes a member someone named: their answer says there is nothing of that kind (a filtered record)."""
    where, params = [], []
    exists, exists_params = _evidence_exists(f, alias)
    if exists and (for_table or not f.get("member_ids")):
        where.append(exists)
        params += exists_params
    # member_state: the name as the panel and the router write it ("Germany"); ep_group, party (national): as in the member list
    for key, col in (("party", "party"), ("ep_group", "ep_group"), ("member_state", "member_state_name"), ("gender", "gender"),
                     ("tobacco_seat", "tobacco_seat"), ("member_ids", "member_id")):
        if f.get(key):
            where.append(f'{alias}."{col}" IN ({",".join("?" * len(f[key]))})')
            params += f[key]
    if f.get("tobacco_searched") is not None:   # searched for tobacco ties (12 of 27 countries): KAI's yahoo_searched
        where.append(f"{alias}.tobacco_searched = ?")
        params.append(bool(f["tobacco_searched"]))
    return where, params


def who_member_ids(store, f):
    """None = no "who" filter (all members); [] = filters match nobody. The Commissioners are always named by their ids: 27 people
    among 746, found by the tables' member indexes instead of by reading 12M comments (roles.py)."""
    where, params = who_sql(f)
    if not where:
        return None if getattr(store, "role", "mep") == "mep" else list(store.by_id)
    return [r["member_id"] for r in store.q(f"SELECT m.member_id FROM members m WHERE {' AND '.join(where)}", params)]


# ---------------------------------------------------------------- clause builders (Chroma where / SQL WHERE)
def _ts(d, end=False):
    try:
        t = datetime.datetime.fromisoformat(d)
        if end:
            t += datetime.timedelta(days=1)
        return int(t.replace(tzinfo=datetime.timezone.utc).timestamp())
    except (TypeError, ValueError):
        return None


def _and(clauses):
    clauses = [c for c in clauses if c]
    return None if not clauses else clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _in(field, values):
    return {field: {"$in": list(values)}} if values else None


def stance_first(f):
    """ORDER BY part: with a stance asked for, the themes of exactly that stance first, then the mixed ones it also takes
    (comment_sentiments). Mixed themes on a small platform have big shares (30% of a few LinkedIn comments) and filled every place:
    an MEP's main critical theme on X was left out of "compare that with …" (dashboard_check, 27 Nov)."""
    exact = [SENTIMENT_TO_STANCE.get(x) for x in f.get("sentiment") or [] if x != "mixed" and SENTIMENT_TO_STANCE.get(x)]
    return (f"CASE WHEN stance IN ({','.join(repr(x) for x in exact)}) THEN 0 ELSE 1 END, ") if exact else ""


def comment_sentiments(wanted):
    """What a stance filter selects, everywhere (comments, card search, whole cards, the gate): its own stance + mixed, and never the
    opposite side. Criticised = critical + mixed, praised = supportive + mixed, mixed = mixed only. A comment's stance is its THEME's;
    criticism or praise often sits in a mixed theme (53 of the 134 analysed members have no critical theme at all)."""
    out = list(wanted or [])
    if {"criticised", "praised"} & set(out) and "mixed" not in out:
        out.append("mixed")
    return out


def _evidence_clause(types):
    """Exact evidence types -> search clause. Plenary summaries are 'plenary' points (no evidence_type field on the card)."""
    if not types:
        return None
    others = [t for t in types if t != PLENARY_SUMMARY]
    parts = ([{"evidence_type": {"$in": others}}] if others else []) + ([{"point_type": "plenary"}] if PLENARY_SUMMARY in types else [])
    return parts[0] if len(parts) == 1 else {"$or": parts}


def _platform_clause(platforms):
    """Card points of the chosen platforms: themes by their field; the cross-platform points (no platform field) are fetched too
    and kept only when their text names the platform (on_platforms, applied by the fetcher and the gate)."""
    if not platforms:
        return None
    return {"$or": [{"platform": {"$in": list(platforms)}}, {"point_type": {"$in": list(CROSS_PLATFORM_POINTS)}}]}


def _commenters_clause(clause, branches):
    """A condition on comment cards only. Searched together with tobacco evidence (which has no stance or platform) it must not
    switch off, nor shut the evidence out."""
    if not clause or "commenters" not in branches:
        return None
    return clause if branches == ["commenters"] else {"$or": [{"source": "public_record"}, clause]}


def card_where(f, member_ids, branches, point_types=None):
    tobacco_only = branches == ["public_record"]
    pts = point_types or f.get("point_type") or []
    if f.get("sentiment") and not point_types:
        # "criticised" is a sentiment: it already selects the criticised points AND the critical themes, so a point_type of
        # praised / criticised would only shut out the themes
        pts = [p for p in pts if p not in ("praised", "criticised")]
    return _and([
        _in("member_id", member_ids),
        _in("source", branches) if len(branches) < 2 else None,
        _in("point_type", pts),
        _commenters_clause(_in("sentiment", comment_sentiments(f.get("sentiment"))), branches),
        _commenters_clause(_platform_clause(f.get("platform")), branches),
        _in("tobacco_side", f.get("tobacco_side")) if tobacco_only else None,
        _in("strength", f.get("strength")) if tobacco_only else None,
        _evidence_clause(_evidence_types(f)) if tobacco_only else None,
    ])


def comment_where(f, member_ids):
    lo, hi = _ts(f.get("date_from")), _ts(f.get("date_to"), end=True)
    return _and([
        _in("member_id", member_ids),     # set at ingest from the file's analysis_id via id_map.csv; each comment stores both
        _in("platform", f.get("platform")),
        _in("sentiment", comment_sentiments(f.get("sentiment"))),
        {"comment_ts": {"$gte": lo}} if lo else None,
        {"comment_ts": {"$lt": hi}} if hi else None,
    ])


def comment_sql_filter(f, member_ids):
    """comment_where() for the comment_text table: (\"a AND b\", params). Same member / platform / stance / date filters."""
    lo, hi = _ts(f.get("date_from")), _ts(f.get("date_to"), end=True)
    parts, params = [], []
    for col, vals in (("member_id", member_ids), ("platform", f.get("platform")), ("sentiment", comment_sentiments(f.get("sentiment")))):
        if vals is not None and vals != []:
            vals = list(vals)
            parts.append(f"{col} IN ({','.join('?' * len(vals))})")
            params += vals
    if lo:
        parts.append("comment_ts >= ?"); params.append(lo)
    if hi:
        parts.append("comment_ts < ?"); params.append(hi)
    return " AND ".join(parts), params


def post_where(f, member_ids):
    """The MEPs' own posts and platform cards (collections platform_posts / platform_cards): members, platforms and the period, in
    the search itself (applied after it, the closest few could all fall outside the period). A platform card has no date: it
    covers the whole period, so a period leaves it out (as the gate's rule)."""
    return _and([_in("member_id", member_ids), _in("platform", f.get("platform")),
                 {"date": {"$gte": f["date_from"]}} if f.get("date_from") else None,
                 {"date": {"$lte": f["date_to"]}} if f.get("date_to") else None])


# the sql tool's views (maia-db 024, skills/sql_rows.py): which columns each filter narrows. members has no platform or date;
# themes no date (a theme spans the period); only comments have a reception (their theme's stance)
ASK_VIEWS = {"members": {"member": "member_id"},
             "posts": {"member": "member_id", "platform": "platform", "date": "posted_at"},
             "comments": {"member": "member_id", "platform": "platform", "date": "commented_at", "stance": "reception"},
             "themes": {"member": "member_id", "platform": "platform", "stance": "reception"}}
_PLATFORM_KEY = {name.lower(): key for key, name in PLATFORM_NAMES.items()}


def ask_member_ids(store, f, member_ids=None):
    """The MEPs the sql tool may read (None = every MEP): the plan step's group ANDed with the panel's who-filters. Its views
    (ask_views) and its searches by meaning (sql_rows.near) both take them from here."""
    who = who_member_ids(store, f)
    ids = None if member_ids is None else [str(i) for i in member_ids]
    if who is not None:
        keep = {str(i) for i in who}
        ids = [i for i in (ids if ids is not None else sorted(keep)) if i in keep]
    return ids


def ask_views(store, f, member_ids=None):
    """The sql tool's views narrowed to the scope, as {view: (WHERE, params)} with named placeholders (%(scope_…)s), for the views
    a filter narrows. f: the panel's filters (merge_filters with no reading: the question's own conditions are the query's to
    write); member_ids: the group a plan step works within (None = every MEP), ANDed with the panel's who-filters (who_sql). The
    sql tool wraps the query with these, so a query the AI writes reads only what the panel allows, whatever it names."""
    ids = ask_member_ids(store, f, member_ids)
    params = {}
    if ids is not None:
        params["scope_members"] = [int(i) for i in ids]
    plats = [_PLATFORM_KEY.get(str(p).lower(), str(p).lower()) for p in platforms_of(f)]
    if plats:
        params["scope_platforms"] = plats
    if f.get("date_from"):
        params["scope_from"] = f["date_from"]
    if f.get("date_to"):
        params["scope_to"] = (datetime.date.fromisoformat(f["date_to"]) + datetime.timedelta(days=1)).isoformat()
    stances = [SENTIMENT_TO_STANCE.get(x, x) for x in comment_sentiments(f.get("sentiment"))]
    if stances:
        params["scope_stances"] = stances
    out = {}
    for view, cols in ASK_VIEWS.items():
        where = []
        if "scope_members" in params:
            where.append(f"{cols['member']} = ANY(%(scope_members)s::int[])")
        if "platform" in cols and "scope_platforms" in params:
            where.append(f"{cols['platform']} = ANY(%(scope_platforms)s::text[])")
        if "date" in cols and "scope_from" in params:
            where.append(f"{cols['date']} >= %(scope_from)s::date")
        if "date" in cols and "scope_to" in params:
            where.append(f"{cols['date']} < %(scope_to)s::date")
        if "stance" in cols and "scope_stances" in params:
            where.append(f"{cols['stance']} = ANY(%(scope_stances)s::text[])")
        if where:
            out[view] = (" AND ".join(where), {k: v for k, v in params.items() if f"%({k})s" in " ".join(where)})
    return out


def on_platforms(p, platforms):
    """A comment-card point on the chosen platforms: a theme by its platform; a point spanning platforms (praised, criticised,
    posts about) only when its text names one of them (decided 29 Oct: a summary of all platforms can't be credited to one)."""
    if not platforms:
        return True
    if p["md"].get("platform"):
        return p["md"]["platform"] in platforms
    if p["md"].get("point_type") == "overview":   # the member card's own overview line: built for the chosen platforms
        return True
    return bool(set(PLATFORM_WORD.findall((p.get("text") or "").split("|", 2)[-1])) & set(platforms))


# ---------------------------------------------------------------- the rules: every part of the scope x every kind of material
def kind_of(p):
    if p["kind"] == "comment":
        return "comment"
    return {"commenters": "comment_card", "public_record": "evidence", "own_posts": "post"}.get(p["md"].get("source"))


def _rule_source(s, p):
    need = {"comment": ("comments",), "comment_card": ("comment_cards",), "evidence": ("tobacco", "facts"), "post": ("posts",)}[kind_of(p)]
    return None if set(need) & set(s.sources) else "source not chosen"


def _rule_members(s, p):
    mid = p["md"].get("member_id")
    return "member outside the scope" if s.ids is not None and (not mid or mid not in s.ids) else None


def _rule_platform(s, p):
    if not s.platforms:
        return None
    return "material has no selected platform" if kind_of(p) == "evidence" else (
        "platform outside the scope" if not on_platforms(p, s.platforms) else None)


def _rule_comment_date(s, p):
    lo, hi = s.period
    ts = p["md"].get("comment_ts")
    if not (lo or hi):
        return None
    return "date outside the period" if not ts or (lo and ts < lo) or (hi and ts >= hi) else None


def _rule_post_date(s, p):
    """A single post by its date; a platform card summarises the whole period, so not under a date filter."""
    if not (s.f.get("date_from") or s.f.get("date_to")):
        return None
    if p["md"].get("category") != "post":
        return "whole-period summary under a date filter"
    return "date outside the period" if in_period(p["md"].get("date"), s.f.get("date_from"), s.f.get("date_to")) is not True else None


def _rule_comment_card_date(s, p):
    return "whole-period summary under a date filter" if any(s.f.get(k) for k in ("date_from", "date_to")) else None


def _rule_record_date(s, p):
    if not (s.f.get("date_from") or s.f.get("date_to")):
        return None
    return "date outside the period" if in_period(p["md"].get("date"), s.f.get("date_from"), s.f.get("date_to")) is not True else None


def _rule_stance(s, p):
    """Criticised / praised also take mixed themes (comment_sentiments). A posts-about point has no stance ("topic"), so it is out
    when a stance is asked for; the card's overview line is built for the chosen scope."""
    want = comment_sentiments(s.f.get("sentiment"))
    if not want:
        return None
    if kind_of(p) == "evidence":
        return "material has no selected stance"
    if not p["md"].get("sentiment"):
        return "material has no selected stance"
    return None if p["md"]["sentiment"] in want else "stance outside the scope"


def _rule_evidence_value(key, label):
    def rule(s, p):
        want = s.f.get(key) or []
        if not want:
            return None
        if kind_of(p) != "evidence":
            return f"material has no selected {label}"
        return None if p["md"].get(key) in want else f"{label} outside the scope"
    return rule


def _rule_evidence_type(s, p):
    want = _evidence_types(s.f)
    if not want:
        return None
    if kind_of(p) != "evidence":
        return "material has no selected evidence type"
    ordinary = [x for x in want if x != PLENARY_SUMMARY]
    ok = p["md"].get("evidence_type") in ordinary or (PLENARY_SUMMARY in want and p["md"].get("point_type") == "plenary")
    return None if ok else "evidence type outside the scope"


def _rule_point_type(s, p):
    want = set(s.f.get("point_type") or [])
    if not want:
        return None
    kind, point = kind_of(p), p["md"].get("point_type")
    evidence_want, social_want = want & EVIDENCE_POINTS, want & SOCIAL_POINTS
    if kind == "post":
        return None if want & OWN_POINTS else "point type outside the scope"
    if kind == "evidence":
        return None if point in evidence_want else "point type outside the scope"
    if not social_want:
        return "point type outside the scope"
    if kind == "comment":   # raw comments are examples behind a theme or a stance; "what they post about" has none
        return None if want - {"posts_about"} else "point type outside the scope"
    if point in social_want:
        return None
    # A praised/criticised request intentionally includes its matching platform themes as the detailed basis for that summary point.
    if point == "theme" and social_want & {"praised", "criticised"} and p["md"].get("sentiment") in comment_sentiments(social_want):
        return None
    return "point type outside the scope"


# Every active scope part has an explicit rule for every material kind. NOT_APPLICABLE remains as a completeness assertion.
KINDS = ("comment", "comment_card", "evidence", "post")
RULES = {
    "source":   {k: _rule_source for k in KINDS},
    "members":  {k: _rule_members for k in KINDS},
    "platform": {k: _rule_platform for k in KINDS},
    "period":   {"comment": _rule_comment_date, "comment_card": _rule_comment_card_date, "evidence": _rule_record_date, "post": _rule_post_date},
    "stance":   {k: _rule_stance for k in KINDS},
    "tobacco_side": {k: _rule_evidence_value("tobacco_side", "tobacco side") for k in KINDS},
    "strength": {k: _rule_evidence_value("strength", "evidence strength") for k in KINDS},
    "evidence_types": {k: _rule_evidence_type for k in KINDS},
    "point_type": {k: _rule_point_type for k in KINDS},
}
NOT_APPLICABLE = {}
# every filter -> the part of RULES that enforces it; None = it only narrows the search or defines a group, and must not hide a listed
# member's other evidence, so the gate does not apply it. A new filter without a line here fails the tests.
FILTER_PART = {"party": "members", "ep_group": "members", "member_state": "members", "gender": "members", "tobacco_seat": "members",
               "member_ids": "members", "tobacco_searched": "members", "platform": "platform", "sentiment": "stance", "date_from": "period",
               "date_to": "period", "tobacco_side": "tobacco_side", "strength": "strength", "point_type": "point_type",
               "evidence_types": "evidence_types"}


# ---------------------------------------------------------------- member records and tables: what each filter allows
# section of a member record -> the kinds of filter it can't satisfy, so it is left out. Who someone is holds under every filter. Where a
# section has dates or platforms, the record also narrows it (evidence by date, per-platform lines by platform).
# "own_posts_only" ("only their own posts"): the record keeps who they are and their platform figures, nothing else
RECORD_SECTIONS = {
    "identity":         (),
    "not_analysed":     (),
    "tobacco_summary":  ("platform", "stance", "period", "evidence", "comment_point", "own_posts_only"),   # all-time totals of all evidence
    "followers":        ("stance", "period", "evidence"),
    "comment_overview": ("platform", "stance", "period", "evidence", "own_posts_only"),   # all platforms, all stances, the whole period
    "comment_counts":   ("stance", "period", "evidence", "own_posts_only"),
    "mood":             ("stance", "period", "evidence", "own_posts_only"),
    "evidence_lines":   ("platform", "stance", "comment_point", "own_posts_only"),
    "votes":            ("platform", "stance", "comment_point", "evidence", "own_posts_only"),   # roll-call votes: dated, no platform, no commenter stance
}


def record_allows(f, section):
    groups = filter_groups(f or {})
    return not groups & set(RECORD_SECTIONS[section])


STANCE_MEASURE = {"pct_critical": "criticised", "pct_supportive": "praised"}
TABLE_FILTERS = {"sentiment": "sentiment", "platform": "platform", "date": "date_from", "tobacco_side": "tobacco_side", "strength": "strength",
                 "evidence_types": "evidence_types", "point_type": "point_type"}
STAT_EXPR = {"industry_evidence": "COALESCE((SELECT ind FROM ev WHERE ev.member_id = m.member_id), 0)",
             "control_evidence": "COALESCE((SELECT ctrl FROM ev WHERE ev.member_id = m.member_id), 0)",
             "tie_score": "(COALESCE((SELECT ind FROM ev WHERE ev.member_id = m.member_id), 0) - COALESCE((SELECT ctrl FROM ev WHERE ev.member_id = m.member_id), 0))",
             "evidence_items": "COALESCE((SELECT n FROM ev WHERE ev.member_id = m.member_id), 0)"}


def evidence_stats(f):
    """(WITH clause, params): each member's evidence counted under the question's filters, so a ranking measures what the filter allows."""
    conds, params = evidence_sql(f, "e")
    return (f"WITH ev AS (SELECT e.member_id, SUM(e.tobacco_side = 'industry-aligned') AS ind, SUM(e.tobacco_side = 'tobacco-control') AS ctrl, "
            f"COUNT(*) AS n FROM evidence e WHERE {' AND '.join(conds)} GROUP BY e.member_id) "), params


# per-platform measures (maia-db 010: platform_stats rows): ranked over the chosen platforms, all of them when none is chosen
PLATFORM_MEASURES = ("followers", "posts", "reactions")


def table_target(store, target, f):
    """A question naming evidence types is about the evidence rows."""
    return "evidence" if f.get("evidence_types") and target == "members" else target

# a topic count's two materials (retriever.topic_mentions_table): the target as table_sql knows it -> the material's alias
TOPIC_TARGETS = {"topic_comments": "c", "topic_posts": "p"}


def table_sql(target, f, order_by=None, measure=None):
    """A table's WHERE: (conditions, params, what it applied). Each filter is added here and recorded as it is added, so a table can't
    claim a filter its SQL doesn't have; anything not recorded gets it refused (unapplied, then enforce). measure = the column a
    ranking or a group total is computed from (order_by is set for rankings only)."""
    active = [k for k in EVIDENCE_FILTERS if f.get(k)]
    where, params = who_sql({**f, **{k: [] for k in EVIDENCE_FILTERS}}, for_table=True)   # who it is about
    done, period = set(), period_of(f)

    def add(cond, vals, name):
        where.append(cond)
        params.extend(vals)
        done.add(name)
    if target == "evidence":
        conds, vals = evidence_sql(f)
        where += conds
        params += vals
        done |= {k for k in active if k != "point_type"} | ({"date"} if period else set())
        if set(f.get("point_type") or []) <= EVIDENCE_POINTS:
            done.add("point_type")
    elif target == "members":
        exists, vals = _evidence_exists(f, "m")
        if exists:
            where.append(exists)
            params += vals
            done |= {k for k in active if k != "point_type"} | ({"point_type"} if set(f.get("point_type") or []) <= EVIDENCE_POINTS else set())
            if period:
                done.add("date")
        if period and order_by in STAT_EXPR:   # the ranking itself counts the period's evidence
            done.add("date")
        if STANCE_MEASURE.get(order_by) in (f.get("sentiment") or []):
            done.add("sentiment")
            if set(f.get("point_type") or []) <= {"praised", "criticised"}:
                done.add("point_type")
        # a per-platform measure (followers, posts, reactions) is summed over the chosen platforms (retriever.platform_measure):
        # the platform filter IS applied by the measure ("who has the most Instagram followers?")
        if platforms_of(f) and (measure or order_by) in PLATFORM_MEASURES:
            done.add("platform")
    elif target in ("themes", "stance_ranking"):
        stance = f.get("sentiment") or []
        if stance and target == "themes":   # a count of themes stays exact: critical themes, without mixed
            add(f"t.sentiment IN ({','.join('?' * len(stance))})", stance, "sentiment")
        elif stance and STANCE_MEASURE.get(order_by) in stance:   # (a ranking: its own measure)
            done.add("sentiment")
        if platforms_of(f):
            add(f"t.platform IN ({','.join('?' * len(platforms_of(f)))})", platforms_of(f), "platform")
        if "sentiment" in done and set(f.get("point_type") or []) <= {"theme", "praised", "criticised"} \
                or not stance and set(f.get("point_type") or []) <= {"theme"}:
            done.add("point_type")
    elif target == "votes":   # votes v JOIN members m: who as for members, which votes, the period on the vote's date (last)
        w, p = vote_sql(f)
        if w:
            where += w
            params += p
            done.add("votes")
        # the members' evidence, as for a members table: "do MEPs who meet tobacco companies vote against tobacco taxes?" is the votes
        # of the MEPs with that evidence. Not applied before, the votes table was refused or the filter dropped (c-shape-03, 2 Dec 2026)
        exists, vals = _evidence_exists(f, "m")
        if exists:
            where.append(exists)
            params += vals
            done |= {k for k in active if k != "point_type"} | ({"point_type"} if set(f.get("point_type") or []) <= EVIDENCE_POINTS else set())
        if period:
            add("in_period(v.date, ?, ?) = 1", period, "date")
    elif target == "change":   # comment_days cd JOIN members m (retriever.change_table): who as for members, the platform on cd
        exists, vals = _evidence_exists(f, "m")
        if exists:
            where.append(exists)
            params += vals
            done |= {k for k in active if k != "point_type"} | ({"point_type"} if set(f.get("point_type") or []) <= EVIDENCE_POINTS else set())
        if platforms_of(f):
            add(f"cd.platform IN ({','.join('?' * len(platforms_of(f)))})", platforms_of(f), "platform")
        if period:
            done.add("date")        # a period alone is the later of the two the table compares (retriever.change_periods)
        if f.get("sentiment"):
            done.add("sentiment")   # the table gives every stance's share, the one asked about included
            if set(f.get("point_type") or []) <= {"praised", "criticised"}:
                done.add("point_type")   # "only what they're praised for" IS that stance here, the one the rows rank on (19 Nov)
    elif target == "member_platforms" and platforms_of(f):
        add(f"mp.platform IN ({','.join('?' * len(platforms_of(f)))})", platforms_of(f), "platform")
    elif target in TOPIC_TARGETS:
        # a topic count (retriever.topic_mentions_table: comment_text c, or platform_posts_search p, with no members join: counting
        # 12M comments through the join took 87 s, 1 Dec 2026). Who: as for members, as a member_id subquery; then the material's
        # own platform, period and (comments) stance. Phase 4
        a = TOPIC_TARGETS[target]
        exists, vals = _evidence_exists(f, "m")
        if exists:
            where.append(exists)
            params += vals
            done |= {k for k in active if k != "point_type"} | ({"point_type"} if set(f.get("point_type") or []) <= EVIDENCE_POINTS else set())
        if where:
            where[:] = [f"{a}.member_id::text IN (SELECT m.member_id FROM members m WHERE {' AND '.join(where)})"]
        if platforms_of(f):
            add(f"{a}.platform IN ({','.join('?' * len(platforms_of(f)))})", platforms_of(f), "platform")
        if target == "topic_comments" and f.get("sentiment"):
            stances = comment_sentiments(f["sentiment"])   # as every comment search: the stance asked + mixed
            add(f"c.sentiment IN ({','.join('?' * len(stances))})", stances, "sentiment")
        if target == "topic_posts" and set(f.get("point_type") or []) <= OWN_POINTS and f.get("point_type"):
            done.add("point_type")   # their own posts ARE the material counted
        if period:
            lo, hi = (_ts(f.get("date_from")), _ts(f.get("date_to"), end=True)) if target == "topic_comments" else period
            conds = [(f"{a}.comment_ts >= ?" if target == "topic_comments" else f"{a}.date >= ?", lo),
                     (f"{a}.comment_ts < ?" if target == "topic_comments" else f"{a}.date <= ?", hi)]
            for cond, v in conds:
                if v:
                    where.append(cond)
                    params.append(v)
            done.add("date")
    return where, params, done


def unapplied(f, done):
    """The active filters a table didn't apply: refused, because a number that ignores a ticked filter looks filtered."""
    return [k for k, key in TABLE_FILTERS.items() if k not in done and (f.get(key) or (k == "date" and f.get("date_to")))]


def filters_applied(f, done):
    """The filters to name in a table's description: who it covers, and what its SQL really applied."""
    who = {k: f[k] for k in ("party", "ep_group", "member_state", "gender", "tobacco_seat", "member_ids", "tobacco_searched") if f.get(k) not in (None, [], "")}
    votes = {"votes counted": votes_counted(f)} if "votes" in done else {}
    return {**who, **votes, **{TABLE_FILTERS[k]: f[TABLE_FILTERS[k]] for k in done if k not in ("date", "votes") and f.get(TABLE_FILTERS[k])}}


# ---------------------------------------------------------------- the scope object
@dataclasses.dataclass
class Scope:
    f: dict                      # the merged filters (panel ticks win, the router fills the rest)
    ids: list | None             # every member in scope (None = everyone, [] = nobody): who filters + named members, by SQL
    sources: list                # the effective sources ("Search in")
    origin: dict                 # part -> "panel" | "chip" | "question" | "list"

    @property
    def named(self):
        return self.f["member_ids"]

    @property
    def platforms(self):
        return self.f.get("platform") or []

    @property
    def period(self):
        return _ts(self.f.get("date_from")), _ts(self.f.get("date_to"), end=True)

    def narrow(self, store, part, value):
        """The same scope with one part replaced (a described group's members, one compared party), members re-resolved."""
        f = dict(self.f, **{part: value})
        return Scope(f, who_member_ids(store, f), self.sources, dict(self.origin))

    def allows(self, p):
        """Is this item (comment, card point, evidence) inside the scope? None = yes, else the reason. RULES decides."""
        kind = kind_of(p)
        if kind is None:
            return "material of an unknown kind"
        for part in RULES:
            rule = RULES[part][kind]
            why = rule(self, p) if rule else None
            if why:
                return why
        return None


def keep_items(f, items, parts=("platform", "period", "stance", "point_type")):
    """The same rules as the gate, at the fetch: items filtered after a search or a read by id, so a fetch keeps enough and the gate drops nothing."""
    s = Scope(f, None, ["comments", "comment_cards", "tobacco", "facts", "posts"], {})
    return [p for p in items if not any(RULES[part][kind_of(p)](s, p) for part in parts if kind_of(p))]


def build_scope(store, route, user_filters, sources, ignore=(), member_from=None):
    """The scope of one question, from the panel (ticks; the member chip only when accepted), the router (the question and the
    conversation) and the parts the user removed with ✕."""
    f = merge_filters(user_filters, route, ignore)
    user = user_filters or {}
    origin = {}
    for part in ("party", "ep_group", "member_state", "gender", "tobacco_seat", "platform", "sentiment", "tobacco_side", "strength", "evidence_types", "point_type", "tobacco_searched"):
        if f.get(part) not in (None, []):
            origin[part] = "panel" if user.get(part) not in (None, []) else "question"
    if f.get("date_from") or f.get("date_to"):
        origin["period"] = "panel" if (user.get("date_from") or user.get("date_to")) else "question"
    if f["member_ids"]:
        origin["members"] = (("chip" if member_from == "chip" else "panel") if user.get("member_id")
                             else "list" if isinstance(route.get("listed_ref"), dict)
                             else "chosen" if route.get("who_chosen") else "conversation" if route.get("focus_kept") else "question")
    ids = who_member_ids(store, f)
    reference = route.get("population_ids")
    if reference is not None:
        allowed = set(reference)
        ids = [mid for mid in (ids if ids is not None else reference) if mid in allowed]
        f["member_ids"] = ids
        origin["members"] = "list"
    return Scope(f, ids, compatible_sources(sources, f), origin)


def _table_member_id(store, row):
    if not store:
        return None
    name = row.get("name_en") or row.get("member")
    if not name:
        return None
    for m in store.members:
        if m.get("name_en") == name:
            return m.get("member_id")
    return ""



def table_row_reason(scope, table, row, store=None):
    """Validate the filter-bearing fields of a generated table row independently of its SQL builder."""
    f = scope.f
    mid = _table_member_id(store, row)
    if scope.ids is not None and mid is not None and (not mid or mid not in scope.ids):
        return "table member outside the scope"
    for key in ("party", "ep_group", "member_state", "gender", "tobacco_seat", "tobacco_side", "strength"):
        value = row.get(key)
        if f.get(key) and value not in (None, "") and value not in f[key]:
            return f"table {key} outside the scope"
    if f.get("platform") and row.get("platform") not in (None, "") and row.get("platform") not in f["platform"]:
        return "table platform outside the scope"
    stance = row.get("sentiment") or row.get("stance")
    if f.get("sentiment") and stance:
        internal = comment_sentiments(f["sentiment"])
        accepted = set(internal) | {SENTIMENT_TO_STANCE.get(x, x) for x in internal}
        if stance not in accepted:
            return "table stance outside the scope"
    if (f.get("date_from") or f.get("date_to")) and row.get("date") not in (None, "") \
            and in_period(row.get("date"), f.get("date_from"), f.get("date_to")) is not True:
        return "table date outside the scope"
    if f.get("evidence_types") and row.get("evidence_type") not in (None, ""):
        ordinary = [x for x in f["evidence_types"] if x != PLENARY_SUMMARY]
        if row["evidence_type"] not in ordinary and not (PLENARY_SUMMARY in f["evidence_types"] and row.get("point_type") == "plenary"):
            return "table evidence type outside the scope"
    return None



def enforce(scope, res, store=None):
    """The gate: drops anything outside the scope from what the answer model will read, and reports it. In normal running it drops
    nothing; a drop means a path did not apply the scope (logged, and a failure in the tests)."""
    drops = []
    people = getattr(store, "by_id", None)
    for key in ("passages", "comments"):
        keep = []
        for p in res.get(key) or []:
            why = scope.allows(p)
            mid = (p.get("md") or {}).get("member_id")
            if not why and people and mid and str(mid) not in people:   # one role per question (roles.py)
                why = "someone of another role"
            if why:
                drops.append({"id": p["id"], "via": p.get("via", "?"), "why": why})
            else:
                keep.append(p)
        res[key] = keep
    if "facts" not in scope.sources and res.get("members"):
        drops += [{"id": m["id"], "via": "member record", "why": "source not chosen"} for m in res["members"]]
        res["members"] = []
    if scope.ids is not None:
        keep = []
        for m in res.get("members") or []:
            if m["id"] in scope.ids:
                keep.append(m)
            else:
                drops.append({"id": m["id"], "via": "member record", "why": "member outside the scope"})
        res["members"] = keep
    table = res.get("table")
    if table and table.get("not_applied"):
        res.setdefault("table_rejections", []).append({"reason": "unapplied filters",
            "filters": list(table["not_applied"]), "table": copy.deepcopy(table)})
        res["table"] = None
        # the table IS the answer (a count, a change): say why there is none, never "I found nothing" (19 Nov)
        # … unless the platform's own material answers it: "which of their Facebook posts got the most comments?" or "who posts most
        # about tobacco on Facebook?" have the MEPs' Facebook cards (top posts, tobacco) and posts, which name the posts and their
        # comment counts; refusing threw those away and said the data wasn't recorded that way (h-f11, h-e07, 27 Nov)
        plats = set(platforms_of(scope.f))
        own = [p for p in res.get("passages") or [] if plats and (p.get("md") or {}).get("platform") in plats
               and ((p.get("md") or {}).get("point_type") == "own_posts" or (p.get("md") or {}).get("source") in ("platform", "own_posts"))]
        if own and set(table["not_applied"]) <= {"platform", "point_type"} and res.get("query_type") == "count_rank":
            res.setdefault("limits", []).append(
                f"no table counts this per platform; the answer comes from the MEPs' own {', '.join(sorted(plats))} posts and their "
                "platform cards (top posts, what they post about, tobacco), which give the posts and their comment counts")
        elif res.get("query_type") in ("count_rank", "change_over_time") or table.get("target") == "change":
            res["table_refused"] = table["not_applied"]
            res["passages"], res["comments"], res["members"] = [], [], []
        table = None
    if table:
        bad = [(i, table_row_reason(scope, table, row, store)) for i, row in enumerate(table.get("rows") or [])]
        bad = [(i, why) for i, why in bad if why]
        if bad:
            res.setdefault("table_rejections", []).append({"reason": "row outside scope",
                "rows": bad, "table": copy.deepcopy(table)})
            drops += [{"id": f"table-row-{i + 1}", "via": "table", "why": why} for i, why in bad]
            res["table"] = None   # totals and rows are one unit: never show partially filtered aggregates
            res["scope_error"] = "table filter validation failed"
    return drops


# ---------------------------------------------------------------- what the user and the answer model are told
PLATFORM_ORIGIN = {"panel": "your filter", "chip": "the member you opened", "question": "from the question",
                   "list": "from the list above", "conversation": "from this conversation", "chosen": "your choice"}
POINT_LABELS = {"praised": "what they're praised for", "criticised": "what they're criticised for", "posts_about": "what they post about", "theme": "comment themes",
                "evidence": "tobacco evidence", "plenary": "plenary speeches", "own_posts": "their own posts"}


def describe(scope, store, standalone):
    """The line under the answer: what MAIA understood and searched, each part with where it came from (and ✕ to remove it)."""
    parts = []
    if scope.named:
        names = [f"{store.by_id[i]['name_en']} ({store.by_id[i]['member_state_name']})" for i in scope.named if i in store.by_id]   # who MAIA took them to be
        val = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
        parts.append({"key": "members", "value": val, "origin": scope.origin.get("members", "question")})
    for key, label in (("party", None), ("ep_group", None), ("member_state", None), ("tobacco_seat", None), ("platform", None)):
        if scope.f.get(key):
            parts.append({"key": key, "value": " / ".join(scope.f[key]), "origin": scope.origin.get(key, "question")})
    if scope.f.get("gender"):
        parts.append({"key": "gender", "value": "gender: " + " / ".join(scope.f["gender"]), "origin": scope.origin.get("gender", "question")})
    if scope.f.get("sentiment"):
        parts.append({"key": "sentiment", "value": " / ".join(scope.f["sentiment"]), "origin": scope.origin.get("sentiment", "question")})
    if scope.f.get("tobacco_side"):
        parts.append({"key": "tobacco_side", "value": "evidence side: " + " / ".join(scope.f["tobacco_side"]),
                      "origin": scope.origin.get("tobacco_side", "question")})
    if scope.f.get("strength"):
        parts.append({"key": "strength", "value": "evidence strength: " + " / ".join(scope.f["strength"]),
                      "origin": scope.origin.get("strength", "question")})
    if scope.f.get("tobacco_searched") is not None:
        parts.append({"key": "tobacco_searched", "value": "searched for tobacco ties" if scope.f["tobacco_searched"] else
                      "not searched for tobacco ties", "origin": scope.origin.get("tobacco_searched", "question")})
    if scope.f.get("evidence_types"):
        parts.append({"key": "evidence_types", "value": "evidence type: " + " / ".join(scope.f["evidence_types"]),
                      "origin": scope.origin.get("evidence_types", "question")})
    if scope.f.get("point_type"):
        parts.append({"key": "point_type", "value": "only " + " / ".join(POINT_LABELS.get(p, p) for p in scope.f["point_type"]), "origin": scope.origin.get("point_type", "question")})
    if scope.f.get("date_from") or scope.f.get("date_to"):
        parts.append({"key": "period", "value": f"{scope.f.get('date_from') or '…'} to {scope.f.get('date_to') or '…'}",
                      "origin": scope.origin.get("period", "question")})
    if not scope.named and scope.ids is None:
        parts.insert(0, {"key": None, "value": "all members", "origin": None})
    if getattr(store, "role", "mep") != "mep":   # (the panel's Who: ✕ goes back to the MEPs)
        parts = [{"key": "role", "value": "Commissioners", "origin": "panel"}] + [p for p in parts if p["key"]]
    for p in parts:
        p["from"] = PLATFORM_ORIGIN.get(p["origin"]) if p["origin"] else None
    return {"understood": standalone, "parts": parts}


def _either(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " or " + xs[-1]


def describe_filters(f):
    """The filters in plain words, so a forgotten filter is obvious to the reader: every filter that narrows who is in the scope."""
    f = {k: v for k, v in (f or {}).items() if v not in (None, [], "", False) or (k == "tobacco_searched" and v is False)}
    who = (_either(f["party"]) + " members") if f.get("party") else "MEPs"
    if f.get("ep_group"):
        who += " of the " + _either(f["ep_group"])
    if f.get("member_ids"):
        who = f"the {len(f['member_ids'])} member{'s' if len(f['member_ids']) != 1 else ''} you described"
    bits = [who]
    if f.get("gender"):
        bits.append("who are " + _either([g.lower() for g in f["gender"]]))
    if f.get("member_state"):
        bits.append("from " + _either(f["member_state"]))
    if f.get("tobacco_seat"):
        bits.append("in the tobacco group " + _either([f"“{x}”" for x in f["tobacco_seat"]]))
    if f.get("tobacco_searched") is not None:
        bits.append(("" if f["tobacco_searched"] else "not ") + "searched for tobacco ties")
    if f.get("tobacco_side"):
        bits.append("with " + _either(f["tobacco_side"]) + " evidence")
    if f.get("strength"):
        bits.append("(" + _either(f["strength"]) + " evidence only)")
    if f.get("evidence_types"):
        bits.append("with evidence of the kind " + _either([f"“{x}”" for x in f["evidence_types"]]))
    return " ".join(bits)


def model_lines(scope, table=None):
    """The scope lines in the answer model's context, generated from the scope (one wording everywhere)."""
    f, lines = scope.f, []
    if f.get("member_ids") and any(f.get(k) for k in ("tobacco_side", "strength", "evidence_types")):
        lines.append("Evidence: only records meeting the chosen tobacco side, strength or kind are shown. If a named member has none below, say "
                     "plainly that the data holds none of that kind for them; do not imply anything about other evidence.")
    elif any(f.get(k) for k in ("tobacco_seat", "tobacco_side", "strength", "evidence_types", "party", "ep_group", "member_state", "gender")) \
            or f.get("tobacco_searched") is not None:
        lines.append(f"Who was searched: only {describe_filters({k: v for k, v in f.items() if k != 'member_ids'})}, "
                     "an exact filter on the dashboard's own classification. Every member in the material meets it: say so "
                     "plainly (e.g. \"among members with industry ties …\"); do not question it.")
    if scope.platforms:
        lines.append(f"Platform: only {', '.join(scope.platforms)}, as the user chose. Describe only what happens there; do not "
                     "describe or compare other platforms.")
    if f.get("sentiment"):
        lines.append(f"Stance: only comments in themes that are {' or '.join(comment_sentiments(f['sentiment']))}, as asked. A comment's stance "
                     "is its theme's. Describe only this; say nothing about the overall mood or the other side.")
    if f.get("date_from") or f.get("date_to"):
        lines.append(f"Period: {f.get('date_from') or 'the start'} to {f.get('date_to') or 'the end'} only. Comments and tobacco evidence "
                     "are limited to it; undated evidence and whole-period comment-card summaries are excluded. Member "
                     "profile figures are not dated: do not describe them as figures for this period.")
    return lines
