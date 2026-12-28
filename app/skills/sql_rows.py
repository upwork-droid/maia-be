"""MAIA's sql tool (18 Dec 2026): the AI writes one SELECT over the WHOLE database, so a question can reach any post or comment MAIA
holds, every one of them, never a sample. Complex mode's planner (skills/complex/sql.py) and the post deep dive's
(skills/post/sql.py) both use it; this file is the tool itself.

Why: "pull up this MEP's posts on petrol" was answered from the ordinary search, which hands the answer a few posts by meaning and
some by words (retriever own_posts: 4 + up to 20), and the first sql tool (17 Dec) ran on a copy of ONE post's comments. The user's
point: the AI writes the SQL, over everything, and the answer lists and counts what it finds.

What it reads (maia-db 024): four views, members, posts, comments (12M) and themes, as maia_ask, a role that can read those and
nothing else. Each query:
  - is checked first (problems): one SELECT; no schema-qualified name (the views are reached by their plain names, so the scope
    below can't be stepped around); none of the functions that read or change settings;
  - reads only what the panel's filters and the plan step's group allow: the views it names are wrapped in CTEs narrowed by
    scope.ask_views (the one owner of filters);
  - runs in a read-only transaction as maia_ask, stopped at SECONDS by Postgres (statement_timeout);
  - hands the answer its first ROWS rows and how many there are in all (counted when there are more), and every post a row names
    as a card with its link (the answer's [post n]).
Meaning (21 Dec): the planner lists its searches by meaning (`meaning`: a phrase, comments or posts, where) and reads each in the
query as a table, near_m1, near_m2 …, which code fills through MAIA's own vector search (store.Collection.query, the chatbot's:
the vector index over millions of comments, an exact ranking when the filter leaves few, as _narrow decides), within the panel's
filters and the step's group. Before, the query wrote `embedding <=> :m1` itself: a distance to every vector, one by one, which
over all comments (or a month of them) ran past the time limit; the index needs its own form, and with a filter on, the chatbot's
search already knows when to use it. The answer is told what each near table read (the N closest), as a ranking by meaning is not
every comment on a topic: words count those. Words: the views' `tsv` (English, GIN-indexed)."""
import asyncio
import datetime
import logging
import re
import time
from decimal import Decimal

import psycopg

from .. import config, scope
from ..shared import COMMENTS, PLATFORM_NAMES, PLATFORM_POSTS, SENTIMENT_TO_STANCE

log = logging.getLogger("maia.sql")

ROWS = 200          # rows handed to the answer; how many there are in all is counted and said
SECONDS = 15        # Postgres stops the query (and the count) after this
CELL = 300          # characters of a text cell in the table (a post's words are on its card)
CARD_WORDS = 600    # characters of a post's words on its card
MEANING_MAX = 5     # searches by meaning in one query (near_m1 … near_m5)
NEAR_DEFAULT = 1000  # how many of the closest a search by meaning reads, unless the planner asks for more (said in the answer)
NEAR_MAX = 5000      # (the most it may ask for: the rows are handed to the query as arrays)
VIEWS = ("members", "posts", "comments", "themes")
HIDDEN = {"tsv", "embedding", "record_id"}   # columns never handed to the answer (vectors, word roots, a post's key in its table)

DESCRIPTION = (
    "sql (one PostgreSQL SELECT as `query`, over ALL of MAIA's data: every post and every comment it holds, not a sample. Views: "
    "members (member_id, name, member_state, ep_group, national_party, gender, tobacco_category, leadership_post); "
    "posts (member_id, platform, post_id, posted_at, url, text_en, text_original, comments_listed, reactions, tsv): the "
    "MEPs' own posts; comments (comment_id, member_id, platform, post_id, commented_at, time_known, likes, repeat_copies, theme_key, "
    "theme, reception, text_en, text_original, tsv): every comment MAIA holds, 12 million (member_id = the MEP "
    "whose post it is under; its post: posts ON member_id, platform AND post_id, as a LEFT JOIN: not every comment's post is in "
    "posts, and an inner join drops those comments); themes (theme_key, member_id, platform, label, description, "
    "reception, share, comments): each MEP's comment themes per platform. platform = facebook / instagram / x / youtube / linkedin / "
    "tiktok. The views hold only what the panel's filters and the step's group (`within`) allow: \"this MEP\", the panel's "
    "MEPs or the group need no condition of their own; write values themselves, never placeholders. reception = supportive / neutral / mixed / critical (the stance of the comment's theme); repeat_copies = how many times "
    "the same text was posted, itself included; time_known false = the platform keeps no comment time (Facebook: commented_at is the "
    "post's date). Words: tsv @@ websearch_to_tsquery('english', 'petrol OR fuel OR diesel') on the English text (fast over "
    "everything, and the way to find EVERY comment or post that says something; write the words' other forms and close synonyms "
    "with OR; text_original for the original language). Meaning: list up to five searches in `meaning` and read them in the query "
    "as tables near_m1, near_m2 … (the first is near_m1): MAIA's vector search fills each with the comments or posts closest in "
    "meaning to its phrase, within the panel's filters, over all the data or where the search says (member_ids, platform, "
    "post_id: one post's comments = that post's platform and post_id). A near_m table has every column of comments (or posts) "
    f"and distance (below {config.TOPIC_MAX_DISTANCE:g} is on the topic; ORDER BY distance). Each holds the `closest` ones "
    f"(default {NEAR_DEFAULT:,}, at most {NEAR_MAX:,}), a ranking, not every one on the topic. Select platform and post_id for any post the "
    "answer should link, and member_id for whose it is. The first "
    f"{ROWS} rows are read and how many there are in all is counted, so list the rows themselves (ordered as the question wants), "
    f"or count with GROUP BY. Read only; stopped after {SECONDS} s)")

_NULLABLE = lambda t: {"anyOf": [t, {"type": "null"}]}   # noqa: E731
NEAR_ITEM = {"type": "object", "additionalProperties": False,
             "required": ["phrase", "of", "member_ids", "platform", "post_id", "closest"],
             "properties": {"phrase": {"type": "string"}, "of": {"type": "string", "enum": ["comments", "posts"]},
                            "member_ids": _NULLABLE({"type": "array", "items": {"type": "integer"}}),
                            "platform": _NULLABLE({"type": "string"}), "post_id": _NULLABLE({"type": "string"}),
                            "closest": _NULLABLE({"type": "integer"})}}
FIELDS = {"query": lambda store: _NULLABLE({"type": "string"}),
          "meaning": lambda store: _NULLABLE({"type": "array", "items": NEAR_ITEM})}

# reached only by plain names: a schema in front (ask.posts, public.comments, pg_catalog.x) is refused, so the scope's CTEs can't be
# stepped around; and no function that reads or changes settings, the role, or runs SQL of its own
_SCHEMA = re.compile(r"\b(ask|public|api|inspect|pg_catalog|pg_toast|information_schema)\s*\.\s*[A-Za-z_\"]", re.I)
_BANNED = re.compile(r"\b(set_config|current_setting|pg_\w+|dblink\w*|lo_\w+|query_to_xml\w*|table_to_xml\w*|cursor_to_xml\w*|"
                     r"database_to_xml\w*|schema_to_xml\w*|xpath\w*)\s*\(", re.I)
_NEAR = re.compile(r"\bnear_m(\d+)\b", re.I)
_OLD_MARK = re.compile(r"(?<![:\w]):m\d+\b")
_PLACEHOLDER = re.compile(r"(?<![:\w]):(?!m\d+\b)[A-Za-z_]\w*")   # (":this_meps_member_id": the planner doesn't know a value)
_STRINGS = re.compile(r"'(?:[^']|'')*'")


def problems(query, meaning=None):
    """Why a query can't run, in words for the planner, before it does."""
    q = (query or "").strip().rstrip(";").strip()
    if not q:
        return ["the query is empty"]
    bare = _STRINGS.sub("''", q)   # (words inside quotes are text, not SQL)
    out = []
    if ";" in bare:
        out.append("one statement only")
    if bare.split(None, 1)[0].lower() not in ("select", "with"):
        out.append("only a SELECT can run")
    if _SCHEMA.search(bare):
        out.append(f"name the views by their plain names ({', '.join(VIEWS)}), without a schema")
    bad = sorted({m.group(1).lower() for m in _BANNED.finditer(bare)})
    if bad:
        out.append(f"{', '.join(bad)} can't be used")
    items = searches(meaning)
    if _OLD_MARK.search(bare):
        out.append("a search by meaning is read as a table, near_m1, near_m2 …, not :m1")
    held = sorted(set(_PLACEHOLDER.findall(bare)))
    if held:
        out.append(f"{', '.join(held)}: write values, not placeholders; the views already hold only the panel's filters and "
                   "the step's group, so the MEP or group the question is about needs no condition of its own")
    if len(items) > MEANING_MAX:
        out.append(f"at most {MEANING_MAX} searches by meaning")
    missing = sorted({int(m.group(1)) for m in _NEAR.finditer(bare)} - set(range(1, len(items) + 1)))
    if missing:
        out.append(f"{', '.join(f'near_m{k}' for k in missing)} has no search in `meaning` ({len(items)} given)")
    # (a search the query never reads: 23 Dec 2026, post-17 listed near_m1 and queried all 12M comments, stopped at 15 s)
    unread = [k for k in range(1, len(items) + 1) if not re.search(rf"\bnear_m{k}\b", bare, re.I)] if len(items) <= MEANING_MAX else []
    if unread:
        out.append(f"{', '.join(f'near_m{k}' for k in unread)} is searched (`meaning`) but the query doesn't read it: read each "
                   "search as its table (FROM near_m1 …), or the search does nothing")
    for k, it in enumerate(items, 1):
        if it["of"] not in ("comments", "posts"):
            out.append(f"near_m{k}: `of` is comments or posts")
        if it["closest"] is not None and not 1 <= it["closest"] <= NEAR_MAX:
            out.append(f"near_m{k}: `closest` is 1 to {NEAR_MAX:,}")
    return out


def searches(meaning):
    """The searches by meaning, each as {phrase, of, member_ids, platform, post_id, closest} (a bare phrase: comments, anywhere)."""
    out = []
    for it in meaning or []:
        it = {"phrase": it} if isinstance(it, str) else dict(it or {})
        if not (it.get("phrase") or "").strip():
            continue
        closest = it.get("closest")
        out.append({"phrase": it["phrase"].strip(), "of": it.get("of") or "comments", "member_ids": it.get("member_ids") or None,
                    "platform": it.get("platform") or None, "post_id": it.get("post_id") or None,
                    "closest": int(closest) if isinstance(closest, (int, float)) and not isinstance(closest, bool) else None})
    return out


def prepare(query, views, near=None):
    """The query as it runs: the views it names narrowed by the scope (CTEs in front, NOT MATERIALIZED so Postgres still uses each
    view's indexes), the near_mN tables it reads (near: {name: (CTE body, params)}, from near_table), %-signs kept.
    views: scope.ask_views' {view: (WHERE, params)}."""
    q = query.strip().rstrip(";").strip()
    bare = _STRINGS.sub("''", q)
    named = [v for v in views if re.search(rf"\b{v}\b", bare, re.I)]
    near = near or {}
    head = ", ".join([f"{v} AS NOT MATERIALIZED (SELECT * FROM ask.{v} WHERE {views[v][0]})" for v in named]
                     + [f"{name} AS ({near[name][0]})" for name in near])
    # (% is psycopg's placeholder sign: doubled where the query has one, in text or not)
    body = q.replace("%", "%%")
    # (the scope's own placeholders are single %: put in after the doubling)
    if head:
        m = re.match(r"\s*with\s+(recursive\s+)?", body, re.I)
        if m:
            body = f"WITH {m.group(1) or ''}{head}, " + body[m.end():]
        else:
            body = f"WITH {head} " + body
    params = {k: v for view in named for k, v in views[view][1].items()}
    for name in near:
        params.update(near[name][1])
    return body, params


# a near_mN table: the vector search hands back each item's key and distance; the rows themselves are read from the view by that
# key (its primary key: comments (mep_id, platform, comment_key), maia-db 025; platform_posts (platform, post_id), record_id
# in the view, whose post_id is the comments' id, 026), so a near table
# has every column of the view, whatever the query selects (post-17: text_original, missing from a table of chosen columns, 21 Dec)
NEAR_KEYS = {"comments": [("member_id", "int"), ("platform", "text"), ("comment_key", "text"), ("distance", "float8")],
             "posts": [("platform", "text"), ("record_id", "text"), ("distance", "float8")]}


def near_where(store, item, f, ids):
    """The search's filter, as the chatbot's search takes it: the panel's (scope.comment_where / post_where) and the search's own
    members, platform and post, flat (so the store sees the members and platforms, and ranks a narrow set exactly). None for
    nothing to search (the search's members are all outside the panel's or the group's)."""
    members = ids
    if item["post_id"] and not item["member_ids"]:   # (one post's: its MEP too, so the store knows the set is narrow)
        got = store.pool.rows("SELECT mep_id FROM public.platform_posts WHERE api.comments_post_id(platform, post_id, url) = %s"
                              + (" AND platform = %s" if item["platform"] else ""),
                              [str(item["post_id"])] + ([_key(item["platform"])] if item["platform"] else []))
        item = {**item, "member_ids": sorted({r["mep_id"] for r in got}) or None}
    if item["member_ids"]:
        want = [str(i) for i in item["member_ids"]]
        members = [i for i in want if ids is None or i in set(ids)]
    if members == []:
        return None
    base = scope.comment_where(f, members) if item["of"] == "comments" else scope.post_where(f, members)
    parts = (base or {}).get("$and", [base] if base else [])
    if item["platform"]:
        parts.append({"platform_key": {"$eq": _key(item["platform"])}})
    if item["post_id"]:
        # (the query's post_id is the comments' id, as in both views; the posts' search has it under its own name)
        parts.append({"post_id" if item["of"] == "comments" else "comments_post_id": {"$eq": str(item["post_id"])}})
    return {} if not parts else parts[0] if len(parts) == 1 else {"$and": parts}


def _key(platform):
    return scope._PLATFORM_KEY.get(str(platform).lower(), str(platform).lower())


def near_rows(store, item, emb, f, ids):
    """The comments or posts closest in meaning, through the chatbot's own search (store.Collection.query), as NEAR_COLUMNS rows."""
    where = near_where(store, item, f, ids)
    if where is None:
        return []
    n = item["closest"] or NEAR_DEFAULT
    col = store.cols[COMMENTS if item["of"] == "comments" else PLATFORM_POSTS]
    got = col.query(query_embeddings=[emb], n_results=n, where=where or None)
    rows, seen = [], set()
    for i, md, d in zip(got["ids"][0], got["metadatas"][0], got["distances"][0]):
        if i in seen:   # (a post is in the posts' search once per topic it's in)
            continue
        seen.add(i)
        if item["of"] == "comments":
            rows.append([int(md["member_id"]), md["platform_key"], md["comment_key"], float(d)])
        else:
            rows.append([md["platform_key"], md["post_id"], float(d)])
    return rows


def near_table(k, of, rows):
    """near_mK as a CTE body: the view's rows for the keys near_rows found, with their distance; and its params."""
    keys = NEAR_KEYS[of]
    params = {f"near{k}_{c}": [r[j] for r in rows] for j, (c, _) in enumerate(keys)}
    on = " AND ".join(f"v.{c} = n.{c}" for c, _ in keys if c != "distance")
    body = (f"SELECT v.*, n.distance FROM unnest({', '.join(f'%(near{k}_{c})s::{t}[]' for c, t in keys)}) "
            f"AS n({', '.join(c for c, _ in keys)}) JOIN ask.{of} v ON {on}")
    return body, params


def _plain(v, cut=CELL):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (datetime.datetime, datetime.date)):
        return v.isoformat(sep=" ", timespec="minutes") if isinstance(v, datetime.datetime) else v.isoformat()
    if isinstance(v, str) and cut and len(v) > cut:
        return v[:cut] + "…"
    return v


def execute(pool, sql, params):
    """-> (columns, rows, total). total: how many rows in all (counted when there are more than ROWS; None if the count ran out of
    time). Raises ValueError with Postgres' own words when the query can't run or runs out of time."""
    with pool.connection() as conn:
        try:
            with conn.transaction():
                conn.execute("SET LOCAL ROLE maia_ask")
                conn.execute(f"SET LOCAL statement_timeout = '{int(SECONDS * 1000)}ms'")
                conn.execute("SET LOCAL search_path = ask, public")
                with conn.cursor(name="ask_rows") as cur:   # a server-side cursor: a query of millions of rows isn't read whole
                    cur.execute(sql, params)
                    got = cur.fetchmany(ROWS + 1)
                    cols = [d.name for d in cur.description or []]
                total = len(got)
                if len(got) > ROWS:
                    try:
                        with conn.transaction():   # (a savepoint: a count that runs out of time leaves the rows read)
                            total = conn.execute(f"SELECT count(*) AS n FROM ({sql}) counted", params).fetchone()["n"]
                    except psycopg.errors.QueryCanceled:
                        total = None
        except psycopg.errors.QueryCanceled:
            raise ValueError(f"the query took longer than {SECONDS} s") from None
        except psycopg.errors.InsufficientPrivilege as e:
            raise ValueError(f"it reads something outside the views {', '.join(VIEWS)} ({e.diag.message_primary})") from None
        except psycopg.Error as e:
            raise ValueError(e.diag.message_primary or str(e).splitlines()[0]) from None
    return cols, [dict(r) for r in got[:ROWS]], total


def post_cards(store, refs):
    """The posts the rows name, as citable cards with their links (the answer's [post n]), in the rows' order."""
    if not refs:
        return []
    got = store.pool.rows(
        "SELECT p.platform, r.post_id, p.mep_id, m.name, to_char(p.posted_at, 'YYYY-MM-DD') AS date, p.url, p.text_en "
        "FROM public.platform_posts p JOIN public.members m USING (mep_id) "
        "JOIN unnest(%s::text[], %s::text[]) AS r(platform, post_id) ON r.platform = p.platform "
        "AND r.post_id = api.comments_post_id(p.platform, p.post_id, p.url)",
        [[r[0] for r in refs], [r[1] for r in refs]])
    by = {(r["platform"], r["post_id"]): r for r in got}
    out = []
    for ref in refs:
        r = by.get(ref)
        if not r:
            continue
        words = (r["text_en"] or "")[:CARD_WORDS] + ("…" if len(r["text_en"] or "") > CARD_WORDS else "")
        out.append({"kind": "card", "id": f"{r['platform']}:{r['post_id']}", "distance": None, "via": "sql",
                    "text": f"{r['name']} | own post | {words}",
                    "md": {"member_id": str(r["mep_id"]), "name_en": r["name"], "point_type": "own post",
                           "platform": PLATFORM_NAMES.get(r["platform"], r["platform"]), "date": r["date"], "source": "own_posts",
                           "post_url": r["url"], "platform_key": r["platform"], "post_id": r["post_id"]}})
    return out


def material(store, query, cols, rows, total, read=()):
    """What the answer reads: the rows as a table (texts cut to CELL, each MEP's name next to their id), the posts they name as
    cards, and how many there are in all."""
    shown = [c for c in cols if c not in HIDDEN]
    names = "member_id" in shown and "name" not in shown and "member" not in shown
    columns = (shown[:shown.index("member_id") + 1] + ["member"] + shown[shown.index("member_id") + 1:]) if names else shown
    out_rows = []
    for r in rows:
        row = {c: _plain(r.get(c)) for c in shown}
        if names:
            row["member"] = (store.by_id.get(str(r.get("member_id"))) or {}).get("name_en")
        out_rows.append({c: row.get(c) for c in columns})
    refs = list(dict.fromkeys((str(r["platform"]), str(r["post_id"])) for r in rows
                              if "platform" in cols and "post_id" in cols and r.get("platform") and r.get("post_id")))
    cards = post_cards(store, refs)
    more = len(rows) == ROWS and (total is None or total > ROWS)
    in_all = (f"{total:,}" if total is not None else f"more than {ROWS}") if more else f"{len(rows):,}"
    by = "; ".join(f"{r['name']} = the {r['read']:,} {r['of']} closest in meaning to “{r['phrase']}”"
                   + (f" (asked for {r['closest']:,})" if r["read"] < r["closest"] else "") for r in read)
    t = {"description": f"the rows of MAIA's own SQL query, over all its data ({in_all} rows in all"
                        + (f"; the first {ROWS} are here" if more else "") + f"). The query: {query.strip()}"
                        + (f". By meaning: {by}" if by else ""),
         "columns": columns, "rows": out_rows, "totals": {"rows in all": total if total is not None else f"more than {ROWS}"},
         "partial": more, "shown": len(out_rows), "total_rows": in_all, "target": "rows"}
    note = (f"MAIA's SQL query found {in_all} rows" + (f"; the table has the first {ROWS}" if more else "")
            + ". Say how many there are in all. " + ("Each post a row names is a source below: link the ones you name with "
                                                       "[post n]. " if cards else "")
            + ("Texts in the table are cut to " f"{CELL} characters. " if any(isinstance(v, str) and v.endswith("…")
                                                                           for r in out_rows for v in r.values()) else "")
            + (f"By meaning it read {by}: say so, as the closest ones by meaning, not every one on the topic." if by else ""))
    return {"table": t, "passages": cards, "coverage_note": note.strip(), "stakeholders": sources(store, cards, rows)}


def sources(store, cards, rows):
    """The sources table under the answer (retriever.stakeholders, as every search): the MEPs whose posts the rows link, then any
    other MEP a row names (a count per MEP links no post), so every MEP the table lists is on screen."""
    from ..retriever import stakeholders
    out = stakeholders(store, [], cards)
    seen = {s["member_id"] for s in out}
    for r in rows:
        mid = str(r.get("member_id")) if r.get("member_id") is not None else None
        m = store.by_id.get(mid) if mid else None
        if m and mid not in seen:
            seen.add(mid)
            out.append({"member_id": mid, "member": m["name_en"], "member_ja": m.get("member_state_name") or "",
                        "people_index": m.get("people_index"), "comments": "", "card": "", "posts": "", "evidence": []})
    return out


NAMED_MAX = 20   # a group of this many MEPs or fewer is named to the planner, one by one


def members_text(store, ids):
    """A group's MEPs as the planner reads them: "Name (member_id N); …", or None when there are more than NAMED_MAX. The one
    way every group handed to the planner is named (23 Dec 2026, the second bug of the kind: "this MEP" of the panel, then the
    conversation's group, given as "the MEPs this conversation is about (1 MEPs)": the planner rebuilt her by her party, 2 MEPs)."""
    names = [f"{store.by_id[i]['name_en']} (member_id {i})" for i in map(str, ids or []) if i in store.by_id]
    return "; ".join(names) if names and len(names) <= NAMED_MAX else None


def panel_text(store, f):
    """The panel's filters as the planner reads them (complex mode's intro): who, platforms, period, reception; the sql tool's views
    already hold only these. None when the panel filters nothing."""
    ids = scope.ask_member_ids(store, f)
    bits = []
    if ids is not None:
        bits.append("MEPs: " + (members_text(store, ids) or f"{len(ids)} MEPs ({scope.describe_filters(f)})"))
    if scope.platforms_of(f):
        bits.append("platforms: " + ", ".join(scope.platforms_of(f)))
    if f.get("date_from") or f.get("date_to"):
        bits.append(f"period: {f.get('date_from') or 'the start'} to {f.get('date_to') or 'now'}")
    if f.get("sentiment"):
        bits.append("comments of the reception " + ", ".join(SENTIMENT_TO_STANCE.get(x, x) for x in f["sentiment"]))
    return "; ".join(bits) or None


async def run_query(store, query, meaning, f=None, member_ids=None):
    """-> (material for the answer, what happened for the trace). Raises ValueError when it can't run (said in the answer).
    f: the panel's filters (scope.merge_filters); member_ids: the plan step's group (None = every MEP). Both narrow the views the
    query names (scope.ask_views) and each search by meaning (near_rows), from the same members (scope.ask_member_ids)."""
    bad = problems(query, meaning)
    if bad:
        raise ValueError("; ".join(bad))
    f = f or {}
    views = scope.ask_views(store, f, member_ids)
    ids = scope.ask_member_ids(store, f, member_ids)
    items = searches(meaning)
    used = sorted({int(m.group(1)) for m in _NEAR.finditer(_STRINGS.sub("''", query))})
    t = time.perf_counter()
    near, read = {}, []
    for k in used:
        it = items[k - 1]
        rows = await asyncio.to_thread(near_rows, store, it, await store.embed_query(it["phrase"]), f, ids)
        near[f"near_m{k}"] = near_table(k, it["of"], rows)
        read.append({"name": f"near_m{k}", "phrase": it["phrase"], "of": it["of"], "read": len(rows),
                     "closest": it["closest"] or NEAR_DEFAULT})
    sql, params = prepare(query, views, near)
    cols, rows, total = await asyncio.to_thread(execute, store.pool, sql, params)
    ms = round((time.perf_counter() - t) * 1000)
    got = material(store, query, cols, rows, total, read)
    return got, {"rows": len(rows), "total": total, "ms": ms, "scoped": sorted(v for v in views if re.search(rf"\b{v}\b", query, re.I)),
                 "meaning": read}


def shown_text(trace):
    n, total = trace["rows"], trace["total"]
    if total is not None and total > n:
        return f"{total:,} rows found (the first {n} read)"
    if total is None:
        return f"more than {n:,} rows found (the first {n} read)"
    return f"{n:,} row{'s' if n != 1 else ''} found"


def step_text(s, label=None):
    q = " ".join((s.get("query") or "").split())
    by = [f"near_m{k} = {it['phrase']}" for k, it in enumerate(searches(s.get("meaning")), 1)]
    return f"A query on MAIA's data: {q}" + (f" (by meaning: {'; '.join(by)})" if by else "") + (f" · {label}" if label else "")
