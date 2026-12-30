"""The store, opened once at startup: maia-db (Postgres, read only) through the views in its `api` schema (maia-db migration
008). KAI read SQLite + Chroma; the same interfaces are kept so KAI's code runs on it: q() takes KAI's SQL, and cols[...]
are Collections that answer Chroma's query / get / count (and its where filters) with pgvector."""
import asyncio
import contextlib
import copy
import datetime
import difflib
import functools
import json
import queue
import re
import threading
import unicodedata
from decimal import Decimal

import psycopg
from psycopg.rows import dict_row

from . import config
from .country import C, LANG
from .names import NOT_BARE, WORDS, NameIndex, clean_name, name_key, surname_parts
from .shared import (CARDS, COMMENTS, EMBED_DIMS, EMBED_MODEL, PARTY_TITLE_EN, PLATFORM_CARDS, PLATFORM_NAMES, PLATFORM_POSTS, POST_TOPICS, Embedder,
                     is_abbreviation, normalise_name)

# party titles as the router words them -> the Japanese titles as printed (exact match: 幹事長 is not 副幹事長 or 幹事長代理)
GENERIC_NAME_WORDS = {"committee", "committees", "special", "standing", "house", "council"}
LEAD_FILLER = re.compile(r"^(?:(?:now|and|also|then|so|ok|okay|what|how|about|but)\s+)+", re.I)
PARTY_TITLE_JA = copy.deepcopy(C["parties"]["post_titles_en_to_local"])   # app/country/<code>.json


PARTY_ALIASES = {p: tuple(a) for p, a in C["parties"]["aliases"].items()}


def party_of_body(body_name):
    """'DPFP' / 'LDP Fukushima prefectural chapter' -> the party enum name (a post may be in a party the member has since left)."""
    b = (body_name or "").lower()
    return next((p for p, keys in PARTY_ALIASES.items() if any(k in b for k in keys)), None)


def _post_party_ok(body_name, member_party, parties):
    """A party post counts for the asked party when its body is that party; the member's own party only when the body is not given
    (a secretary-general post in a former party is not a post of the member's current party)."""
    b = (body_name or "").strip()
    if not b or b.lower() in C["parties"]["generic_body_words"]:
        return member_party in parties
    return party_of_body(b) in parties


def _merge_titles():
    """Every English party title -> its Japanese spellings, from the shared list plus the aliases above."""
    for ja, en in PARTY_TITLE_EN.items():
        PARTY_TITLE_JA.setdefault(en, [])
        if ja not in PARTY_TITLE_JA[en]:
            PARTY_TITLE_JA[en].append(ja)


_merge_titles()


def _title_ja(role_ja):
    """'党副幹事長(二回)' -> '副幹事長': as printed, without the party prefix and the (二回) counts."""
    t = re.sub(r"[（(][^）)]*[）)]", "", role_ja or "").strip()
    t = re.sub(C["parties"]["name_prefix_regex"], "", t)
    return re.sub(LANG["role_prefix_regex"], "", t)


HONORIFICS = re.compile(LANG["honorific_suffix_regex"], re.I)


JA_CHARS = re.compile(LANG["script_regex"])   # hiragana, katakana, kanji
JA_TITLE = "(?:" + "|".join(LANG["name_honorifics"]) + ")"


# ---------------------------------------------------------------------------------------------------------- Postgres
_LIKE = re.compile(r"\bLIKE\b")


@functools.lru_cache(maxsize=2048)
def pg_sql(sql):
    """KAI's SQLite SQL -> Postgres: ? placeholders -> %s (a literal % doubled), LIKE -> ILIKE (SQLite's LIKE ignores case,
    Postgres' doesn't). The rest is common SQL; round(float, n) and in_period() are in schema api (migration 008)."""
    return _LIKE.sub("ILIKE", sql.replace("%", "%%").replace("?", "%s"))


def words_sql(pool, words, mark="%s", text="document"):
    """The rows whose text names any of the words or phrases -> (SQL, params), `mark` the placeholder ("?" for SQL that goes
    through pg_sql). Searched in the tsv column (migrations 005 / 006 / 016: each text's words cut to their roots, "committees"
    -> "committe", with a GIN index), so 12M comments aren't read one by one. Each word also matches with -s / -es on the end,
    as _kw_regex (retriever) does, which then keeps the whole words; so this finds at least what reading the text would. A word
    the index leaves out (stop words only: "who", "us") is looked for in the text itself: slow on comments, but nothing lost;
    an abbreviation (shared.is_abbreviation: "WHO", "US") only in capitals."""
    words = [w for w in dict.fromkeys((w or "").strip() for w in words) if w]
    if not words:
        return "FALSE", []
    unsearchable = {r["w"] for r in pool.rows("SELECT w FROM unnest(%s::text[]) w "
                                              "WHERE numnode(phraseto_tsquery('english', w)) = 0", [words])}
    query = lambda ws: "(" + " || ".join([f"phraseto_tsquery('english', {mark})"] * (3 * len(ws))) + ")"   # noqa: E731
    forms = lambda ws: [w + end for w in ws for end in ("", "s", "es")]                                    # noqa: E731
    capitals = lambda w: f"(^|[^A-Za-z]){w}(e?s)?([^A-Za-z]|$)"                                            # noqa: E731
    parts, params = [], []
    plain = [w for w in words if w not in unsearchable and not is_abbreviation(w)]
    if plain:
        parts.append(f"tsv @@ {query(plain)}")
        params += forms(plain)
    for w in words:
        if is_abbreviation(w):   # case kept: "WHO", not every "who"; the index (when it has the word) narrows first
            if w in unsearchable:
                parts.append(f"{text} ~ {mark}")
                params.append(capitals(w))
            else:
                parts.append(f"(tsv @@ {query([w])} AND {text} ~ {mark})")
                params += forms([w]) + [capitals(w)]
    rest = [w for w in words if w in unsearchable and not is_abbreviation(w)]
    if rest:
        parts.append(f"{text} ILIKE ANY({mark})")
        params.append([f"%{w}%" for w in rest])
    return "(" + " OR ".join(parts) + ")", params


class Pool:
    """A few read-only connections, opened as needed (sized for <= 7 users; no pool server). Each reads schema api first,
    so KAI's table names find the api views."""

    def __init__(self, url, size=4, role="mep"):
        self.url, self.size, self.opened, self.role = url, size, 0, role
        self.free = queue.LifoQueue()
        self.lock = threading.Lock()

    def _open(self):
        conn = psycopg.connect(self.url, autocommit=True, row_factory=dict_row,
                               options="-c search_path=api,public -c default_transaction_read_only=on"
                                       + (f" -c maia.role={self.role}" if self.role != "mep" else ""))   # whom the views show (maia-db 027)
        # vector search: enough candidates for a filtered search; filters scan on until they have them (pgvector 0.8)
        conn.execute(f"SET hnsw.ef_search = {config.VECTOR_CANDIDATES}")
        conn.execute("SET hnsw.iterative_scan = relaxed_order")
        return conn

    @contextlib.contextmanager
    def connection(self):
        conn = None
        while conn is None:
            try:
                conn = self.free.get_nowait()
            except queue.Empty:
                with self.lock:
                    may_open = self.opened < self.size
                    self.opened += may_open
                if not may_open:
                    conn = self.free.get()
                    continue
                try:
                    conn = self._open()
                except Exception:
                    with self.lock:
                        self.opened -= 1
                    raise
            if conn.closed or conn.broken:   # dropped by the server while idle
                with self.lock:
                    self.opened -= 1
                conn = None
        try:
            yield conn
        finally:
            if conn.closed or conn.broken:
                with self.lock:
                    self.opened -= 1
            else:
                self.free.put(conn)

    def rows(self, sql, params=(), settings=None):
        """Rows as dicts. Read only, so a query on a connection that dropped is retried once on a fresh one. settings: planner
        settings for this one query (SET LOCAL, inside its own transaction)."""
        for attempt in (1, 2):
            try:
                with self.connection() as conn:
                    if not settings:
                        return [{k: _plain(v) for k, v in r.items()} for r in conn.execute(sql, params)]
                    with conn.transaction():
                        for k, v in settings.items():
                            conn.execute(f"SET LOCAL {k} = {v}")
                        return [{k: _plain(v) for k, v in r.items()} for r in conn.execute(sql, params)]
            except psycopg.OperationalError:
                if attempt == 2:
                    raise


def _plain(v):
    """numeric -> float (SQLite returned floats; json can't write Decimal)."""
    return float(v) if isinstance(v, Decimal) else v


PLATFORM_KEYS = {name.lower(): key for key, name in PLATFORM_NAMES.items()}


def _platform_key(value):
    """'LinkedIn' -> 'linkedin' (the raw column); a raw key stays as it is."""
    return PLATFORM_KEYS.get(str(value).lower(), str(value).lower()) if value is not None else None


INDEX_ONLY = {"enable_seqscan": "off", "enable_bitmapscan": "off"}   # the coarse search: through the vector index (Collection.query)
_SQL_OP = {"$eq": "=", "$ne": "<>", "$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}
_CASTS = {"integer": int, "smallint": int, "bigint": int, "real": float, "double precision": float, "numeric": float,
          "boolean": bool}


class Collection:
    """Chroma's collection interface over one api.*_search view (migration 008): `document`, `embedding`, the key column(s)
    that make an item's id ("256810:x:<comment_key>"; only the last part may contain ':'), filter columns, and optionally
    `meta` (jsonb). A where filter on a column compares the column (so a member filter uses the table's index); any other
    key is looked up in meta. Distances are cosine distances, as KAI's Chroma ("hnsw:space": "cosine")."""

    def __init__(self, pool, name, view, key, coarse=False):
        self.pool, self.name, self.view, self.key, self.coarse = pool, name, view, list(key), coarse
        self._counts = None   # rows per member and platform (a coarse collection's _narrow)
        self._theme_counts = None   # rows per theme (the same)
        info = pool.rows("SELECT a.attname AS name, format_type(a.atttypid, a.atttypmod) AS type FROM pg_attribute a "
                         "WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped ORDER BY a.attnum", (f"api.{view}",))
        self.types = {r["name"]: r["type"] for r in info}
        if self.types.get("embedding") != f"halfvec({EMBED_DIMS})":
            raise RuntimeError(f"api.{view}.embedding is {self.types.get('embedding')}, but questions use {EMBED_MODEL}/{EMBED_DIMS}")
        self.fields = [c for c in self.types if c not in ("document", "embedding", "meta", "tsv")]
        self.has_meta = "meta" in self.types
        self.select = ", ".join([f'"{c}"' for c in self.fields] + (["meta"] if self.has_meta else []) + ["document"])
        run = pool.rows("SELECT value FROM api.build_info WHERE key = 'run_id'")
        self.metadata = {"embed_model": EMBED_MODEL, "embed_dims": EMBED_DIMS, "source_sha": run[0]["value"] if run else ""}

    # ---- filters
    def _cast(self, column, value):
        cast = next((f for t, f in _CASTS.items() if self.types[column].startswith(t)), str)
        try:
            return cast(value)
        except (TypeError, ValueError):
            return None

    def _compare(self, key, op, value):
        if op not in _SQL_OP and op not in ("$in", "$nin"):
            raise ValueError(f"filter operator {op} is not supported")
        if key == "platform" and "platform_key" in self.types:
            # the raw column, so the table's indexes serve it (the key starts mep_id, platform; comments_platform, 018); the display
            # name goes through a function no index can use
            key, value = "platform_key", [_platform_key(x) for x in value] if isinstance(value, (list, tuple)) else _platform_key(value)
        if key in self.types and key not in ("document", "embedding", "meta"):
            col = f'"{key}"'
            if op in ("$in", "$nin"):
                values = [v for v in (self._cast(key, x) for x in value) if v is not None]
                return (f"{col} = ANY(%s)" if op == "$in" else f"NOT ({col} = ANY(%s))"), [values]
            v = self._cast(key, value)
            if v is None:   # a value the column can't hold (a name where a number belongs) matches nothing
                return "FALSE", []
            return f"{col} {_SQL_OP[op]} %s", [v]
        if not self.has_meta:   # a key this collection doesn't have matches nothing (as in Chroma)
            return "FALSE", []
        if op in ("$in", "$nin"):
            s = "meta -> %s = ANY(%s::jsonb[])"
            return (s if op == "$in" else f"(meta ? %s AND NOT ({s}))"), \
                ([key, [json.dumps(x) for x in value]] if op == "$in" else [key, key, [json.dumps(x) for x in value]])
        return f"meta -> %s {_SQL_OP[op]} %s::jsonb", [key, json.dumps(value)]

    def where_sql(self, where):
        """Chroma's where ({"member_id": "1"}, {"x": {"$in": [...]}}, {"$and": [...]}, {"$or": [...]}) -> (SQL, params)."""
        if not where:
            return "TRUE", []
        parts, params = [], []
        for key, value in where.items():
            if key in ("$and", "$or"):
                subs = [self.where_sql(w) for w in value]
                if subs:
                    parts.append("(" + f" {key[1:].upper()} ".join(f"({s})" for s, _ in subs) + ")")
                    params += [p for _, ps in subs for p in ps]
                continue
            for op, v in (value.items() if isinstance(value, dict) else [("$eq", value)]):
                s, p = self._compare(key, op, v)
                parts.append(s)
                params += p
        return " AND ".join(parts) or "TRUE", params

    def _members_in(self, where):
        """The member ids a filter limits to (None = no member filter)."""
        if not isinstance(where, dict):
            return None
        if "member_id" in where:
            v = where["member_id"]
            v = v.get("$in", v.get("$eq")) if isinstance(v, dict) else v
            return [str(x) for x in (v if isinstance(v, (list, tuple)) else [v]) if x is not None]
        for w in where.get("$and", []):
            got = self._members_in(w)
            if got is not None:
                return got
        return None

    def _platforms_in(self, where):
        """The platforms (raw keys) a filter limits to (None = all)."""
        if not isinstance(where, dict):
            return None
        if "platform" in where:
            v = where["platform"]
            v = v.get("$in", v.get("$eq")) if isinstance(v, dict) else v
            return [_platform_key(x) for x in (v if isinstance(v, (list, tuple)) else [v]) if x is not None]
        for w in where.get("$and", []):
            got = self._platforms_in(w)
            if got is not None:
                return got
        return None

    def _themes_in(self, where):
        """The theme keys a filter limits to (None = no theme filter)."""
        if not isinstance(where, dict):
            return None
        if "theme_key" in where:
            v = where["theme_key"]
            v = v.get("$in", v.get("$eq")) if isinstance(v, dict) else v
            return [str(x) for x in (v if isinstance(v, (list, tuple)) else [v]) if x is not None]
        for w in where.get("$and", []):
            got = self._themes_in(w)
            if got is not None:
                return got
        return None

    def _narrow(self, where):
        """Few enough rows in the filter to rank them exactly (config.EXACT_MAX_ROWS), not through the coarse index, sized by its
        narrowest known part: its members AND platforms, or its themes. By the number of rows: a group (an EP group, a member
        state, "these MEPs") is hundreds of members with millions of comments, and ranking those exactly took 17-42 s; a narrow
        platform (LinkedIn, 1% of the comments) made the index walk on for 7-34 s, where ranking its rows exactly takes about a
        second; one theme is a few hundred comments, but sized by its group (EPP + X, ~600k) each per-theme search went through
        the index and walked on: 51 s for one question (27 Nov)."""
        if self.pool.role != "mep":   # the Commissioners' comments (~212,000) are few enough to rank exactly, always; the index over
            return True                # everyone's would hand back mostly MEPs' comments, which their views don't show
        themes = self._themes_in(where)
        if themes is not None:
            if self._theme_counts is None:   # comments per theme, read once (the clustering's own counts)
                self._theme_counts = {str(r["theme_key"]): r["n"] or 0 for r in self.pool.rows(
                    "SELECT theme_key, comments AS n FROM api.themes")}
            if sum(self._theme_counts.get(t, 0) for t in themes) <= config.EXACT_MAX_ROWS:
                return True
        ids, platforms = self._members_in(where), self._platforms_in(where)
        if ids is None and platforms is None:
            return False
        if self._counts is None:   # rows per member and platform, read once (an index-only count)
            self._counts = {(str(r["member_id"]), r["platform_key"]): r["n"] for r in self.pool.rows(
                f"SELECT member_id, platform_key, count(*) AS n FROM api.{self.view} GROUP BY 1, 2")}
        ids = None if ids is None else set(ids)
        platforms = None if platforms is None else set(platforms)
        rows = sum(n for (m, p), n in self._counts.items() if (ids is None or m in ids) and (platforms is None or p in platforms))
        return rows <= config.EXACT_MAX_ROWS

    def _ids_sql(self, ids):
        parts = [str(i).split(":", len(self.key) - 1) for i in ids]
        parts = [p for p in parts if len(p) == len(self.key)]
        columns = [[self._cast(k, p[j]) for p in parts] for j, k in enumerate(self.key)]
        if len(self.key) == 1:
            return f'"{self.key[0]}" = ANY(%s)', columns
        return (f"({', '.join(f'{chr(34)}{k}{chr(34)}' for k in self.key)}) IN (SELECT * FROM unnest("
                + ", ".join(f"%s::{self.types[k]}[]" for k in self.key) + "))"), columns

    # ---- results
    def _id(self, row):
        return ":".join(str(row[k]) for k in self.key)

    def _md(self, row):
        md = dict(row.get("meta") or {}) if self.has_meta else {}
        for f in self.fields:
            v = row.get(f)
            if v is not None:
                md[f] = str(v) if f == "member_id" else v   # KAI's member ids are text
        return md

    def query(self, query_embeddings, n_results=10, where=None, include=None, **_):
        """The n nearest texts to the (first) query vector, within the filter."""
        vector = "[" + ",".join(f"{x:.7g}" for x in query_embeddings[0]) + "]"
        w, params = self.where_sql(where)
        n = int(n_results)
        distance = f"embedding <=> %s::halfvec({EMBED_DIMS})"
        if self.coarse and not self._narrow(where):
            # millions of comments: the binary index (1 bit a dimension) picks candidates, the exact distance orders them. The
            # nearest PRE_CANDIDATES come from the index with NO filter (so the index is the only way in), the filter then applies
            # to those. With any filter inside, Postgres misjudged its size and read millions of comments through another index:
            # stance + period (604 rows expected, 2.79M there: 150 s), Facebook alone after the reorder (4.5 s) (27 Nov). Too few left
            # after the filter (a narrow one the size check doesn't know): once more with 5x the candidates.
            bits = f"bit({EMBED_DIMS})"
            near = f"binary_quantize(embedding)::{bits} <~> binary_quantize(%s::halfvec({EMBED_DIMS}))::{bits}"
            cand = max(n, config.VECTOR_CANDIDATES)
            if not where:   # no filter: the index is the only way to order by distance
                sql = (f"SELECT * FROM (SELECT {self.select}, {distance} AS distance FROM api.{self.view} "
                       f"WHERE ({w}) AND embedding IS NOT NULL ORDER BY {near} LIMIT %s) candidates ORDER BY distance LIMIT %s")
                rows = self.pool.rows(sql, [vector] + params + [vector, cand, n], INDEX_ONLY) if n > 0 else []
                return {"ids": [[self._id(r) for r in rows]], "documents": [[r["document"] for r in rows]],
                        "metadatas": [[self._md(r) for r in rows]], "distances": [[float(r["distance"]) for r in rows]]}
            # the pre-selected rows keep the index's order (no re-ranking of 20,000 vectors); only those left get their distance
            sql = (f"SELECT * FROM (SELECT {self.select}, {distance} AS distance FROM ("
                   f"SELECT * FROM api.{self.view} WHERE embedding IS NOT NULL ORDER BY {near} LIMIT %s) pre "
                   f"WHERE ({w}) LIMIT %s) candidates ORDER BY distance LIMIT %s")
            for pre in (config.PRE_CANDIDATES, 5 * config.PRE_CANDIDATES):
                args = [vector, vector, pre] + params + [cand, n]
                settings = {**INDEX_ONLY, "hnsw.max_scan_tuples": str(pre)}
                rows = self.pool.rows(sql, args, settings) if n > 0 else []
                if len(rows) >= n or not where:
                    break
            return {"ids": [[self._id(r) for r in rows]], "documents": [[r["document"] for r in rows]],
                    "metadatas": [[self._md(r) for r in rows]], "distances": [[float(r["distance"]) for r in rows]]}
        else:
            sql = (f"SELECT {self.select}, {distance} AS distance FROM api.{self.view} WHERE ({w}) AND embedding IS NOT NULL "
                   f"ORDER BY distance LIMIT %s")
            args = [vector] + params + [n]
            settings = None
        rows = self.pool.rows(sql, args, settings) if n > 0 else []
        return {"ids": [[self._id(r) for r in rows]], "documents": [[r["document"] for r in rows]],
                "metadatas": [[self._md(r) for r in rows]], "distances": [[float(r["distance"]) for r in rows]]}

    def document_sql(self, where_document):
        """Chroma's where_document: {"$contains": "x"}, or {"$contains_any": [...]} (any of the words / phrases), through the
        word index (words_sql)."""
        if not where_document:
            return "TRUE", []
        if "$contains" in where_document:
            return words_sql(self.pool, [where_document["$contains"]])
        if "$contains_any" in where_document:
            return words_sql(self.pool, where_document["$contains_any"])
        raise ValueError(f"where_document {list(where_document)} is not supported")

    def get(self, ids=None, where=None, include=None, limit=None, offset=None, where_document=None, **_):
        """Items by id and / or filter (in the order of `ids` when given)."""
        w, params = self.where_sql(where)
        d, dp = self.document_sql(where_document)
        w, params = f"({w}) AND {d}", params + dp
        if ids is not None:
            if not ids:
                return {"ids": [], "documents": [], "metadatas": []}
            s, p = self._ids_sql(ids)
            w, params = f"({w}) AND {s}", params + p
        sql = f"SELECT {self.select} FROM api.{self.view} WHERE {w}"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        if offset:
            sql += f" OFFSET {int(offset)}"
        rows = self.pool.rows(sql, params)
        if ids is not None:
            order = {str(i): n for n, i in enumerate(ids)}
            rows.sort(key=lambda r: order.get(self._id(r), len(order)))
        return {"ids": [self._id(r) for r in rows], "documents": [r["document"] for r in rows],
                "metadatas": [self._md(r) for r in rows]}

    def count(self):
        return self.pool.rows(f"SELECT count(*) AS n FROM api.{self.view}")[0]["n"]

    def peek(self, limit=10):
        """Chroma's peek: the first few items (the API's start-up warm-up uses it)."""
        return self.get(limit=limit)


# collection name -> its view, the column(s) that make an item's id, and whether to search through the coarse binary index
SEARCH = {
    CARDS: dict(view="cards_search", key=["card_id"]),
    COMMENTS: dict(view="comments_search", key=["member_id", "platform_key", "comment_key"], coarse=True),
    PLATFORM_CARDS: dict(view="platform_cards_search", key=["card_id"]),
    PLATFORM_POSTS: dict(view="platform_posts_search", key=["platform_key", "post_id"]),
    POST_TOPICS: dict(view="post_topics_search", key=["topic_key"]),
}


def name_parts(name):
    """'Erika MUSTER FRAU' -> ('Erika', 'MUSTER FRAU'): the Parliament writes surnames in capitals; else the last word."""
    words = (name or "").split()
    caps = 0
    while caps < len(words) and words[len(words) - 1 - caps].upper() == words[len(words) - 1 - caps] \
            and any(ch.isalpha() for ch in words[len(words) - 1 - caps]):
        caps += 1
    if 0 < caps < len(words):
        return " ".join(words[:-caps]), " ".join(words[-caps:])
    first = next((i for i, w in enumerate(words) if 0 < i and w[:1].islower()), len(words) - 1)   # "Erika von der Muster": the particles too
    return (" ".join(words[:first]), " ".join(words[first:])) if len(words) > 1 else ("", name or "")


class Store:
    """One role's people and their data (roles.py): every read goes through this store's own connections, whose views show that role
    alone (maia-db 027)."""

    def __init__(self, role="mep"):
        if not config.DATABASE_URL:
            raise RuntimeError("MAIA_DATABASE_URL is not set (maia_read's connection to maia-db)")
        self.role = role
        self.pool = Pool(config.DATABASE_URL, role=role)
        if role != "mep" and self.pool.rows("SELECT to_regprocedure('api.shown_role()') IS NULL AS missing")[0]["missing"]:
            raise RuntimeError(f"maia-db has no roles yet (migration 027), so it can't show the {role}s alone")
        self.cols = {name: Collection(self.pool, name, **spec) for name, spec in SEARCH.items()}

        self.has_comments = bool(self.q("SELECT 1 FROM comments_search LIMIT 1" if role == "mep" else
                                        "SELECT 1 FROM members WHERE comments_total > 0 LIMIT 1"))   # (the first would read every MEP's)
        self.members = self.q(
            "SELECT member_id, people_index, name_en, name_ja, party, ep_group, member_state, member_state_name, "
            "leadership_post, gender, tobacco_seat, analysis_id FROM members ORDER BY people_index")
        self.by_id = {m["member_id"]: m for m in self.members}
        self.tables = {r["table_name"] for r in self.q(
            "SELECT table_name FROM information_schema.tables WHERE table_schema IN ('api', 'public')")}
        role_columns = {r["column_name"] for r in self.q(
            "SELECT column_name FROM information_schema.columns WHERE table_schema IN ('api', 'public') AND table_name = 'roles'")}
        self.roles_typed = "body_type" in role_columns
        self.party_roles = self.roles_typed and bool(self.q("SELECT 1 FROM roles WHERE body_type = 'party' LIMIT 1"))
        for m in self.members:
            given, surname = name_parts(m["name_en"])
            m["name_en_norm"], m["name_ja_norm"] = normalise_name(m["name_en"]), ""
            m["surname_en"], m["given_en"] = normalise_name(surname), normalise_name(given)
            m["surname_parts"] = surname_parts(surname)   # "MUSTER FRAU" -> Muster, Frau (names.py)
            m["surname_words"] = (surname or "").split()   # every word as written, particles too (names.NameIndex: "Erika van der Muster")
            m["given_words"] = given.split() if len(given.split()) > 1 else []   # "Erika Maria" is also "Erika"
            m["surname_ja"] = m["given_ja"] = ""
            # KAI's words, until the EU layer: the member state stands where KAI had the prefecture
            m["prefecture"], m["constituency"], m["pr_block"] = m["member_state_name"], None, None
        # never a name by itself: the member states and their adjectives (eu.json), in the singular and plural ("Germans")
        adj = C["institution"].get("member_state_adjectives") or {}
        self.names = NameIndex(self.members, not_names=list(adj) + list(adj.values()))
        # committee codes (SANT, ENVI, ITRE …) as the data has them: people name committees by code as often as by name
        self.committee_codes = {r["code"].upper(): r["committee"] for r in self.q(
            "SELECT DISTINCT code, committee FROM committees WHERE code IS NOT NULL AND code <> ''")}
        self.evidence_types = [r["evidence_type"] for r in self.q(
            "SELECT DISTINCT evidence_type FROM evidence WHERE evidence_type IS NOT NULL")]
        self.enums = {
            "party": self.distinct("party"),
            "ep_group": self.distinct("ep_group"),
            "member_state": self.distinct("member_state_name"),
            "gender": self.distinct("gender"),
            "tobacco_seat": self.distinct("tobacco_seat"),
        }
        # the values members hold now; enums adds the dashboard's full legend (country file), so a category nobody holds is still
        # a choice and counts 0 instead of being read as its nearest neighbour (15 Dec 2026, found on WREN's 6-MP test data)
        self.held = {k: list(v) for k, v in self.enums.items()}
        for key, values in (C.get("legend") or {}).items():
            self.enums[key] = sorted(set(self.enums.get(key) or []) | set(values))
        # the committees as the data names them, with their codes: the router picks from these (router.schema), so a question's
        # "taxation" committee is read as the data's "Tax Matters" instead of a name that matches nothing (c-brief-02, 3 Dec 2026)
        self.committee_names = [f"{r['committee']} ({r['code']})" if r["code"] else r["committee"] for r in self.q(
            "SELECT committee, MAX(code) AS code FROM committees WHERE committee IS NOT NULL GROUP BY committee ORDER BY committee")]
        self.enums["prefecture"], self.enums["region"] = self.enums["member_state"], []   # KAI's words (see above)
        self.embedder = Embedder()

    def distinct(self, col):
        return [r["v"] for r in self.q(f'SELECT DISTINCT "{col}" AS v FROM members WHERE "{col}" IS NOT NULL '
                                       f"AND CAST(\"{col}\" AS text) <> '' ORDER BY 1")]

    def q(self, sql, params=()):
        """KAI's SQL (? placeholders) on maia-db; rows as dicts."""
        return self.pool.rows(pg_sql(sql), list(params))

    async def embed_query(self, text):
        return (await asyncio.to_thread(self.embedder, [text]))[0]

    def counts(self):
        """Rows per searchable collection, as Postgres estimates them (pg_class.reltuples, kept by ANALYZE and autovacuum): instant.
        Counting exactly read all 12M comments, ~25 s on Cloud SQL, and the panel's status check (/api/health, on every page load) did
        it each time: MAIA appeared 25 s after every reload (1 Dec 2026). A table never analysed (-1) is counted exactly (small ones).
        These are the TABLES' rows: a search view can hold fewer (cards_search: 15,774 of the 19,451 cards)."""
        tables = {name: col.view.removesuffix("_search") for name, col in self.cols.items()}
        est = {r["t"]: int(r["n"]) for r in self.pool.rows(
            "SELECT relname AS t, reltuples AS n FROM pg_class WHERE relkind = 'r' AND relnamespace = 'public'::regnamespace "
            "AND relname = ANY(%s)", [list(tables.values())])}
        return {name: est[t] if est.get(t, -1) >= 0 else self.cols[name].count() for name, t in tables.items()}

    def data_dates(self):
        """The dates of the posts held for this store's people, in words: every count of posts, reactions and comments covers them. The
        Commissioners' run later than the MEPs' (their own delivery), so they are read from the data, once."""
        if not hasattr(self, "_dates"):
            r = self.q("SELECT min(date) AS a, max(date) AS b FROM platform_posts_search")[0]
            say = lambda d: f"{int(d[8:10])} {datetime.date.fromisoformat(d[:10]):%B %Y}"   # noqa: E731
            self._dates = f"posts from {say(r['a'])} to {say(r['b'])} and the comments on them" if r["a"] else None
        return self._dates

    def build(self, key):
        r = self.q("SELECT value FROM build_info WHERE key = ?", (key,))
        return r[0]["value"] if r else None

    # ---------------------------------------------------------------- member names
    def find_in_text(self, text):
        """Members named in free text (full EN/JA name, or a surname that only one member has). Used by the rules and as a router hint."""
        t = normalise_name(text)
        words = set(re.findall(r"[a-z']+", (text or "").lower()))
        hits = []
        for m in self.members:
            if (m["name_en_norm"] and m["name_en_norm"] in t) or (m["name_ja_norm"] and m["name_ja_norm"] in t):
                hits.append(m["member_id"])
        if hits:
            return hits
        sur_en = {}
        sur_ja = {}
        for m in self.members:
            sur_en.setdefault(m["surname_en"], []).append(m["member_id"])
            if len(m["surname_ja"]) >= 2:
                sur_ja.setdefault(m["surname_ja"], []).append(m["member_id"])
        for s, ids in sur_en.items():
            # unique also among the parts of other surnames: one member's whole surname can be part of others' (three MEPs, 27 Nov)
            if s and len(s) >= 4 and s in words and len(ids) == 1 and len(self.names.parts.get(name_key(s), ids)) == 1:
                hits.append(ids[0])
        for s, ids in sur_ja.items():
            if s in t and len(ids) == 1:
                hits.append(ids[0])
        return list(dict.fromkeys(hits))

    def surnames_in_text(self, text):
        """Members' surnames written in the question, also shared ones (as written, for resolve()): the router's safety net when
        it named nobody. English: whole words of 3+ letters, never a prefecture name (Ishikawa, Nagano …: a place first).
        Japanese: only with a title or honorific after it (a surname + さん or 議員), since a bare 中山 is also 中山間 ("hilly areas")."""
        words = WORDS.findall(text or "")   # accented letters too ("Peña")
        pref = {p.lower() for p in self.enums.get("prefecture") or []}
        en = ({m["surname_en"] for m in self.members if len(m["surname_en"]) >= 3}
              | {normalise_name(p) for m in self.members for p in m["surname_parts"] if p.lower() not in NOT_BARE}) - pref
        out = [w for w in words if normalise_name(w) in en]
        for s in sorted({m["surname_ja"] for m in self.members if len(m["surname_ja"]) >= 2}, key=len, reverse=True):
            if re.search(re.escape(s) + JA_TITLE, text or "") and not any(s in o for o in out):
                out.append(s)
        return list(dict.fromkeys(out))

    # ---------------------------------------------------------------- members by description (SQL decides who)
    def resolve_who(self, posts=None, committees=None, districts=None, roles=None, parties=None):
        """Descriptors from the router -> member_ids, by SQL (tables posts = EP leadership posts, committees, members).
        (districts: KAI's constituencies; MAIA has none, the member state is a filter.)
        Text is matched as the whole phrase, else all its words in any order; never by a single word ("Foreign Affairs"
        must not match "Consumer Affairs"). Returns (member_ids, log, unmatched); log = [{descriptor, sql, params, members}]."""
        ids, log, unmatched = [], [], []

        def text_match(column, text, base_where, base_params, table):
            # generic words the router may add ("… (special) committee") are not part of a committee's name: never required
            words = [w for w in re.findall(r"[A-Za-z]+", text) if len(w) >= 4 and w.lower() not in GENERIC_NAME_WORDS]
            tries = [([f"{column} LIKE ?"], [f"%{text}%"])]
            generic = any(w.lower() in GENERIC_NAME_WORDS for w in re.findall(r"[A-Za-z]+", text))
            if len(words) > 1 or (words and generic):   # all words, any order; never "any word" ("Space Policy" for "space travel")
                tries.append(([" AND ".join([f"{column} LIKE ?"] * len(words))], [f"%{w}%" for w in words]))
            for where, params in tries:
                sql = f"SELECT DISTINCT member_id FROM {table} WHERE " + " AND ".join(base_where + where)
                rows = [r["member_id"] for r in self.q(sql, base_params + params)]
                if rows:
                    return sql, base_params + params, rows
            return sql, base_params + params, []

        def record(label, sql, params, rows, why=None):
            log.append({"descriptor": label, "sql": sql, "params": params, "members": [self.by_id[i]["name_en"] for i in rows],
                        **({"why": {self.by_id[i]["name_en"]: why[i] for i in rows if i in why}} if why else {})})
            (ids.extend(rows) if rows else unmatched.append(label))

        rank_phrase = {"prime_minister": "Prime Minister", "chief_cabinet_secretary": "Chief Cabinet Secretary",
                       "deputy_chief_cabinet_secretary": "Deputy Chief Cabinet Secretary"}
        for p in posts or []:
            title = ((p or {}).get("title") or "").strip().replace("efence", "efense")
            if title:   # the post as written: the exact title first (then contained in a longer combined title), rank / area only after
                cur_flag = (p or {}).get("current")
                found_t, sql_t, prm_t = [], "", []
                for how, val in (("LOWER(post) = LOWER(?)", title), ("LOWER(post) LIKE LOWER(?)", f"%{title}%")):
                    if how.endswith("LIKE LOWER(?)") and len(title) < 12:
                        continue
                    for cf in ([cur_flag] if cur_flag is not None else [1, None]):   # not said: the holder now, else anyone who held it
                        w, prm_t = [how], [val]
                        if cf is not None:
                            w.append("current = ?")
                            prm_t.append(1 if cf else 0)
                        sql_t = f"SELECT DISTINCT member_id FROM posts WHERE {' AND '.join(w)}"
                        found_t = [r["member_id"] for r in self.q(sql_t, prm_t)]
                        if found_t:
                            break
                    if found_t:
                        break
                if found_t and cur_flag is False:   # "former" = held before and not now, as for rank / area below
                    now = {r["member_id"] for r in self.q("SELECT member_id FROM posts WHERE LOWER(post) = LOWER(?) AND current = 1", [title])}
                    found_t = [m for m in found_t if m not in now] or found_t
                if found_t:
                    record(f"post: {'former ' if cur_flag is False else ''}{title}", sql_t, prm_t, found_t)
                    continue
            rank, area = (p or {}).get("rank") or "any", ((p or {}).get("area") or "").strip().replace("efence", "efense")
            current = (p or {}).get("current")
            base_where, base_params = (["rank = ?"], [rank]) if rank != "any" else ([], [])
            if current is None:
                # not said: "the agriculture minister" means the one in office now; only if nobody holds it now, anyone who did
                cur = self._posts_match(area, base_where + ["current = ?"], base_params + [1], text_match)
                current = True if cur else None
            where, params = list(base_where), list(base_params)
            if current is not None:
                where.append("current = ?")
                params.append(1 if current else 0)
            label = f"post: {'former ' if current is False else ''}{rank.replace('_', ' ')}" + (f" · {area}" if area else "")
            if area:
                sql, prm, rows = text_match("area", area, where, params, "posts")
            elif where:
                sql = f"SELECT DISTINCT member_id FROM posts WHERE {' AND '.join(where)}"
                prm, rows = params, [r["member_id"] for r in self.q(sql, params)]
            else:
                continue
            if current is False:
                # former posts are also written in the profile background ("Former Prime Minister (DPJ, 2011–12)"): the exact
                # phrase only, so "former … secretary to the Prime Minister" doesn't count
                phrase = rank_phrase.get(rank) or (f"{area} Minister" if rank == "minister" and area else None)
                if phrase:
                    bsql = "SELECT member_id FROM members WHERE background LIKE ?"
                    rows += [r["member_id"] for r in self.q(bsql, [f"%former {phrase}%"]) if r["member_id"] not in rows]
                    sql += f"\n-- plus: {bsql}"
                    prm = prm + [f"%former {phrase}%"]
                # "former" = held before and NOT now (the data sometimes repeats a current post in past_posts)
                now = self._posts_match(area, base_where + ["current = ?"], base_params + [1], text_match)
                rows = [r for r in rows if r not in now]
            record(label, sql, prm, rows)
        for role in roles or []:   # party roles: looked up in the roles table (current / former), else matched in the background text
            role = (role or "").strip()
            if role and self.party_roles:
                ever = bool(re.match(r"ever\s+", role, re.I))
                former = bool(re.match(r"(former|ex-|previous)\s+", role, re.I))
                want = re.sub(r"^(former|ex-|previous|ever)\s+", "", role, flags=re.I).lower().strip()
                # status unknown (NULL: the official bio lists posts held, current or past) is included, and flagged; "ever" = any
                where, params = (["r.body_type = 'party'"], []) if ever else \
                    (["r.body_type = 'party'", "(r.former = ? OR r.former IS NULL)"], [1 if former else 0])
                sql = f"SELECT r.member_id, r.role_en, r.role_ja, r.former, r.body_name FROM roles r JOIN members m USING(member_id) WHERE {' AND '.join(where)}"
                ja = PARTY_TITLE_JA.get(re.sub(r"^the\s+", "", want))
                qual = re.compile(r"\b(deputy|vice|acting|assistant|co|honorary|former)\b", re.I)

                def is_role(title):   # "leader" is the leader, not the deputy leader; the role must END with the asked title
                    t = (title or "").lower().strip()
                    head = t[: t.rfind(want)] if t.endswith(want) else None
                    return head is not None and not (qual.search(head) and not qual.search(want))
                hits = [r for r in self.q(sql, params)
                        if (_title_ja(r["role_ja"]) in ja if ja and r["role_ja"] else is_role(r["role_en"]))
                        and (not parties or _post_party_ok(r["body_name"], self.by_id[r["member_id"]]["party"], parties))]
                found = list(dict.fromkeys(r["member_id"] for r in hits))
                unknown = sorted({r["member_id"] for r in hits if r["former"] is None})
                record(f"role: {role}" + (f" · {', '.join(parties)}" if parties else "")
                       + (" (official bio: post held, current or past)" if unknown else ""),
                       sql + (f"\n-- Japanese title is one of {ja}" if ja else f"\n-- role title ends with '{want}'"), params, found,
                       why={m: "; ".join(dict.fromkeys(f"{r['role_ja'] or r['role_en']} ({r['role_en']}), {r['body_name']}, "
                                                       + {1: "former", 0: "current"}.get(r["former"], "official bio: held, current or past not stated")
                                                       for r in hits if r["member_id"] == m)) for m in found})
                continue
            if role:
                where, params = ["background LIKE ?"], [f"%{role}%"]
                if parties:
                    where.append(f"party IN ({','.join('?' * len(parties))})")
                    params += list(parties)
                sql = f"SELECT member_id FROM members WHERE {' AND '.join(where)}"
                record(f"role: {role}" + (f" · {', '.join(parties)}" if parties else ""), sql, params,
                       [r["member_id"] for r in self.q(sql, params)])
        for c in committees or []:
            name, role = ((c or {}).get("name") or "").strip(), (c or {}).get("role") or "any"
            if name:
                where, params = (["role = ?"], [role]) if role != "any" else ([], [])
                if role in ("member", "any"):
                    # a committee's members are its full members, its chair and vice-chairs among them; substitutes only when asked
                    # for (role substitute). "the members of ENVI" read as role member left out its chair and vice-chairs, and as role
                    # "any" took in its substitutes too: 37 or 82 MEPs for SANT's 42, depending on the AI's run (1 Dec 2026)
                    where, params = ["role IN (?, ?, ?)"], ["member", "chair", "vice-chair"]
                # by its code when the descriptor holds one ("SANT", "Public Health (SANT)"): only the full name was searched, and
                # "SANT" matched nobody though 82 MEPs sit on it (1 Dec 2026); else by its name
                code = next((w.upper() for w in re.findall(r"[A-Za-z]+", name) if w.upper() in self.committee_codes), None)
                if code:
                    sql = "SELECT DISTINCT member_id FROM committees WHERE " + " AND ".join(where + ["UPPER(code) = ?"])
                    found = (sql, params + [code], [r["member_id"] for r in self.q(sql, params + [code])])
                else:
                    found = text_match("committee", name, where, params, "committees")
                record(f"committee: {name}" + (f" ({role})" if role != "any" else ""), *found)
        return list(dict.fromkeys(ids)), log, unmatched

    def match_evidence_types(self, keywords):
        """Keywords ("retailers' newspaper", "endorsements", "news") -> the exact evidence_type values in the data. Every word of a
        keyword must start a word of the type ("news" matches "News", not "newspaper"; plural s is ignored)."""
        out = []
        for kw in keywords or []:
            words = [w.rstrip("s") if len(w) > 4 else w for w in re.findall(r"[a-z0-9]+", (kw or "").lower().replace("'", ""))]
            words = [w for w in words if w not in ("the", "of", "and", "by", "in", "on", "a")]
            hits = []
            for t in self.evidence_types:
                tl = t.lower().replace("'", "")
                if words and all(re.search(r"\b" + re.escape(w) + r"(e?s)?\b", tl) for w in words):
                    # prefer types where the keyword's words stand together, at most one word apart ("caucus list" vs "caucus meeting
                    # attendance … list"; "retailers' newspaper" still matches "retailers' federation newspaper")
                    flat = re.sub(r"[^a-z0-9]+", " ", tl)
                    pairs = sum(1 for a, b in zip(words, words[1:]) if re.search(rf"\b{re.escape(a)}(e?s)? (\w+ )?{re.escape(b)}", flat))
                    hits.append((pairs, t))
            best = max((p for p, _ in hits), default=0)
            out += [t for p, t in hits if p == best]
        return list(dict.fromkeys(out))

    def _posts_match(self, area, where, params, text_match):
        if area:
            return text_match("area", area, where, params, "posts")[2]
        if not where:
            return []
        return [r["member_id"] for r in self.q(f"SELECT DISTINCT member_id FROM posts WHERE {' AND '.join(where)}", params)]

    def _fuzzy(self, raw, n):
        """Spelling-tolerant score per member. Two or more words: first name vs first name and surname vs surname (either
        order). One word: the surname. Always also the whole name (English and Japanese)."""
        words = [normalise_name(w) for w in re.findall(r"[a-z']+", unicodedata.normalize("NFKC", raw or "").lower())]
        ratio = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0   # noqa: E731
        scored = []
        for m in self.members:
            sc = max(ratio(n, m["name_en_norm"]), ratio(n, m["name_ja_norm"]))
            if len(words) >= 2:
                a, b = words[0], words[-1]
                sc = max(sc, (ratio(a, m["given_en"]) + ratio(b, m["surname_en"])) / 2,
                         (ratio(b, m["given_en"]) + ratio(a, m["surname_en"])) / 2)
            elif len(words) == 1 and len(words[0]) >= 4:
                sc = max(sc, 0.97 * ratio(words[0], m["surname_en"]))
            scored.append((sc, m["member_id"]))
        return sorted(scored, reverse=True)

    def resolve(self, names, known=None):
        """resolve_map() for callers that only need the members."""
        found, unclear = self.resolve_map(names, known)
        return list(dict.fromkeys(found.values())), unclear

    def resolve_map(self, names, known=None, focus=None):
        """Names as written (EN or JA, misspellings tolerated) -> ({name: member_id}, unclear: {name: [candidate member_ids]}).
        A member's full Japanese name is unique, so that is who a name must trace back to. A name that doesn't, because it gives a
        different person's given name (the same surname is not the same person), matches nobody or matches several, goes to `unclear` with the
        closest candidates: the answer asks "did you mean …?" instead of answering about the wrong person. `known`: what this
        conversation has already settled ({name: member_id}), so a shared surname stays the same member after the user chose one.
        `focus`: the members the conversation is about: an unclear name that fits exactly one of them means that one."""
        known = {name_key(LEAD_FILLER.sub("", HONORIFICS.sub("", clean_name(k)))): v for k, v in (known or {}).items() if v in self.by_id}
        found, unclear, bare = {}, {}, set()
        for raw in names or []:
            cleaned = LEAD_FILLER.sub("", HONORIFICS.sub("", clean_name(raw)))   # "now Bay" -> Bay (the router copies the words)
            n = name_key(cleaned)
            if not n:
                continue
            if n in known:
                found[raw] = known[n]
                continue
            exact = self.names.full.get(n, [])
            if not exact:
                exact = self.names.parts.get(n, [])
                if exact:
                    bare.add(raw)
            if not exact and n.endswith("s") and len(self.names.parts.get(n[:-1], [])) > 1:
                # a plural surname means all who have it: "compare the two Bays" (27 Nov: asked which one). Keys "Bays #2" … carry
                # the others (route() keeps them out of the conversation's name memory: a plural is not one person)
                for k, mid in enumerate(self.names.parts[n[:-1]], 1):
                    found[raw if k == 1 else f"{raw} #{k}"] = mid
                continue
            if not exact and JA_CHARS.search(n):
                # a member's surname + a given name that isn't theirs: another person, or the same one in other characters (a given name in other characters; there is no reading to compare). Never assumed: the candidates are offered and the choice is remembered
                pref = [m for m in self.members if len(m["surname_ja"]) >= 2 and n.startswith(m["surname_ja"])]
                if pref:
                    top = max(len(m["surname_ja"]) for m in pref)
                    unclear[raw] = [m["member_id"] for m in pref if len(m["surname_ja"]) == top]
                    continue
            if len(exact) == 1:
                found[raw] = exact[0]
                continue
            if len(exact) > 1:
                unclear[raw] = exact
                continue
            scored = self._fuzzy(cleaned, n)
            (s1, best), s2 = scored[0], scored[1][0]
            if s1 >= 0.78 and s1 - s2 >= 0.08 and self._same_person(cleaned, best):   # clearly one member, despite the spelling
                found[raw] = best
            else:                                    # no clear match: suggest the closest ones
                unclear[raw] = [mid for sc, mid in scored if sc >= 0.6 and (sc == s1 or (sc, mid) in scored[:3])]
        # the conversation's families: right after one member of a family, "and <first name>?" is that family's, not one of five
        # members with that first name (27 Nov)
        family = {name_key(self.by_id[i]["surname_en"]) for i in list(focus or ()) + list(known.values()) if i in self.by_id}
        for raw, cands in list(unclear.items()):
            hit = [c for c in cands if c in (focus or ())]
            if raw in bare and len(hit) != 1:   # accents aside: DAVID and DÁVID are one family name as people write it
                hit = [c for c in cands if name_key(self.by_id[c]["surname_en"]) in family and c not in (focus or ())]
            if raw in bare and len(hit) == 1:
                found[raw] = hit[0]
                del unclear[raw]
        return found, unclear

    def _same_person(self, raw, member_id):
        """A misspelling may be accepted only when every part of the name is close: a shared surname doesn't make "Taro Yamamoto"
        Sakon Yamamoto, however close the whole strings look. Japanese has no spelling to be near: it must match exactly."""
        if JA_CHARS.search(raw or ""):
            return False
        words = [normalise_name(w) for w in re.findall(r"[a-z']+", unicodedata.normalize("NFKC", raw or "").lower())]
        if len(words) < 2:
            return True
        m = self.by_id[member_id]
        ratio = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0   # noqa: E731
        a, b = words[0], words[-1]
        return any(ratio(g, m["given_en"]) >= 0.72 and ratio(f, m["surname_en"]) >= 0.75 for g, f in ((a, b), (b, a)))
