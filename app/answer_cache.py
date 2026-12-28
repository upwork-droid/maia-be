"""Answers already given, kept for the same first question (2 Dec 2026): the front panel's starter questions and a question asked
again come back at once instead of being searched, written and checked again (12-40 s).

Only a conversation's FIRST question is kept (no history, nobody in focus, no names remembered, no pop-up answer): a follow-up
depends on the chat before it. The key is the question (case and spaces ignored), the sources and filters as sent, and the DATA
VERSION: the newest maia_ingest run in the database the backend reads (ingest_runs). A delta load adds a run, so after any data
update every kept answer stops matching and the next one is computed from the new data; live (Cloud SQL) and local each read their
own. Kept in this process's memory: a deploy or restart starts empty (a new MAIA version never reuses the old one's answers).
At most MAX answers, each for at most TTL_S; CACHE=0 turns it off; an admin can empty it (POST /api/admin/cache/clear).
"""
import collections
import hashlib
import json
import os
import threading
import time

ON = os.environ.get("CACHE", "1") != "0"
MAX = int(os.environ.get("CACHE_MAX", "300"))
TTL_S = float(os.environ.get("CACHE_TTL_S", str(24 * 3600)))
VERSION_EVERY_S = 30   # the data version is read again at most this often (one small query)

_lock = threading.Lock()
_kept = collections.OrderedDict()   # key -> (stored at, value)
_version = {"at": 0.0, "value": None}


def data_version(store):
    """The newest maia_ingest run in the database (its run_id and when it finished): changes with every load."""
    now = time.time()
    if now - _version["at"] < VERSION_EVERY_S and _version["value"] is not None:
        return _version["value"]
    try:
        r = store.q("SELECT max(run_id) AS run, max(finished_at) AS at FROM ingest_runs")[0]
        value = f"{r['run']}@{r['at']}"
    except Exception:   # noqa: BLE001 - no version known: nothing is kept or reused
        value = None
    _version.update(at=now, value=value)
    return value


def cacheable(body):
    """A conversation's first question: nothing before it that it could depend on."""
    return ON and not (body.history or body.known_names or body.pending_names or body.focus_members or body.focus_choice
                       or body.cleared_filters)


def key(body, version):
    if version is None:
        return None
    question = " ".join(body.question.lower().split()).strip(" ?.!")
    parts = {"q": question, "sources": body.sources, "filters": body.filters.model_dump(), "ignore": sorted(body.ignore),
             "member_from": body.member_from, "data": version}
    if getattr(body, "post", None):   # the post a button names: the same words about another post are another question (added only
        parts["post"] = body.post.model_dump()   # when set, so the answers kept before 17 Dec keep their keys)
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def get(k):
    if not k:
        return None
    with _lock:
        hit = _kept.get(k)
        if not hit:
            return None
        if time.time() - hit[0] > TTL_S:
            del _kept[k]
            return None
        _kept.move_to_end(k)
        return hit[1]


def put(k, value):
    if not k:
        return
    with _lock:
        _kept[k] = (time.time(), value)
        _kept.move_to_end(k)
        while len(_kept) > MAX:
            _kept.popitem(last=False)


def clear():
    with _lock:
        n = len(_kept)
        _kept.clear()
    _version.update(at=0.0, value=None)
    return n
