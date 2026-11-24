"""Retriever: "Search in" limits -> SQL first (who) -> Chroma (meaning) per query type, + safe SQL tables + the member-context block.
Plan section 6.
"""
import asyncio
import collections
import random
import math
import hashlib
import datetime
import re
import time

from . import config, llm, prompts
from .country import C, INST, WEB
from .router import ALL_SOURCES, DEFAULT_SOURCES, NEEDS, TOBACCO_ORDER
from .scope import (CROSS_PLATFORM_POINTS, FILTER_KEYS, PLATFORM_WORD, Scope, _and, _evidence_clause, _in, _ts, build_scope,  # noqa: F401
                    card_where, comment_sentiments, comment_sql_filter, comment_where, describe, enforce, merge_filters,
                    model_lines, on_platforms, who_member_ids, who_sql)
from .scope import (STAT_EXPR, money_filters, describes_group, evidence_asked, evidence_filter_on, evidence_stats, fetch_wider, filters_applied, in_period, issue_kinds, issue_rows, keep_items, period_of,  # noqa: F401
                    platform_rows, platforms_of, read_evidence, read_payments, record_allows, stance_on, table_sql, table_target, theme_where, tobacco_filter_on, unapplied, web_filter_on,
                    without_stance, asked_stances, with_period)
from .shared import CARDS, COMMENTS, SENTIMENT_TO_STANCE

BRANCH_OF_SOURCE = {"tobacco": "public_record", "comment_cards": "commenters"}
TEXT_SOURCES = ("tobacco", "comment_cards", "comments")


# ---------------------------------------------------------------- sources + filters
def effective_sources(requested, route):
    """requested = "auto" (the panel's "All sources", the default) or a list of ticked sources.
    All sources = all four, for every question (except out of scope). Ticked = a hard limit to exactly those.
    The router's own pick is kept only as `suggested_sources` (for the panel's hint when the ticks leave something out)."""
    suggested = route.get("suggested_sources") or DEFAULT_SOURCES.get(route["query_type"], list(TEXT_SOURCES))
    if requested == "auto" or not requested:
        used = list(ALL_SOURCES)   # also for out_of_scope: the data decides (see retrieve)
        missing = []
    else:
        used = [s for s in requested if s in ("tobacco", "comment_cards", "comments", "facts")]
        need = NEEDS.get(route["query_type"])
        missing = [need] if need and need not in used else []
        if route["query_type"] == "public_opinion" and not ({"comment_cards", "comments"} & set(used)):
            missing = ["comment_cards"]
    return used, list(suggested), missing


def topic_only(store, question, member_ids):
    """When the search is already filtered to named members, take their names out of the question before embedding it.
    Every record of a member starts with their name, so with the name in the question ALL their records look close and the
    ranking (and the relevance cut) can't tell the topic apart."""
    q = question or ""
    for mid in member_ids or []:
        m = store.by_id.get(mid)
        if not m:
            continue
        names = {m["name_en"], m["name_ja"], (m["name_ja"] or "").replace(" ", ""), m["name_en"].split()[-1] if m["name_en"] else "",
                 m["surname_ja"]}
        for n in sorted((n for n in names if n and len(n) >= 2), key=len, reverse=True):
            q = re.sub(re.escape(n), " ", q, flags=re.I)
    q = re.sub(r"\(\s*\)", " ", q)
    return re.sub(r"\s+", " ", q).strip() or question


# ---------------------------------------------------------------- Chroma
def _query(store, coll, emb, where, n):
    col = store.cols.get(coll)
    if col is None or n <= 0:
        return []
    r = col.query(query_embeddings=[emb], n_results=n, where=where, include=["documents", "metadatas", "distances"])
    out = []
    for i, doc, md, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0]):
        out.append({"kind": "comment" if coll == COMMENTS else "card", "id": i, "text": doc, "md": md or {}, "distance": dist})
    return out


def diversify(items, k, per_theme=config.MAX_PER_THEME, per_member=None):
    """Keep the ranking, but at most per_theme per theme_key and per_member per member; then the top k."""
    out, th, mem = [], collections.Counter(), collections.Counter()
    for p in items:
        tk, mid = p["md"].get("theme_key"), p["md"].get("member_id")
        if tk and th[tk] >= per_theme:
            continue
        if per_member and mid and mem[mid] >= per_member:
            continue
        out.append(p)
        if tk:
            th[tk] += 1
        if mid:
            mem[mid] += 1
        if len(out) >= k:
            break
    return out


def relevant(items, margin=None):
    """Keep hits within `margin` of the best hit (same collection): cuts off-topic filler when few records really match."""
    margin = config.RELEVANCE_MARGIN if margin is None else margin
    if not items:
        return items
    best = min(p["distance"] for p in items)
    return [p for p in items if p["distance"] <= best + margin]


def search(store, emb, f, member_ids, used, k_cards, k_comments, per_member=None, per_theme=config.MAX_PER_THEME, point_types=None):
    """Chroma search over the allowed sources. The two card branches are searched separately when both are in use, each with its
    own filters (praised/criticised only means something for comment cards, tobacco side only for tobacco evidence) and half the
    results, so neither crowds out the other; then merged by distance and cut to the relevant band."""
    branches = [BRANCH_OF_SOURCE[s] for s in ("tobacco", "comment_cards") if s in used]
    cards, comments = [], []
    if member_ids == []:   # the filters match nobody: nothing to search (an empty list in a Chroma clause means NO limit)
        return cards, comments
    if branches and k_cards:
        k_each = k_cards if len(branches) == 1 else max(3, k_cards // 2)
        for b in branches:
            got = keep_items(f, _query(store, CARDS, emb, card_where(f, member_ids, [b], point_types), (6 if fetch_wider(f) else 3) * k_each), ("platform", "period"))
            cards += diversify(got, k_each, per_theme=per_theme, per_member=per_member)
            cards.sort(key=lambda p: p["distance"])
    if "comments" in used and k_comments:
        comments = relevant(diversify(_query(store, COMMENTS, emb, comment_where(f, member_ids), 3 * k_comments), k_comments,
                                      per_theme=per_theme, per_member=per_member))
    return cards, comments


CARD_ORDER = {"posts_about": 0, "praised": 1, "criticised": 2, "theme": 3}


def member_card(store, mid, f=None):
    """A member's whole comment card, as the dashboard shows it: an overview (comments per platform and their stance mix, from SQL)
    + every card point in the card's order (posts about → loved for → criticised for → platform themes by share). With a
    sentiment, only the matching part: praise = loved for + supportive/mixed themes; criticism = criticised for + critical/mixed themes."""
    m = store.by_id.get(mid)
    if not m or not m.get("analysis_id"):
        return []
    got = store.cols[CARDS].get(where={"$and": [{"member_id": mid}, {"source": "commenters"}]}, include=["documents", "metadatas"])
    pts = [{"kind": "card", "id": i, "text": d, "md": md or {}, "distance": None} for i, d, md in zip(got["ids"], got["documents"], got["metadatas"])]
    # Half the themes (987 of 2,004) have no card point of their own: the card build folded them into others (card_id empty). The
    # dashboard still lists them, so they come from the themes table in the same shape as a theme point; before, they reached an answer
    # only through example comments of the member's 6 biggest themes, and the dashboard check missed them (19 Nov: 7 of its 9 misses)
    have = {p["md"].get("theme_key") for p in pts}
    for t in store.q("SELECT t.*, mp.platform_comments FROM themes t "
                     "LEFT JOIN member_platforms mp ON mp.member_id = t.member_id AND mp.platform = t.platform "
                     "WHERE t.member_id = ? AND COALESCE(t.card_id, '') = ''", (mid,)):
        if t["theme_key"] in have:
            continue
        share = round((t["share"] or 0) * 100)
        of = f" of {t['platform_comments']:,} comments" if t["platform_comments"] else " of the comments"
        pts.append({"kind": "card", "id": f"{mid}-theme-{t['theme_key']}", "distance": None,
                    "text": f"{m['name_en']} ({m['name_ja']}) | comments_theme · {t['platform']} | Comment theme on {t['platform']} "
                            f"({share}%{of}, {t['stance']}): {t['label']}. {t['description'] or ''}".strip(),
                    "md": {"member_id": mid, "name_en": m["name_en"], "name_ja": m["name_ja"], "source": "commenters", "point_type": "theme",
                           "category": "comments_theme", "platform": t["platform"], "sentiment": t["sentiment"], "stance": t["stance"],
                           "theme": t["label"], "theme_key": t["theme_key"], "share_pct": share, "theme_comments": t["comments"],
                           "platform_comments": t["platform_comments"], "from_themes_table": True}})
    pts = keep_items(f or {}, pts, ("stance", "platform"))   # "FB" ticked: no X / IG / YT themes; a stance: only the matching part
    platforms = platforms_of(f)
    pts.sort(key=lambda p: (CARD_ORDER.get(p["md"].get("point_type"), 9), p["md"].get("platform") or "", -(p["md"].get("share_pct") or 0)))
    # the card's "What comes up on each platform" header: comments and stance mix per platform
    mix = store.q("SELECT t.platform, t.stance, ROUND(SUM(t.share) * 100) AS pct, mp.platform_comments AS n FROM themes t "
                  "LEFT JOIN member_platforms mp ON mp.member_id = t.member_id AND mp.platform = t.platform "
                  "WHERE t.member_id = ? GROUP BY t.platform, t.stance ORDER BY t.platform, pct DESC", (mid,))
    per = {}
    for r in mix:
        per.setdefault(r["platform"], [r["n"], []])[1].append(f"{int(r['pct'])}% {r['stance']}")
    lines = [f"{p}: {n} comments, {' '.join(s)}" for p, (n, s) in per.items() if p in (platforms or per)]
    lines += ["overall mood, " + reaction_line(r) for r in platform_rows(f, reactions_for(store, mid))]
    ov = (m.get("comments_overview_text") or "").split("|", 2)[-1].strip() if "comments_overview_text" in m else ""
    if not ov:
        row = store.q("SELECT comments_overview_text FROM members WHERE member_id = ?", (mid,))
        ov = ((row[0]["comments_overview_text"] or "") if row else "").split("|", 2)[-1].strip()
    if platforms:   # the card's overview text compares all platforms: with a platform chosen, only that platform's numbers
        ov = f"(only {', '.join(platforms)}, as chosen)"
    head = {"kind": "card", "id": f"{mid}-comments_overview", "distance": None,
            "text": f"{m['name_en']} ({m['name_ja']}) · comment card overview | {ov} By platform: {'; '.join(lines)}.",
            "md": {"member_id": mid, "name_en": m["name_en"], "name_ja": m["name_ja"], "point_type": "overview", "source": "commenters",
                   "category": "comments_overview"}}
    return ([] if stance_on(f) else [head]) + pts   # an all-stance overview cannot satisfy a selected stance


def per_theme_examples(store, emb, f, member_ids, max_themes=6, per_theme=2, by="share * comments"):
    """For named members: the best-matching comments from EACH of their relevant themes (biggest first: by share × comments, or by
    share), across all their platforms, instead of the closest few overall (which can all come from one platform)."""
    where, params = theme_where(f, member_ids)
    themes = store.q(f"SELECT theme_key FROM themes WHERE {' AND '.join(where)} ORDER BY {by} DESC LIMIT {max_themes}", params)
    out = []
    for t in themes:
        tw = without_stance(f)
        out += _query(store, COMMENTS, emb, _and([comment_where(tw, member_ids), {"theme_key": t["theme_key"]}]), per_theme)
    return out


# ---------------------------------------------------------------- topic overview: everything on a topic, no caps
TOPIC_TYPES = ("topic_search", "public_opinion", "comment_examples", "compare")


def _kw_regex(keywords):
    """English words match whole words (+ plural), so "tax" doesn't match "taxi"; Japanese terms match as written."""
    parts = [r"(?<![A-Za-z])" + re.escape(k) + r"(?:e?s)?(?![A-Za-z])" if re.search(r"[A-Za-z]", k) else re.escape(k) for k in keywords]
    return re.compile("|".join(parts), re.I)


GENERIC_TOPIC_WORDS = {"spending", "budget", "budgets", "policy", "policies", "issue", "issues", "plan", "plans", "cost", "costs",
                       "money", "funding", "increase", "increases", "member", "members", "government", "japan", "japanese", "public"}


def core_words(keywords):
    """The words inside multi-word English topic phrases, without generic ones ("defence spending" -> "defence"): for the members'
    own records, which summarise a speech or a news item in their own words. "defence spending" matched none of the records on
    the defence tax; "defence" finds them, and the relevance check keeps those really on the topic (19 Nov)."""
    words = [w for k in keywords if len(re.findall(r"[A-Za-z]+", k)) > 1 for w in re.findall(r"[A-Za-z][A-Za-z'-]{3,}", k)]
    return list(dict.fromkeys(w for w in words if w.lower() not in GENERIC_TOPIC_WORDS))


PLATFORM_ORDER = ["Facebook", "Instagram", "X", "YouTube"]


EVIDENCE_SHORT = [tuple(x) for x in C["tobacco"]["evidence_labels"]]   # app/country/<code>.json


def _evidence_label(md):
    t = md.get("evidence_type") or ("Diet speech" if md.get("point_type") == "diet" else "Evidence")
    short = next((v for k, v in EVIDENCE_SHORT if t.startswith(k)), t.split(" (")[0])
    year = (md.get("date") or "")[:4]
    return short + (f" {year}" if year.isdigit() else "")


def stakeholders(store, comments, cards):
    """The table under the answer, the ONLY place sources are listed (no inline citations): every member the comments, comment-card
    points and tobacco evidence come from, with the platforms and the evidence (linked to the original document); most-used member
    first; no counts, no stance. Built from the data, so it is complete and can't be misattributed."""
    com, card, weight = collections.defaultdict(set), collections.defaultdict(set), collections.Counter()
    ev = collections.defaultdict(dict)   # member -> {label: url}
    for p in comments:
        mid = p["md"].get("member_id")
        com[mid].add(p["md"].get("platform") or "")
        weight[mid] += 1
    for p in cards:
        mid = p["md"].get("member_id")
        if p["md"].get("source") == "public_record":   # tobacco evidence and Diet speeches: label + link to the document
            ev[mid].setdefault(_evidence_label(p["md"]), p["md"].get("source_url") or "")
            weight[mid] += 1
            continue
        plats = {p["md"]["platform"]} if p["md"].get("platform") else \
            set(re.findall(r"\b(Facebook|Instagram|YouTube|X)\b", (p["text"] or "").split("|", 2)[-1]))   # "(YouTube, about 44% …)"
        card[mid] |= plats or {""}
        weight[mid] += 1
    order = lambda ps: ", ".join([x for x in PLATFORM_ORDER if x in ps] + (["yes"] if "" in ps and not ps - {""} else []))   # noqa: E731
    rows = []
    for mid, _ in weight.most_common():
        m = store.by_id.get(mid)
        if m:
            rows.append({"member_id": mid, "member": m["name_en"], "member_ja": m["name_ja"], "people_index": m.get("people_index"),
                         "comments": order(com.get(mid, set())), "card": order(card.get(mid, set())),
                         "evidence": [{"label": k, "url": v} for k, v in sorted(ev.get(mid, {}).items(), key=lambda kv: kv[0][-4:], reverse=True)]})
    return rows


RELEVANCE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["keep"],
                    "properties": {"keep": {"type": "array", "items": {"type": "integer"}}}}


def _window(text, rx, width):
    """The part of a text around the first topic word (long comments mention a topic deep inside), else its start."""
    text = (text or "").replace("\n", " ")
    m = rx.search(text)
    if not m:
        return text[:width]
    a = max(0, m.start() - width // 2)
    return ("…" if a else "") + text[a:a + width] + ("…" if a + width < len(text) else "")


async def judge_topic(question, keywords, items, rx):
    """The router model reads every candidate and keeps only those really on the topic (prompts.RELEVANCE: drops cheers / emoji,
    idioms and metaphors, zodiac symbolism, other senses of the word). Parallel batches; a failed batch keeps its items.
    Time budget (TOPIC_JUDGE_BUDGET_S): batches not finished by then are dropped, so a broad topic always answers within
    Firebase's 60 s; batches run in the order of `items`, so put first what must be checked. Returns (kept ids, info);
    info["judged"] = the ids that were checked."""
    head = f"Question: {question}\nTopic words used to find the candidates: {', '.join(keywords)}\n\nItems:\n"
    sem = asyncio.Semaphore(config.TOPIC_JUDGE_PARALLEL)
    failed = []

    async def one(batch):
        lines = []
        for n, p in enumerate(batch):
            md = p["md"]
            if p["kind"] == "comment":
                lines.append(f"[{n}] ({md.get('platform')} comment) EN: {_window(p['text'], rx, 360)} | JA: {_window(md.get('text_original'), rx, 180)}")
            else:
                kind = "tobacco evidence" if md.get("source") == "public_record" else "comment-card point"
                lines.append(f"[{n}] ({kind}) {_window(p['text'].split('|', 2)[-1], rx, 360)}")
        async with sem:
            try:
                out = await llm.complete_json([{"role": "system", "content": prompts.RELEVANCE},
                                               {"role": "user", "content": head + "\n".join(lines)}], RELEVANCE_SCHEMA, name="relevance")
                keep = {i for i in out.get("keep") or [] if isinstance(i, int)}
                return [p["id"] for n, p in enumerate(batch) if n in keep]
            except Exception as e:   # noqa: BLE001 - a failed check keeps the batch (better too much than silently nothing)
                failed.append(f"{type(e).__name__}: {e}"[:200])
                return [p["id"] for p in batch]

    B = config.TOPIC_JUDGE_BATCH
    batches = [items[i:i + B] for i in range(0, len(items), B)]
    tasks = [asyncio.ensure_future(one(b)) for b in batches]   # FIFO on the semaphore: earlier batches go first
    done, pending = await asyncio.wait(tasks, timeout=config.TOPIC_JUDGE_BUDGET_S) if tasks else (set(), set())
    for t in pending:
        t.cancel()
    kept, judged = set(), set()
    for t, b in zip(tasks, batches):
        if t in done and not t.cancelled() and t.exception() is None:
            kept |= set(t.result())
            judged |= {p["id"] for p in b}
    return kept, {"candidates": len(items), "failed_batches": failed, "judged": judged, "batches": len(batches),
                  "unchecked": len(items) - len(judged), "budget_s": config.TOPIC_JUDGE_BUDGET_S}


async def topic_overview(store, emb, f, member_ids, text_sources, keywords, question="", own_words=False):
    """ALL comments and card points on a topic: every one whose text contains one of the topic's words (the English text, or the
    Japanese original of a comment) + everything within TOPIC_MAX_DISTANCE in meaning. No per-theme / per-member caps. The answer
    model gets up to TOPIC_MAX_COMMENTS comments, spread across members; the table holds the exact counts for all of them.
    own_words (what members themselves say: their tobacco records only): the core words of the topic's phrases count too."""
    if own_words:
        keywords = list(dict.fromkeys(list(keywords) + core_words(keywords)))
    rx = _kw_regex(keywords)
    cards, worded = [], set()   # worded: the card points whose text has a topic word
    for b in [BRANCH_OF_SOURCE[s] for s in ("tobacco", "comment_cards") if s in text_sources]:
        where = card_where(f, member_ids, [b])
        got = store.cols[CARDS].get(where=where, include=["documents", "metadatas"])
        hit = {i: {"kind": "card", "id": i, "text": d, "md": md or {}, "distance": None}
               for i, d, md in zip(got["ids"], got["documents"], got["metadatas"]) if rx.search(d.split("|", 2)[-1])}   # not the name header
        worded |= set(hit)
        for p in _query(store, CARDS, emb, where, 150):
            if p["distance"] <= config.TOPIC_MAX_DISTANCE:
                hit.setdefault(p["id"], p)
        cards += keep_items(f, list(hit.values()), ("platform", "period"))
    found = {}
    sql = ""
    mentioning = 0
    sample = None   # a very broad topic: {"top": ids, "rand": ids, "rest_size": n} (stratified: most-liked + a random draw)
    if "comments" in text_sources:
        # All three nets are gathered in SQL (comment_text: fast even for tens of thousands of comments); only the comments that
        # will be checked are then read from the index. Reading every candidate from the index took minutes on one CPU for very
        # broad topics (42,673 comments mention the LDP) and held up the whole question.
        where = comment_where(f, member_ids)   # platform / stance / dates, as everywhere else
        fsql, fparams = comment_sql_filter(f, member_ids)   # the same filters for comment_text
        cols = "id, likes, similar_count, text_en, text_original"
        params = [x for k in keywords for x in (f"%{k}%", f"%{k}%")]
        sql = (f"SELECT {cols} FROM comment_text WHERE ({' OR '.join(['text_en LIKE ? OR text_original LIKE ?'] * len(keywords))})"
               + (f" AND {fsql}" if fsql else ""))
        rows = {r["id"]: r for r in store.q(sql, params + fparams) if rx.search(r["text_en"] or "") or rx.search(r["text_original"] or "")}
        sim = {p["id"]: p for p in _query(store, COMMENTS, emb, where, config.TOPIC_SIM_N) if p["distance"] <= config.TOPIC_MAX_DISTANCE}
        # third net: comment THEMES about the topic (their label / description has a topic word, or their theme card is close in
        # meaning) bring ALL their comments, whatever words those use; the relevance check then keeps the ones on the topic
        tw, tp = [], []
        if member_ids is not None:
            tw.append(f"member_id IN ({','.join('?' * len(member_ids))})")
            tp += list(member_ids)
        themes = store.q("SELECT theme_key, label, description FROM themes" + (f" WHERE {' AND '.join(tw)}" if tw else ""), tp)
        theme_keys = {t["theme_key"] for t in themes if rx.search(t["label"] or "") or rx.search(t["description"] or "")}
        theme_keys |= {c["md"].get("theme_key") for c in cards if c["md"].get("point_type") == "theme" and c["md"].get("theme_key")}
        tk = sorted(k for k in theme_keys if k)
        for i in range(0, len(tk), 400):
            part = tk[i:i + 400]
            for r in store.q(f"SELECT {cols} FROM comment_text WHERE theme_key IN ({','.join('?' * len(part))})"
                             + (f" AND {fsql}" if fsql else ""), part + fparams):
                rows.setdefault(r["id"], r)
        # which to read from the index: all of them, or (a very broad topic) the most-liked TOPIC_MAX_CANDIDATES
        weight = lambda i: ((rows[i]["likes"] or 0) + (rows[i]["similar_count"] or 0)) if i in rows else (   # noqa: E731
            (sim[i]["md"].get("likes") or 0) + (sim[i]["md"].get("similar_count") or 0))
        every_id = set(rows) | set(sim)
        mentioning = len(every_id)
        ranked = sorted(every_id, key=lambda i: (-weight(i), i))
        cap = config.TOPIC_MAX_CANDIDATES
        if mentioning > cap:
            # the most-liked (they carry the content) + a random draw from the rest (it makes the on-topic estimate fair: the
            # most-liked can be more or less on the topic than the rest); the draw is seeded by the question, so repeatable
            n_rand = min(config.TOPIC_RANDOM_SAMPLE, cap // 6)
            top, rest = ranked[:cap - n_rand], ranked[cap - n_rand:]
            rng = random.Random(hashlib.sha256(("|".join(keywords) + "\x1f" + (question or "")).encode()).hexdigest())
            rand = rng.sample(rest, n_rand)
            chosen = top + rand
            sample = {"top": set(top), "rand": set(rand), "rest_size": len(rest)}
        else:
            chosen = ranked
        found = {i: sim[i] for i in chosen if i in sim}
        need = [i for i in chosen if i not in sim]
        for i in range(0, len(need), 500):
            g = store.cols[COMMENTS].get(ids=need[i:i + 500], include=["documents", "metadatas"])
            for cid, d, md in zip(g["ids"], g["documents"], g["metadatas"]):
                found[cid] = {"kind": "comment", "id": cid, "text": d, "md": md or {}, "distance": None}
    every = sorted(found.values(), key=lambda p: -((p["md"].get("likes") or 0) + (p["md"].get("similar_count") or 0)))
    checked = len(every)   # mentioning = comments that mention the topic (word, theme or close meaning): exact
    note = ""
    if sample:   # a very broad topic: the most-liked + a random draw were checked, the rest is estimated
        note = (f" (topic very broad: of {mentioning} comments that mention it, the {len(sample['top'])} most-liked and a random "
                f"{len(sample['rand'])} of the other {sample['rest_size']} were checked)")
    judge = None
    # members' own records that name the topic's word are kept without the AI check: it dropped all 23 defence-tax records in one
    # run of four (19 Nov). They are few, a record naming "defence" discusses defence in some way, and the answer says which take no
    # position; records found by meaning alone are still checked
    sure = {p["id"] for p in cards if p["id"] in worded} if own_words else set()
    to_judge = [p for p in cards if p["id"] not in sure]
    if config.TOPIC_JUDGE and (every or to_judge):
        t0 = time.perf_counter()
        rand_first = [p for p in every if sample and p["id"] in sample["rand"]]
        rest_after = [p for p in every if not (sample and p["id"] in sample["rand"])]
        keep, judge = await judge_topic(question, keywords, rand_first + to_judge + rest_after, rx)
        keep |= sure
        judge["ms"] = round((time.perf_counter() - t0) * 1000)
        judge["kept"] = len(keep)
        cand_ids = {p["id"] for p in every}
        judge.setdefault("judged", cand_ids | {p["id"] for p in to_judge})   # (a judge without a time budget checked everything)
        judge.setdefault("unchecked", 0)
        checked = len(judge["judged"] & cand_ids)   # comments actually checked within the time budget
        if judge["candidates"] and (not judge["judged"] or len(judge.get("failed_batches") or []) >= judge.get("batches", 10 ** 9)):   # not one batch finished, or all failed: nothing was checked, which says nothing about the data
            return [], [], {"not_checked": True, "stakeholders": [], "relevance": judge}
        if judge["unchecked"]:
            note += f" (time limit: {checked} of {len(cand_ids)} candidate comments checked)"
        if judge.get("failed_batches"):
            note += f" ({len(judge['failed_batches'])} batches of the relevance check failed: their items are included unchecked)"
        every = [p for p in every if p["id"] in keep]
        cards = [p for p in cards if p["id"] in keep or p["id"] not in judge["judged"]]   # few, and checked first: an unchecked one stays

    # exact counts over everything that belongs to the topic
    n_by = collections.Counter(p["md"].get("member_id") for p in every)
    c_by = collections.Counter(p["md"].get("member_id") for p in cards)
    mids = sorted(set(n_by) | set(c_by), key=lambda m: (-n_by[m], -c_by[m], m))   # ties by id: the same order every run
    rows = [{"member": store.by_id[m]["name_en"], "party": store.by_id[m]["party"], "comments": n_by[m], "card_points": c_by[m]}
            for m in mids if m in store.by_id]
    count = lambda key: "; ".join(f"{k} {v}" for k, v in collections.Counter(key(p) for p in every).most_common())   # noqa: E731
    desc = (f"comments and comment-card points on the topic; per member. Comments by party: "
            f"{count(lambda p: (store.by_id.get(p['md'].get('member_id')) or {}).get('party'))}. By platform: "
            f"{count(lambda p: p['md'].get('platform'))}. By the stance of their theme: {count(lambda p: p['md'].get('theme_stance'))}"
            + (f". Relevance-checked: {judge['kept']} of {judge['candidates']} candidates belong to the topic" if judge else "") + note)
    totals = {"comments": len(every), "members": len(rows), "card_points": len(cards)}
    judged = judge["judged"] if judge else None
    if not sample and judge and judge["unchecked"] and judged:
        # not a broad topic, but the time budget ran out: what was checked stands for all candidates (simple ratio)
        sample = {"top": set(), "rand": judged & {c for c in found}, "rest_size": len(found)}
    sampled = bool(sample)
    if sampled:   # stratified estimate: on-topic among the most-liked (counted) + the random draw's on-topic share x the rest
        kept_ids = {p["id"] for p in every}
        top_j = sample["top"] & judged if judged is not None else sample["top"]
        rand_j = sample["rand"] & judged if judged is not None else sample["rand"]
        k_top, k_rand, n_r, n_rest = len(kept_ids & top_j), len(kept_ids & rand_j), len(rand_j), sample["rest_size"]
        if top_j and len(top_j) < len(sample["top"]):   # most-liked not all checked in time: scale up from those that were
            k_top = k_top * len(sample["top"]) / len(top_j)
        share = k_rand / max(1, n_r)
        fpc = math.sqrt(max(0.0, (n_rest - n_r) / max(1, n_rest - 1)))   # finite-population correction
        totals = {"comments_mentioning": mentioning, "comments_checked": checked, "comments_on_topic_in_check": len(every),
                  "comments_on_topic_estimated": round(k_top + share * n_rest),
                  "estimate_margin_95": round(1.96 * math.sqrt(share * (1 - share) / max(1, n_r)) * n_rest * fpc),
                  "members_in_check": len(rows), "card_points": len(cards)}
    table = {"target": "comments", "metric": "count", "columns": ["member", "party", "comments", "card_points"], "rows": rows[:60],
             "covers": {"platform": list(platforms_of(f)) or "all"},
             "description": desc, "totals": totals, "sampled": sampled,
             "shown": min(len(rows), 60), "total_rows": len(rows), "partial": len(rows) > 60, "sql": sql, "relevance": judge,
             "keywords": keywords,
             "stakeholders": stakeholders(store, every, cards)}   # everything kept, not only what the answer model reads

    # what the answer model reads: all of them, or (too many) a spread across members, most-liked first within a member
    keep = every
    if len(every) > config.TOPIC_MAX_COMMENTS:
        per = collections.defaultdict(list)
        for p in every:
            per[p["md"].get("member_id")].append(p)
        queues = [sorted(v, key=lambda p: -((p["md"].get("likes") or 0) + (p["md"].get("similar_count") or 0))) for _, v in
                  sorted(per.items(), key=lambda kv: -len(kv[1]))]
        keep = []
        while len(keep) < config.TOPIC_MAX_COMMENTS and any(queues):
            for q in queues:
                if q and len(keep) < config.TOPIC_MAX_COMMENTS:
                    keep.append(q.pop(0))
        table["description"] += f". The answer is given {len(keep)} of the {len(every)} comments, spread across all members"
    cut = config.TOPIC_COMMENT_CHARS
    keep = [dict(p, text=p["text"] if len(p["text"]) <= cut else p["text"][:cut] + "…") for p in keep]
    keep.sort(key=lambda p: (p["md"].get("theme_key") or "", -(p["md"].get("likes") or 0)))
    return cards, keep, table


# ---------------------------------------------------------------- SQL tables (parameterised templates, whitelisted columns)
MEMBER_EXPR = {
    "party": "m.party", "prefecture": "m.prefecture", "gender": "m.gender", "tobacco_seat": "m.tobacco_seat", "member": "m.name_en",
    "comments_total": "m.comments_total", "tobacco_payments_yen": "m.tobacco_payments_yen", "terms": "m.terms", "age": "m.age",
    # tobacco-tie measures = the dashboard's own evidence items (point_type 'evidence'; the Diet-speech SUMMARY card is not an item,
    # the dashboard already has each Diet speech as its own item): industry-aligned items, tobacco-control items, their difference
    "industry_evidence": "(SELECT COUNT(*) FROM evidence e2 WHERE e2.member_id = m.member_id AND e2.point_type = 'evidence' "
                         "AND e2.tobacco_side = 'industry-aligned')",
    "control_evidence": "(SELECT COUNT(*) FROM evidence e2 WHERE e2.member_id = m.member_id AND e2.point_type = 'evidence' "
                        "AND e2.tobacco_side = 'tobacco-control')",
    "tie_score": "((SELECT COUNT(*) FROM evidence e2 WHERE e2.member_id = m.member_id AND e2.point_type = 'evidence' "
                 "AND e2.tobacco_side = 'industry-aligned') - (SELECT COUNT(*) FROM evidence e2 WHERE e2.member_id = m.member_id "
                 "AND e2.point_type = 'evidence' AND e2.tobacco_side = 'tobacco-control'))",
    "yahoo_lean": "m.yahoo_lean", **{f"{p}_{k}": f"m.{p}_{k}" for p in ("facebook", "instagram", "youtube", "x")
                                    for k in ("followers", "posts_2026")},
    "pct_critical": "m.pct_critical", "pct_supportive": "m.pct_supportive", "evidence_items": "m.tobacco_evidence_items",
    "followers_total": "(COALESCE(m.facebook_followers,0)+COALESCE(m.instagram_followers,0)+COALESCE(m.youtube_followers,0)+COALESCE(m.x_followers,0))",
    "posts_2026": "(COALESCE(m.facebook_posts_2026,0)+COALESCE(m.instagram_posts_2026,0)+COALESCE(m.youtube_posts_2026,0)+COALESCE(m.x_posts_2026,0))",
}
TARGETS = {
    "members": {"from": "members m", "group": {}, "order": {}, "sum": None,
                "list": ["m.name_en", "m.name_ja", "m.party", "COALESCE(m.constituency, m.pr_block) AS district", "m.tobacco_seat"]},
    "payments": {"from": "payments p JOIN members m USING(member_id)", "group": {"payer_side": "p.payer_side"},
                 "order": {"amount_yen": "p.amount_yen"}, "sum": "p.amount_yen", "sum_name": "total_yen",
                 "list": ["m.name_en", "m.party", "p.payer", "p.payer_side", "p.amount_yen", "p.date", "p.payment_kind", "p.source_url"]},
    "evidence": {"from": "evidence e JOIN members m USING(member_id)", "group": {"evidence_type": "e.evidence_type", "tobacco_side": "e.tobacco_side"},
                 "order": {}, "sum": None,
                 "list": ["m.name_en", "m.party", "e.point_type", "e.evidence_type", "e.tobacco_side", "e.strength", "e.date", "e.source_url"]},
    "themes": {"from": "themes t JOIN members m USING(member_id)", "group": {"sentiment": "t.sentiment", "platform": "t.platform"},
               "order": {"share": "t.share", "comments": "t.comments"}, "sum": "t.comments", "sum_name": "comments",
               "list": ["m.name_en", "m.party", "t.platform", "t.label", "t.stance", "ROUND(t.share*100) AS share_pct", "t.comments"]},
    "roles": {"from": "roles r JOIN members m USING(member_id)", "group": {"body": "r.body"}, "order": {}, "sum": None,
              "default_order": "r.rank ASC, r.former ASC, r.as_of DESC",
              "list": ["m.name_en", "m.party", "r.body", "r.role_en", "r.role_ja", "r.former", "r.as_of", "r.evidence_type",
                       "r.chroma_id AS _cid"]},
    "member_platforms": {"from": "member_platforms mp JOIN members m USING(member_id)", "group": {"platform": "mp.platform"},
                         "order": {"comments": "mp.platform_comments"}, "sum": "mp.platform_comments", "sum_name": "comments",
                         "list": ["m.name_en", "m.party", "mp.platform", "mp.platform_comments"]},
}


TOBACCO_ROLE_JA = C["tobacco"]["role_titles_local"]
TIE_STATS = {"tie_score", "industry_evidence", "control_evidence"}
MEMBER_STATS = {"comments_total", "tobacco_payments_yen", "terms", "age", "pct_critical", "pct_supportive", "evidence_items",
                "followers_total", "posts_2026"} | TIE_STATS | {f"{p}_{k}" for p in ("facebook", "instagram", "youtube", "x") for k in ("followers", "posts_2026")}
# member columns that are a per-member summary of another table: ranking that table by them means its own measure
# (None = by the row count, which grouped lists already use)
OWN_MEASURE = {("payments", "tobacco_payments_yen"): "amount_yen", ("themes", "comments_total"): "comments",
               ("evidence", "evidence_items"): None}


STANCE_PCT = {"pct_critical": "critical", "pct_supportive": "supportive"}
FEW_COMMENTS = 100   # as the dashboard cards: fewer comments on a platform -> "few comments", too few for a share ranking


def platform_stance_table(store, spec, f):
    """"Most critical" with a platform chosen: each member's share on THAT platform (the comment card's themes there), not the
    all-platform figure (an all-platform figure of 74% critical was given for a member who is 0% critical on Facebook). Members with fewer
    than FEW_COMMENTS comments on the platform are left out (a share of a handful of comments ranks nothing)."""
    col, stance = spec["order_by"], STANCE_PCT[spec["order_by"]]
    where, params, done = table_sql("stance_ranking", f, col)
    params = [stance] + params
    limit = max(1, min(int(spec.get("limit") or 50), 100))
    direction = "DESC" if spec.get("desc", True) else "ASC"
    base = (f"SELECT m.name_en, m.name_ja, m.party, t.platform, ROUND(SUM(CASE WHEN t.stance = ? THEN t.share ELSE 0 END) * 100, 1) "
            f"AS {col}, MAX(mp.platform_comments) AS platform_comments FROM themes t JOIN members m USING(member_id) "
            f"LEFT JOIN member_platforms mp ON mp.member_id = t.member_id AND mp.platform = t.platform "
            f"WHERE {' AND '.join(where)} GROUP BY t.member_id, t.platform HAVING platform_comments >= {FEW_COMMENTS}")
    every = store.q(base, params)
    rows = store.q(f"{base} ORDER BY {col} {direction}, platform_comments DESC LIMIT {limit}", params)
    desc = (f"list over comment-card themes, ordered by {col} on {', '.join(platforms_of(f))} only (share of that platform's "
            f"comments in {stance} themes; members with at least {FEW_COMMENTS} comments there)")
    used = filters_applied(f, done)
    desc += ("; filters: " + "; ".join(f"{k}={v}" for k, v in used.items())) if used else ""
    return {"target": "themes", "metric": "list", "columns": list(rows[0].keys()) if rows else [], "rows": rows, "description": desc,
            "totals": {"members": len({(r["name_en"]) for r in every})}, "shown": len(rows), "total_rows": len(every),
            "partial": len(rows) < len(every), "sql": base, "covers": {"platform": list(platforms_of(f))}, "ranked": True,
            "not_applied": unapplied(f, done)}


GROUP_TOTALS = {"followers_total", "posts_2026", "comments_total", "tobacco_payments_yen", "evidence_items"} | {f"{p}_{k}" for p in ("facebook", "instagram", "youtube", "x") for k in ("followers", "posts_2026")}


def orders_expr(name):
    return STAT_EXPR.get(name) or MEMBER_EXPR.get(name) or f"m.{name}"


def run_table(store, spec, f):
    spec = dict(spec or {})
    f = money_filters(store, f)
    if spec.get("metric") == "list" and spec.get("order_by") in STANCE_PCT and platforms_of(f):
        return platform_stance_table(store, spec, f)
    target = spec.get("target") if spec.get("target") in TARGETS else "members"
    metric = spec.get("metric") if spec.get("metric") in ("count", "list", "sum") else "count"
    target = table_target(store, target, f)   # make the table fit the question, whatever the router picked
    if target == "evidence" and spec.get("order_by") == "evidence_items" and metric == "list":
        spec["group_by"] = "member"   # ranking evidence means counting it per member
    if (target, spec.get("order_by")) in OWN_MEASURE:
        # the member column that sums up THIS table (payments -> tobacco_payments_yen): rank by the table's own measure and keep its
        # filters. Switching to the members table here lost them: "how many received money, list names and amounts" gave all 465
        spec["order_by"] = OWN_MEASURE[(target, spec["order_by"])]
    per_group = spec.get("group_by") in ("party", "prefecture") and spec.get("order_by") in GROUP_TOTALS
    if spec.get("order_by") in MEMBER_STATS and (target != "members" or spec.get("group_by")) and not per_group:
        target, metric = "members", "list"   # "most Instagram followers": rank the members table by that column
        spec["group_by"] = None
    t = TARGETS[target]
    if per_group:   # "which party has the most followers?": a total per party, not a list of members
        target, metric = "members", "list"
        t = {**TARGETS["members"], "sum": orders_expr(spec["order_by"]), "sum_name": spec["order_by"]}
    limit = max(1, int(spec.get("limit") or 50) if spec.get("whole") else min(int(spec.get("limit") or 50), 100))
    ranked_by = spec.get("order_by") if metric == "list" else None
    # every filter is applied there, and recorded. measure: what a sum or a ranking is computed from (a count ignores its order_by)
    where, params, done = table_sql(target, f, ranked_by, measure=spec.get("order_by") if metric in ("sum", "list") else None)
    period = period_of(f)
    dated = "date" in done and target in ("payments", "evidence")   # the rows themselves have dates
    with_stats, stats_params = evidence_stats(f)

    def q(sql, values=()):   # rankings count evidence under the same filters (the WITH clause), every query the same way
        return store.q(with_stats + sql, stats_params + list(values))
    if target == "roles" and store.roles_typed:
        where.append("r.body_type = 'tobacco'")   # officer roles in tobacco bodies; party roles answer "who is X" questions
    if target == "roles" and spec.get("role_titles"):   # "who has been vice-chair of the caucus": that role, as printed in Japanese
        ja = sorted({j for t in spec["role_titles"] for j in TOBACCO_ROLE_JA.get(t.lower(), [])})
        other = [t for t in spec["role_titles"] if t.lower() not in TOBACCO_ROLE_JA]   # never drop a title: match it in English
        comp = ["r.role_ja = ? OR r.role_ja LIKE ? OR r.role_ja LIKE ?"] * len(ja) + ["LOWER(r.role_en) = LOWER(?)"] * len(other)
        where.append(f"({' OR '.join(comp)})")
        params += [x for j in ja for x in (j, f"{j}・%", f"%・{j}")] + other
    if target == "roles" and spec.get("body"):   # "of the LDP tobacco caucus": that body only, not the Special Committee too
        where.append("r.body = ?")
        params.append(spec["body"])
    wsql = f" WHERE {' AND '.join(where)}" if where else ""
    groups = {**{k: MEMBER_EXPR[k] for k in ("party", "prefecture", "gender", "tobacco_seat", "member", "yahoo_lean")}, **t["group"]}
    orders = {**{k: v for k, v in MEMBER_EXPR.items() if k not in ("party", "prefecture", "gender", "tobacco_seat", "member", "yahoo_lean")}, **STAT_EXPR, **t["order"]}
    g = groups.get(spec.get("group_by"))
    o = orders.get(spec.get("order_by"))
    direction = "DESC" if spec.get("desc", True) else "ASC"

    undated = 0
    if dated:   # (the period is always the last condition)
        date_col = {"payments": "p.date", "evidence": "e.date"}[target]
        no_date = where[:-1] + [f"COALESCE({date_col}, '') = ''"]
        undated = q(f"SELECT COUNT(*) AS n FROM {t['from']} WHERE {' AND '.join(no_date)}", params[:-2])[0]["n"]
    sum_name = t.get("sum_name", "total")
    # exact totals with the same filters: the headline numbers the LLM must use (it never adds up rows itself)
    noun = {"members": "members", "payments": "payments", "evidence": "records", "themes": "themes", "roles": "roles"}.get(target, "rows")
    tot_cols = [f"COUNT(*) AS {noun}"] + (["COUNT(DISTINCT m.member_id) AS members"] if target != "members" else []) + \
               ([f"SUM({t['sum']}) AS {sum_name}"] if t["sum"] else [])
    totals = q(f"SELECT {', '.join(tot_cols)} FROM {t['from']}{wsql}", params)[0]

    desc_note = ""
    if g:   # grouped: always one aggregated row per group (count + members + sum), for lists too
        gb = spec["group_by"]
        cols = [f"{g} AS {gb}", "COUNT(*) AS n"] + (["COUNT(DISTINCT m.member_id) AS members"] if target != "members" and gb != "member" else []) + \
               ([f"SUM({t['sum']}) AS {sum_name}"] if t["sum"] else [])
        if gb == "prefecture":   # PR-list members have no prefecture: group them by their block, never as a blank group
            g = "COALESCE(m.prefecture, m.pr_block || ' PR block')"
            cols[0] = f"{g} AS {gb}"
        if gb in ("party", "prefecture"):   # the group's size, so "4 of 4 members" can be said: big prefectures win raw counts
            g2 = g.replace("m.", "m2.")
            cols.append(f"(SELECT COUNT(*) FROM members m2 WHERE {g2} = {g}) AS all_members")
        order = sum_name if t["sum"] and metric in ("sum", "list") else "n"
        sql = f"SELECT {', '.join(cols)} FROM {t['from']}{wsql} GROUP BY {g} ORDER BY {order} {direction} LIMIT {limit}"
        total_rows = q(f"SELECT COUNT(DISTINCT {g}) AS k FROM {t['from']}{wsql}", params)[0]["k"]
        rows = q(sql, params)
    elif metric == "list":
        cols = list(t["list"]) + ([f"{o} AS {spec['order_by']}"] if o and o not in t["list"] else [])
        if o and spec.get("order_by") not in TIE_STATS:
            # a ranking ranks only rows that have the value: SQLite sorts NULL first, so "who is the least criticised" listed members
            # whose comments were never analysed (19 Nov). The rows left out are counted and said; the tie measures have their own rule
            missing = q(f"SELECT COUNT(*) AS n FROM {t['from']}{wsql}{' AND' if wsql else ' WHERE'} {o} IS NULL", params)[0]["n"]
            if missing:
                where.append(f"{o} IS NOT NULL")
                wsql = f" WHERE {' AND '.join(where)}"
                totals = q(f"SELECT {', '.join(tot_cols)} FROM {t['from']}{wsql}", params)[0]
                desc_note = f" (only rows with a value for {spec['order_by']}: {missing} without one are left out)"
        if target == "members" and spec.get("order_by") in TIE_STATS:
            # rank only members whose tobacco status is known: "Not searched, nothing on file" is unknown, not "no ties"
            where.append("(m.tobacco_searched = 1 OR EXISTS (SELECT 1 FROM evidence e3 WHERE e3.member_id = m.member_id))")
            wsql = f" WHERE {' AND '.join(where)}"
            totals = q(f"SELECT {', '.join(tot_cols)} FROM {t['from']}{wsql}", params)[0]
            cols += [f"{STAT_EXPR[k]} AS {k}" for k in ("industry_evidence", "control_evidence") if k != spec["order_by"]]
            if spec["order_by"] == "tie_score":
                o = f"{o} {direction}, {STAT_EXPR['control_evidence']} {'ASC' if direction == 'DESC' else 'DESC'}"
                direction = ""
        if target == "members" and web_filter_on(f):
            cols.append("m.yahoo_lean AS web_search_lean")
        default = t.get("default_order") or "m.people_index ASC"
        if target == "roles":
            limit = 100   # the whole table is small; a partial list of officers would mislead
        sql = f"SELECT {', '.join(cols)} FROM {t['from']}{wsql} ORDER BY {(o + ' ' + direction) if o else default} LIMIT {limit}"
        if target == "members" and spec.get("order_by") in TIE_STATS:
            desc_note = " (members whose tobacco status is known: searched, or with evidence)"
        total_rows = totals[noun]
        rows = q(sql, params)
    else:   # count / sum without a group: the totals are the answer
        sql, rows, total_rows = f"SELECT {', '.join(tot_cols)} FROM {t['from']}{wsql}", [totals], 1
        if target == "members" and 0 < (totals.get("members") or 0) <= COUNT_LISTS_MAX:
            # a short count also says WHO ("33 LDP members with strong ties": which?), so the answer can name them and a
            # follow-up ("tell me more about those members") has the list to refer to; the totals line stays the count
            sql = f"SELECT {', '.join(t['list'])} FROM {t['from']}{wsql} ORDER BY {t.get('default_order') or 'm.people_index ASC'}"
            rows = q(sql, params)
            total_rows = len(rows)
        elif target in ("evidence", "payments") and 0 < (totals.get("members") or 0) <= COUNT_LISTS_MAX:
            # the same for counts over records ("how many members appear in the money tally": 45): the distinct members
            sql = (f"SELECT DISTINCT m.name_en, m.name_ja, m.party, COALESCE(m.constituency, m.pr_block) AS district "
                   f"FROM {t['from']}{wsql} ORDER BY m.people_index ASC")
            rows = q(sql, params)
            total_rows = len(rows)
    evidence_ids = [r.pop("_cid") for r in rows] if rows and "_cid" in rows[0] else []   # roles: their evidence, not shown
    columns = list(rows[0].keys()) if rows else []
    used = filters_applied(f, done)
    desc = (f"{'grouped by ' + spec['group_by'] if g else metric} over {target}"
            + (f", ordered by {spec.get('order_by')}" if o and metric == "list" and not g else "")
            + ("; filters: " + "; ".join(f"{k}={v}" for k, v in used.items()) if used else "; all members"))
    desc += desc_note
    # a region counts every member elected there, district and list seats (scope.who_sql); the dashboard's block map shows the list
    # seats only, so the answer says which it counted ("5 from Chugoku" vs the map's 3, 20 Nov)
    blocks = {r["pr_block"] for r in q("SELECT DISTINCT pr_block FROM members WHERE pr_block IS NOT NULL")}
    regions = [p for p in f.get("prefecture") or [] if p in blocks]
    if regions:
        desc += f"; {', '.join(regions)}: every member elected there, district and list seats"
    if period:
        desc += (f"; dated {period[0] or 'the start'} to {period[1] or 'the end'}" + (f" ({undated} records with no date left out)" if undated else "")
                 if "date" in done else "; covers all dates, not only the period asked about")
    return {"target": target, "metric": metric, "columns": columns, "rows": rows, "description": desc, "totals": totals,
            "shown": len(rows), "total_rows": total_rows, "partial": len(rows) < total_rows, "sql": with_stats + sql,
            "covers": {"platform": platforms_of(f) if "platform" in done and target == "member_platforms" else "all",
                       "period": period if "date" in done else "all"},
            "ranked": metric == "list" and not g and bool(o), "not_applied": unapplied(f, done),
            **({"evidence_ids": evidence_ids} if evidence_ids else {})}


# ---------------------------------------------------------------- member context (the only way SQL-only card types reach the LLM)
def reaction_line(r):
    """One platform's kinds of ALL selectable comments (comment_reactions), e.g. for the member record and the comment overview."""
    n = r["comments"] or 0
    tagged = n - (r.get("untagged") or 0)
    if not n or tagged < 0.9 * n:   # mostly unclassified: percentages would mislead
        return f"{n:,} {r['platform']} comments in the period (not yet classified)"
    pct = lambda k: round(100 * (r[k] or 0) / tagged)
    return (f"all {n:,} {r['platform']} comments in the period (automatic classification): {pct('specific')}% specific, "
            f"{pct('support')}% short support, {pct('criticism')}% short criticism, {pct('other')}% other")


def reactions_for(store, mid):
    return store.q("SELECT * FROM comment_reactions WHERE member_id=? ORDER BY comments DESC", (mid,)) if "comment_reactions" in store.tables else []


def member_context(store, mid, with_evidence=False, skip_overview=False, skip_evidence=(), f=None, short=False):
    """The member's record from SQL, built section by section: scope.RECORD_SECTIONS says which sections the question's filters (f) allow,
    and dated or per-platform sections are narrowed here. Leaves out what the context already holds: the comment overview (when the card
    overview line is there) and evidence items already sent as cards (skip_evidence = their Chroma ids). short: identity and tobacco
    summary only, for a list too long for full records."""
    f = f or {}
    allow = lambda section: record_allows(f, section)   # noqa: E731
    platforms = platforms_of(f)
    m = store.q("SELECT * FROM members WHERE member_id=?", (mid,))
    if not m:
        return None
    m = m[0]
    district = m.get("constituency") or (f"{m['pr_block']} block (proportional list)" if m.get("pr_block") else "")
    lines = [f"Member record: {m['name_en']} ({m['name_ja']}) · {m['party']} · {district} · prefecture {m.get('prefecture') or '—'}",
             f"Profile: age {m.get('age')}, {m.get('gender') or ''}, {m.get('career_status') or ''}; elected {m.get('terms')} times "
             f"({m.get('election_history') or ''}); education: {m.get('education') or '—'}",
             f"Background: {m.get('background') or '—'}",
             f"Government posts: {m.get('government_posts') or '—'}; past posts: {m.get('past_posts') or '—'}",
             f"Committees: {m.get('committees') or '—'}",
             *(["Party posts: " + "; ".join(f"{r['role_en']} ({r['role_ja'] or ''}, {r['body_name']}"
                                           + (", former" if r["former"] == 1 else ", current" if r["former"] == 0 else
                                              ", per the official bio: held, current or past") + ")"
                                           for r in store.q("SELECT * FROM roles WHERE member_id = ? AND body_type IN "
                                                            "('party', 'local assembly or government')", (mid,)))]
               if store.roles_typed else [])]
    if allow("tobacco_summary"):
        lines.append(f"Tobacco seat (dashboard category): {m.get('tobacco_seat')}; LDP tobacco caucus: {m.get('tobacco_caucus_current') or 'not listed'}; "
                     f"tobacco evidence items: {m.get('tobacco_evidence_items')}; tobacco payments: {m.get('tobacco_payments')} "
                     f"(¥{m.get('tobacco_payments_yen') or 0:,})")
    if short:
        return {"kind": "member", "id": mid, "text": "\n".join(lines),
                "md": {"member_id": mid, "name_en": m["name_en"], "name_ja": m["name_ja"], "yahoo": False, "evidence_ids": []}}
    if allow("followers"):
        fol = [f"{p} {m.get(p.lower() + '_followers') or 0:,} followers / {m.get(p.lower() + '_posts_2026') or 0} posts in 2026"
               for p in ("Facebook", "Instagram", "YouTube", "X") if m.get(p.lower() + "_url") and (not platforms or p in platforms)]
        if fol:
            lines.append("Social media: " + "; ".join(fol))
    for p in read_payments(store, f, mid):
        lines.append(f"Payment: ¥{p['amount_yen']:,} on {p['date']} from {p['payer']} ({p['payer_side']}), {p['payment_kind']}; "
                     f"{p['report']} p.{p['report_page']}")
    if m.get("comments_overview_text") and skip_overview:
        pass   # the comment card overview line is already in the context
    elif m.get("comments_overview_text"):
        if allow("comment_overview"):
            lines.append("Comment analysis overview: " + m["comments_overview_text"].split("|", 2)[-1].strip())
        if allow("comment_counts"):
            for r in platform_rows(f, store.q("SELECT platform, platform_comments FROM member_platforms WHERE member_id=?", (mid,))):
                lines.append(f"  {r['platform']}: {r['platform_comments']} comments analysed")
        if allow("mood"):
            for r in platform_rows(f, reactions_for(store, mid)):
                lines.append("  Overall mood, " + reaction_line(r))
    elif not m.get("analysis_id"):
        lines.append("Comment analysis: this member's comments were not analysed (only " + str(INST["analysed_members"]) + " members were).")
    evidence_ids = []
    if with_evidence:
        rows = [e for e in read_evidence(store, f, [mid], by="date") if e["chroma_id"] not in skip_evidence]
        for e in rows[:EVIDENCE_LINES]:
            evidence_ids.append(e["chroma_id"])
            lines.append(f"Tobacco {e['point_type']}: {e['evidence_type']} · {e['tobacco_side']} · {e['strength'] or ''} · {e['date'] or ''}")
        if len(rows) > EVIDENCE_LINES:
            lines.append(f"(Evidence: {EVIDENCE_LINES} of {len(rows)} shown, the most recent; there is more than this record lists.)")
    web = bool(m.get("yahoo_summary")) and allow("web_search")
    if web:
        lines.append(f"Automated web-search profile ({WEB['name']}): CONTEXT ONLY, NOT EVIDENCE; never state it as the member's position. "
                     f"Lean: {m.get('yahoo_lean')}. " + m["yahoo_summary"].split("|", 2)[-1].strip())
    return {"kind": "member", "id": mid, "text": "\n".join(lines),
            "md": {"member_id": mid, "name_en": m["name_en"], "name_ja": m["name_ja"], "yahoo": web, "evidence_ids": evidence_ids}}


# a table that lists members gets those members' own evidence when the router says the user wants what lies behind the list
# (explain_listed_members = true), or did not say (null) and the list is short; never when the user only wants the number / names
EXPLAIN_DEFAULT_MAX = 50   # not asked for (null): a list up to this long still brings its evidence, or "how many …" has only a number to write about
EXPLAIN_ITEMS = 70         # every listed member, with 1–3 items each, so the evidence sent stays about the same size (33 members: 2 each)
COUNT_LISTS_MAX = 50       # a count of members up to this size also lists them (run_table)
EVIDENCE_LINES = 12        # evidence lines in one member record; the record says when there are more
NAMED_MAX = 10             # named members up to this many get full records and their own share of the search; more (a long list on screen) get a short record each, so nobody is left out


def wants_listed_evidence(route, table, f):
    """Should the members a table lists bring their own tobacco evidence? Decided from the router's fields, not the wording."""
    if not record_allows(f, "evidence_lines"):
        return False   # e.g. a platform or stance: public evidence can't satisfy it
    names = {r.get("name_en") or r.get("member") for r in (table or {}).get("rows") or []} - {None}
    if not names or route.get("explain_listed_members") is False:
        return False
    t = route.get("table") or {}
    tobacco_table = route.get("about_tobacco") or t.get("order_by") in TOBACCO_ORDER or t.get("target") in ("evidence", "payments") \
        or tobacco_filter_on(f)
    if not tobacco_table:
        return False   # the only per-member evidence is tobacco evidence: nothing to add to e.g. a followers ranking
    return route.get("explain_listed_members") is True or len(names) <= EXPLAIN_DEFAULT_MAX


def table_member_evidence(store, table, f=None):
    """The tobacco evidence of the members a table lists (strongest and most recent first), as citable cards from SQL.
    Every listed member, the items shared out (it gave 10 of 33 and said the rest had no evidence included).
    f: the question's filters (period)."""
    names = []
    for r in table.get("rows") or []:
        n = r.get("name_en") or r.get("member")
        if n and n not in names:
            names.append(n)
    per_member = max(1, min(3, EXPLAIN_ITEMS // max(1, len(names))))
    by_name = {}
    for m in store.members:
        by_name.setdefault(m["name_en"], m)
    out = []
    for n in names:
        m = by_name.get(n)
        if not m:
            continue
        out += [evidence_card(m, e) for e in read_evidence(store, f or {}, [m["member_id"]])[:per_member]]
    return out


def evidence_card(m, e):
    """One evidence row (from read_evidence) as a citable card: the one shape every path that attaches evidence uses."""
    return {"kind": "card", "id": e["chroma_id"], "text": e["description"], "distance": None,
            "md": {"member_id": m["member_id"], "name_en": m["name_en"], "name_ja": m["name_ja"], "source": "public_record",
                   "point_type": e["point_type"], "evidence_type": e["evidence_type"], "tobacco_side": e["tobacco_side"],
                   "strength": e["strength"], "date": e["date"], "source_url": e["source_url"], "category": e["point_type"]}}


def attach_member_records(store, res, used, qt, sql_only_q, cards, comments, question_scope=None):
    """Member records (SQL), only with "Member facts": the named members, or (none named, text-led questions) the members the
    search found most. Built last, so they leave out what the context already holds (overview line, evidence sent as cards)."""
    scope = res.pop("member_scope", None)
    if "facts" not in used:
        return
    if not scope and not sql_only_q:
        scope = list(dict.fromkeys(p["md"].get("member_id") for p in cards + comments if p["md"].get("member_id")))[:3]
    f = question_scope.f if question_scope else {}
    held = cards + res["passages"]
    sent = {p["id"] for p in held}
    overview_for = {p["md"].get("member_id") for p in held if p["md"].get("point_type") == "overview"}
    res["members"] = [c for c in (member_context(store, mid, with_evidence=qt in ("member_facts", "tobacco_position"),
                                                 skip_overview=mid in overview_for, skip_evidence=sent, f=f,
                                                 short=len(scope) > NAMED_MAX) for mid in scope or []) if c]


def theme_rows(store, theme_keys):
    keys = [k for k in dict.fromkeys(theme_keys) if k]
    if not keys:
        return {}
    rows = store.q(f"SELECT t.*, mp.platform_comments FROM themes t LEFT JOIN member_platforms mp "
                   f"ON mp.member_id = t.member_id AND mp.platform = t.platform WHERE t.theme_key IN ({','.join('?' * len(keys))})", keys)
    return {r["theme_key"]: r for r in rows}


# ---------------------------------------------------------------- main entry
def tag(items, via):
    """Which strategy collected an item: reported by the gate if the item turns out to be outside the scope."""
    for p in items:
        p.setdefault("via", via)
    return items


class Ctx:
    """One question being answered: the store, the router's route, the scope, the result being built."""

    def __init__(self, store, route, scope, res):
        self.store, self.route, self.scope, self.res = store, route, scope, res
        self.qt = route["query_type"]
        self.text_sources = [s for s in scope.sources if s in TEXT_SOURCES]

    @property
    def f(self):
        return self.scope.f

    @property
    def ids(self):
        return self.scope.ids

    @property
    def named(self):
        """The named members who are inside the rest of the scope too (a ticked "strong ties" can exclude some of a listed group)."""
        return [m for m in self.f["member_ids"] if self.ids is None or m in self.ids]


# ---------------------------------------------------------------- facts strategies (SQL tables, groups): the first that fits
# ---------------------------------------------------------------- change over time (18 Nov): two periods side by side, all numbers here
# "Has sentiment changed since the start?" got stories from a few dated comments: a text search returns passages, and the answer model
# may not count (prompts.py). As for every count, the numbers come from SQL into [T], the change itself included; the model reads them.
PERIODS = INST["dashboard_periods"]   # the dashboard's before/after-election page: posts and reactions exist for these two only
CHANGE_MIN = 30      # comments a member needs in EACH period for their shares to be listed (fewer: counted in the totals only)
CHANGE_ROWS = 20
CHANGE_STANCES = ("critical", "supportive", "mixed", "neutral")
ACTIVITY_PLATFORMS = ("facebook", "instagram", "youtube", "x")


def _shift(day, n):
    return (datetime.date.fromisoformat(day) + datetime.timedelta(days=n)).isoformat()


def _days(period):
    return (datetime.date.fromisoformat(period[1]) - datetime.date.fromisoformat(period[0])).days + 1


def _pct(part, whole):
    return round(100 * part / whole, 1) if whole else None


def _per_week(n, period):
    v = n * 7 / _days(period)
    return round(v) if v >= 100 else round(v, 1)


def change_periods(store, spec, f):
    """(A, B, dashboard, note): the two periods as (from, to). The question's own when it names them (a period filter alone is the
    later one, compared with everything before it); else the dashboard's two. Clamped to the comments' first and last day."""
    first, last = (lambda r: (r["a"], r["b"]))(store.q("SELECT MIN(day) AS a, MAX(day) AS b FROM comment_days WHERE day <> ''")[0])
    dash = (tuple(PERIODS["before_election"]), tuple(PERIODS["last_3_months"]))
    lo, hi = period_of(f) or (None, None)
    a_from, a_to = spec.get("a_from"), spec.get("a_to")
    b_from, b_to = spec.get("b_from") or lo, spec.get("b_to") or hi
    if not any((a_from, a_to, b_from, b_to)):
        return dash[0], dash[1], True, ""
    try:
        b = (b_from or (_shift(a_to, 1) if a_to else dash[1][0]), min(b_to or last, last))
        a = (max(a_from or first, first), a_to or _shift(b[0], -1))
        if a[0] <= a[1] < b[0] <= b[1]:
            return a, b, False, ""
    except (TypeError, ValueError):
        pass
    return dash[0], dash[1], True, "the periods asked for could not be read, so the dashboard's two are used"


def change_table(store, spec, f):
    """[T] for "how has X changed": per period the share of the analysed comments in themes of each stance (the dashboard's measure)
    and/or the comments per week, and the dashboard's posts and reactions; the change in points / per week, computed here."""
    spec = spec or {}
    measures = [m for m in (spec.get("measures") or []) if m in ("sentiment", "comments", "activity")] or ["sentiment", "activity"]
    a, b, dashboard, note = change_periods(store, spec, f)
    names = {tuple(PERIODS["before_election"]): "before the election (the campaign)", tuple(PERIODS["last_3_months"]): "the last 3 months"}
    label = lambda p: (f"{names[tuple(p)]}: " if tuple(p) in names else "") + f"{p[0]} to {p[1]} ({_days(p)} days)"   # noqa: E731
    where, params, done = table_sql("change", f)
    members, totals, notes = {}, {"period_a": label(a), "period_b": label(b)}, []
    named = [m for m in (f.get("member_ids") or []) if m in store.by_id]
    if {"sentiment", "comments"} & set(measures):
        sel, sp = [], []
        for p, (lo, hi) in (("a", a), ("b", b)):
            sel.append(f"SUM(CASE WHEN cd.day BETWEEN ? AND ? THEN cd.comments ELSE 0 END) AS {p}_n")
            sp += [lo, hi]
            for s in CHANGE_STANCES:
                sel.append(f"SUM(CASE WHEN cd.day BETWEEN ? AND ? AND cd.stance = ? THEN cd.comments ELSE 0 END) AS {p}_{s}")
                sp += [lo, hi, s]
        sql = (f"SELECT m.member_id, m.name_en, m.party, {', '.join(sel)} FROM comment_days cd JOIN members m USING(member_id)"
               f"{' WHERE ' + ' AND '.join(where) if where else ''} GROUP BY m.member_id")
        got = [r for r in store.q(sql, sp + params) if r["a_n"] or r["b_n"]]
        an, bn = sum(r["a_n"] for r in got), sum(r["b_n"] for r in got)
        totals.update({"members_with_comments": len(got), "comments_a": an, "comments_b": bn,
                       "comments_per_week_a": _per_week(an, a), "comments_per_week_b": _per_week(bn, b)})
        if "sentiment" in measures:
            for s in CHANGE_STANCES:
                pa, pb = _pct(sum(r[f"a_{s}"] for r in got), an), _pct(sum(r[f"b_{s}"] for r in got), bn)
                totals.update({f"{s}_pct_a": pa, f"{s}_pct_b": pb,
                               f"{s}_change_pts": round(pb - pa, 1) if pa is not None and pb is not None else None})
        for r in got:
            enough = r["a_n"] >= CHANGE_MIN and r["b_n"] >= CHANGE_MIN
            row = members.setdefault(r["member_id"], {"name_en": r["name_en"], "party": r["party"]})
            row.update({"comments_a": r["a_n"], "comments_b": r["b_n"], "_enough": enough,
                        "comments_per_week_a": _per_week(r["a_n"], a), "comments_per_week_b": _per_week(r["b_n"], b)})
            if "sentiment" in measures:
                for s in ("critical", "supportive"):
                    pa, pb = (_pct(r[f"a_{s}"], r["a_n"]), _pct(r[f"b_{s}"], r["b_n"])) if enough else (None, None)
                    row.update({f"{s}_pct_a": pa, f"{s}_pct_b": pb, f"{s}_change_pts": round(pb - pa, 1) if enough else None})
        if "sentiment" in measures and 0 < len(named) <= NAMED_MAX:
            # one or a few members: the themes that grew or shrank most, as a share of their comments in each period
            tsql = (f"SELECT cd.theme_key, cd.member_id, t.label, t.platform, t.stance, m.name_en, "
                    f"SUM(CASE WHEN cd.day BETWEEN ? AND ? THEN cd.comments ELSE 0 END) AS a_n, "
                    f"SUM(CASE WHEN cd.day BETWEEN ? AND ? THEN cd.comments ELSE 0 END) AS b_n "
                    f"FROM comment_days cd JOIN members m USING(member_id) JOIN themes t ON t.theme_key = cd.theme_key"
                    f"{' WHERE ' + ' AND '.join(where) if where else ''} GROUP BY cd.theme_key")
            # each theme as a share of ITS member's comments in each period: the group's total, labelled with one member's name, made
            # a theme look smaller than it is on that member's posts (19 Nov)
            own = {mid: (r.get("comments_a") or 0, r.get("comments_b") or 0) for mid, r in members.items()}
            moved = [{**t, "pa": _pct(t["a_n"], own[t["member_id"]][0]), "pb": _pct(t["b_n"], own[t["member_id"]][1])}
                     for t in store.q(tsql, [*a, *b] + params)
                     if t["member_id"] in own and all(own[t["member_id"]]) and t["a_n"] + t["b_n"] >= 10]
            moved.sort(key=lambda t: t["pb"] - t["pa"])
            for t in moved[-5:][::-1] + moved[:5]:
                if round(t["pb"] - t["pa"], 1):
                    notes.append(f"- {t['name_en']} · {t['platform']} · \"{t['label']}\" ({t['stance']}): {t['pa']}% of the comments in "
                                 f"period A, {t['pb']}% in period B ({round(t['pb'] - t['pa'], 1):+} points)")
    if "activity" in measures:
        plats = [p.lower() for p in platforms_of(f)] or list(ACTIVITY_PLATFORMS)
        mw, mp, md = table_sql("members", f)
        expr = lambda kind, per: " + ".join(f"COALESCE(m.{p}_{kind}_{per}, 0)" for p in plats)   # noqa: E731
        got = [r for r in store.q(f"SELECT m.member_id, m.name_en, m.party, {expr('posts', 'pre_election')} AS posts_a, "
                                  f"{expr('reactions', 'pre_election')} AS reactions_a, {expr('posts', 'last_3_months')} AS posts_b, "
                                  f"{expr('reactions', 'last_3_months')} AS reactions_b FROM members m"
                                  f"{' WHERE ' + ' AND '.join(mw) if mw else ''}", mp)
               if r["posts_a"] or r["posts_b"]]
        done |= md | ({"platform"} if platforms_of(f) else set())
        pa_, pb_ = PERIODS["before_election"], PERIODS["last_3_months"]
        sums = {k: sum(r[k] for r in got) for k in ("posts_a", "posts_b", "reactions_a", "reactions_b")}
        totals.update({"activity_periods": f"{label(pa_)} and {label(pb_)} (the dashboard's before/after page)",
                       "members_with_posts": len(got), **sums,
                       "posts_per_week_a": _per_week(sums["posts_a"], pa_), "posts_per_week_b": _per_week(sums["posts_b"], pb_),
                       "reactions_per_week_a": _per_week(sums["reactions_a"], pa_),
                       "reactions_per_week_b": _per_week(sums["reactions_b"], pb_)})
        for r in got:
            members.setdefault(r["member_id"], {"name_en": r["name_en"], "party": r["party"]}).update(
                {k: r[k] for k in ("posts_a", "posts_b", "reactions_a", "reactions_b")})
        if not dashboard:
            note += ("; " if note else "") + "posts and reactions exist only for the dashboard's two periods, so those are used for them"
    # rows: the named members (a few), else the members whose shares moved most (enough comments in both periods), else by activity.
    # direction (router): "grew most" ranks by the rise, "fell most" by the fall, else by the size of the change; the first row is
    # the largest either way ("whose support grew most?" ranked falls with rises and the answer couldn't name the top, 19 Nov)
    direction = spec.get("direction") if spec.get("direction") in ("up", "down") else None
    verb = {"up": "rose most", "down": "fell most"}.get(direction or "", "changed most")

    def ranked(pool, change):
        key = {"up": lambda r: -change(r), "down": lambda r: change(r)}.get(direction or "", lambda r: -abs(change(r)))
        return sorted(pool, key=key)
    if 0 < len(named) <= NAMED_MAX:
        pick, rule = [members[m] for m in named if m in members], "the members asked about"
    elif "sentiment" in measures:
        # ranked by the stance the question asks about ("whose support grew most?" was ranked by criticism, 19 Nov); criticism if none
        asked = [s for s in asked_stances(f) if s in ("critical", "supportive")]
        worded = spec.get("stance") if spec.get("stance") in ("critical", "supportive") else None   # (router: from the question's words)
        stance = asked[0] if len(asked) == 1 else worded or "critical"
        pick = ranked([r for r in members.values() if r.get("_enough")], lambda r: r.get(f"{stance}_change_pts") or 0)
        rule = f"the members whose {stance} share {verb} (at least {CHANGE_MIN} comments in each period; the first row is the largest)"
    elif "comments" in measures:
        pick = ranked([r for r in members.values() if "comments_a" in r], lambda r: r["comments_per_week_b"] - r["comments_per_week_a"])
        rule = f"the members whose comments per week {verb} (the first row is the largest)"
    else:
        pick = ranked(list(members.values()), lambda r: _per_week(r.get("reactions_b", 0), PERIODS["last_3_months"])
                      - _per_week(r.get("reactions_a", 0), PERIODS["before_election"]))
        rule = f"the members whose reactions per week {verb} (the first row is the largest)"
    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in pick[:CHANGE_ROWS]]
    columns = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{c: r.get(c) for c in columns} for r in rows]
    desc = (f"change over time: period A {label(a)}, period B {label(b)}"
            + (" (the dashboard's before/after-election periods)" if dashboard else "")
            + f"; {', '.join(measures)}. Shares are of the analysed comments, in themes of that stance (the dashboard's measure); "
            f"*_change_pts = B minus A in percentage points; the periods differ in length, so compare volumes per week. Rows: {rule}"
            + (f". Note: {note}" if note else ""))
    used = filters_applied(f, done)
    desc += ("; filters: " + "; ".join(f"{k}={v}" for k, v in used.items())) if used else ""
    return {"target": "change", "metric": "list", "columns": columns, "rows": rows, "description": desc, "totals": totals,
            "shown": len(rows), "total_rows": len(pick), "partial": len(rows) < len(pick), "sql": "comment_days / members",
            "covers": {"platform": list(platforms_of(f))}, "ranked": False, "not_applied": unapplied(f, done), "notes": notes}


def _facts_change(ctx):
    ctx.res["table"] = change_table(ctx.store, ctx.route.get("change"), ctx.f)
    if ctx.route.get("topic_keywords"):
        # the change is measured over ALL these members' comments: there is no count of one topic's comments by day, so "has
        # criticism over the slush fund grown?" is answered for everything, and must say so first (19 Nov)
        ctx.res["table"]["description"] += (f". LIMIT: this compares ALL their analysed comments, not only those about "
                                            f"{', '.join(ctx.route['topic_keywords'][:3])}: the data has no count of one topic's comments over time")


def _facts_table(ctx):
    res, store = ctx.res, ctx.store
    res["table"] = run_table(store, ctx.route.get("table"), ctx.f)
    if res["table"]["target"] == "roles":
        # each listed role's own evidence item (the proof, with its link), for the source table
        ids = list(dict.fromkeys(i for i in res["table"].pop("evidence_ids", []) if i))
        got = store.cols[CARDS].get(ids=ids, include=["documents", "metadatas"]) if ids else {"ids": []}
        res["passages"] = tag(keep_items(ctx.f, [{"kind": "card", "id": i, "text": d, "md": m or {}, "distance": None}
                                                for i, d, m in zip(got["ids"], got.get("documents") or [], got.get("metadatas") or [])]), "roles evidence")
    elif wants_listed_evidence(ctx.route, res["table"], ctx.f):
        # "top 10 … and give the evidence": the evidence of exactly the members the table lists
        res["passages"] = tag(table_member_evidence(store, res["table"], f=ctx.f),
                              "listed members' evidence")


def _facts_described_group(ctx):
    # a GROUP described, and what lies behind it asked for ("what else do we know about their tobacco ties?" after "who attended
    # caucus meetings"): who is in the group by SQL, then each member's own evidence; everything else stays inside the group
    res, store = ctx.res, ctx.store
    res["table"] = run_table(store, {"target": table_target(store, "members", ctx.f), "metric": "count"}, ctx.f)
    res["passages"] = tag(table_member_evidence(store, res["table"], f=ctx.f), "group evidence")
    by_name = {m["name_en"]: m["member_id"] for m in store.members}
    group = [by_name[r["name_en"]] for r in res["table"]["rows"] if r.get("name_en") in by_name]
    if group:
        ctx.scope = ctx.scope.narrow(store, "member_ids", group)


def _facts_named_group(ctx):
    # a group NAMED (from the list on screen: "tell me more about those members" after a count of 33): the list and their evidence
    res = ctx.res
    res["table"] = run_table(ctx.store, {"target": "members", "metric": "list", "limit": len(ctx.f["member_ids"]), "whole": True}, ctx.f)   # the group AND the other filters
    res["passages"] = tag(table_member_evidence(ctx.store, res["table"], f=ctx.f), "group evidence")


def _describes_group(f):
    return describes_group(f)


FACTS = [
    (lambda c: c.qt == "change_over_time", _facts_change),
    (lambda c: c.qt == "count_rank" or c.route.get("sql_mode") == "table", _facts_table),
    (lambda c: c.qt == "tobacco_position" and not c.f["member_ids"] and c.route.get("explain_listed_members") is True
     and _describes_group(c.f), _facts_described_group),
    (lambda c: c.qt in ("overview", "tobacco_position") and len(c.f["member_ids"]) > 3
     and (c.route.get("about_tobacco") or c.route.get("explain_listed_members") is True), _facts_named_group),
]


# ---------------------------------------------------------------- text strategies (Chroma / topic search): the first that fits
def _is_topic(c):
    # members' own words (router own_words) are their tobacco records: the topic search then reads those alone (19 Nov)
    texts = {"comments", "comment_cards"} | ({"tobacco"} if c.route.get("own_words") else set())
    return bool(c.route.get("topic_keywords")) and c.qt in TOPIC_TYPES and bool(texts & set(c.text_sources))


async def _text_topic(c, emb):
    # a question with a topic: everything on it, with exact counts (no top-k, no per-theme / per-member caps)
    cards, comments, table = await topic_overview(c.store, emb, c.f, c.ids, c.text_sources, c.route["topic_keywords"],
                                                  c.route.get("standalone_question") or "", own_words=bool(c.route.get("own_words")))
    if table.get("relevance"):
        c.res["timings"]["relevance"] = table["relevance"]["ms"]
    if table.get("not_checked"):
        c.res["not_checked"] = True
    c.res["stakeholders"] = table.pop("stakeholders")
    c.res["overview"] = True
    if c.route.get("own_words") and not c.route.get("about_tobacco") and "description" in table:   # (none when the check didn't finish)
        table["description"] += (". LIMIT: members' own words in this data are their tobacco records (Diet speeches, news, surveys, "
                                 "caucus records), so this topic appears in them only where it touches tobacco")
    if c.res["table"] is None and (comments or cards):
        c.res["table"] = table
    c.res["member_scope"] = c.named
    return cards, comments


def _spread(c, k_cards=config.TOP_K_CARDS, k_comments=config.TOP_K_COMMENTS, unnamed=3):
    """(cards, comments, per member) of a search: no named members = a spread over everyone; up to 3 = all the results may be theirs;
    more = every named member gets a share (bounded: _finish tells the answer model who the material doesn't reach)."""
    n = len(c.f["member_ids"])
    if not n:
        return k_cards, k_comments, unnamed
    if n <= 3:
        return k_cards, k_comments, None
    per = max(1, min(3, 150 // n))
    return max(k_cards, min(150, per * n)), (max(k_comments, min(150, per * n)) if k_comments else 0), per


def _examples_each(store, emb, f, named, max_themes=6, per_theme=2):
    """per_theme_examples for each named member, so one member's big themes can't take every place."""
    named = [m for m in named if store.by_id[m].get("analysis_id")] or named   # members with no analysed comments take no share
    if len(named) == 1:
        return per_theme_examples(store, emb, f, named, max_themes, per_theme)
    return [p for mid in named for p in per_theme_examples(store, emb, f, [mid], max(2, max_themes // len(named)), per_theme)]


async def _text_tobacco(c, emb):
    k_cards, k_comments, per = _spread(c, k_comments=0 if "comments" not in c.text_sources else 4)
    cards, comments = search(c.store, emb, c.f, c.ids, c.text_sources, k_cards, k_comments, per_member=per)
    if c.named and len(c.named) <= NAMED_MAX and "tobacco" in c.text_sources:
        # a named member's position rests on ALL their evidence (under the question's filters), not the closest few the search
        # returned: it gave 6 of Yasushi Kaneko's 11 items. The search still adds what commenters say about it.
        every = [evidence_card(c.store.by_id[mid], e) for mid in c.named for e in read_evidence(c.store, c.f, [mid])]
        sent = {p["id"] for p in every}
        cards = every + [p for p in cards if p["id"] not in sent]
    order = {"strong": 0, "some": 1}
    cards.sort(key=lambda p: order.get(p["md"].get("strength"), 2))
    return cards, comments


async def _text_sql_only(c, emb):
    # the [T] table / member record answers it; a few passages add context, but only ones that really match the question
    cards, comments = search(c.store, emb, c.f, c.ids, c.text_sources, 6, 4, per_member=None if c.f["member_ids"] else 2)
    near = lambda p: p.get("distance") is None or p["distance"] <= config.EXTRA_MAX_DISTANCE   # noqa: E731
    cards, comments = [p for p in cards if near(p)], [p for p in comments if near(p)]
    if c.res["passages"] or c.res.get("table"):
        # a table answers it (and its members may bring their own evidence): wording extras are not what the answer rests on
        # and would be listed as its sources ("which prefecture is most pro-tobacco" listed unrelated YouTube comments)
        cards, comments = [], []
    return cards, comments


async def _text_opinion(c, emb):
    k_cards, k_comments, per = _spread(c)
    cards, comments = search(c.store, emb, c.f, c.ids, c.text_sources, k_cards, k_comments, per_member=per)
    if c.named and len(c.named) <= NAMED_MAX:
        # a named member: their whole (relevant part of the) comment card, in the card's order, not the closest few points
        if "comment_cards" in c.text_sources:
            cards = [p for mid in c.named for p in member_card(c.store, mid, c.f)] or cards
        if "comments" in c.text_sources:
            comments = _examples_each(c.store, emb, c.f, c.named)
    return cards, comments


async def _text_examples(c, emb):
    if 2 <= len(c.named) <= NAMED_MAX:
        cards, comments = [], []
        for mid in c.named:
            sub = c.scope.narrow(c.store, "member_ids", [mid])
            c1, c2 = search(c.store, emb, sub.f, sub.ids, c.text_sources, 1, max(1, 12 // len(c.named)), per_theme=3)
            cards += c1
            comments += c2
    else:
        cards, comments = search(c.store, emb, c.f, c.ids, c.text_sources, 3, 12, per_theme=3)
    comments.sort(key=lambda p: (p["md"].get("theme_key") or "", -(p["md"].get("likes") or 0)))
    return cards, comments


def top_themes(store, mid, f, k):
    """A member's comment-card overview + the cards of their k biggest comment themes by share (the dashboard's themes table, across
    platforms, under the filters). Some themes have no card of their own (folded in the card build: Yuichiro Tamaki's biggest critical
    theme), so their example comments (per_theme_examples, by share) carry them."""
    where, params = theme_where(f, [mid])
    ids = [r["card_id"] for r in store.q(f"SELECT card_id FROM themes WHERE {' AND '.join(where)} AND card_id IS NOT NULL AND card_id != '' "
                                         f"ORDER BY share DESC LIMIT {int(k)}", params)]
    got = store.cols[CARDS].get(ids=ids, include=["documents", "metadatas"]) if ids else {"ids": []}
    by_id = {i: {"kind": "card", "id": i, "text": d, "md": md or {}, "distance": None}
             for i, d, md in zip(got["ids"], got.get("documents") or [], got.get("metadatas") or [])}
    return [p for p in member_card(store, mid, f) if p["md"].get("point_type") == "overview"] + [by_id[i] for i in ids if i in by_id]


async def _text_compare(c, emb):
    named, parties = c.f["member_ids"], c.f["party"]
    ents = [("member_ids", [m]) for m in named] if 2 <= len(named) <= NAMED_MAX else [("party", [p]) for p in parties] if len(parties) >= 2 else []
    if not ents:
        return search(c.store, emb, c.f, c.ids, c.text_sources, config.TOP_K_CARDS, 8, per_member=3)
    cards, comments = [], []
    share = max(3, config.TOP_K_CARDS // len(ents))
    # no topic to search for, only the members ("Compare that with Y" is "Compare that with" once the names are taken out): each
    # member's side is what their comment card leads with, not whatever lies closest to an empty question
    no_topic = not c.route.get("topic_keywords") and not c.route.get("about_tobacco")
    for key, val in ents:   # one search per side, so one side can't take all the results; each inside the scope
        sub = c.scope.narrow(c.store, key, val)
        if sub.ids == []:   # this side has no member inside the scope (e.g. no Ishin member with strong ties): nothing to show
            continue
        if key == "member_ids" and no_topic and {"comment_cards", "comments"} & set(c.text_sources):
            if "comment_cards" in c.text_sources:
                cards += top_themes(c.store, val[0], sub.f, share)
            if "comments" in c.text_sources:
                comments += per_theme_examples(c.store, emb, sub.f, val, max_themes=share, per_theme=1, by="share")
            continue
        c1, c2 = search(c.store, emb, sub.f, sub.ids, c.text_sources, share, share // 2 if "comments" in c.text_sources else 0,
                        per_member=None if key == "member_ids" else 2)
        cards += c1
        comments += c2
    return cards, comments


async def _text_member_overview(c, emb):
    if len(c.named) > NAMED_MAX:   # a long list: a share of the search each (they also get a short record)
        k_cards, k_comments, per = _spread(c)
        return search(c.store, emb, c.f, c.ids, c.text_sources, k_cards, k_comments, per_member=per)
    branches = [BRANCH_OF_SOURCE[s] for s in ("tobacco", "comment_cards") if s in c.text_sources]
    pts = [pt for b, pts in (("public_record", ("evidence", "diet")), ("commenters", ("praised", "criticised", "posts_about", "theme")))
           if b in branches for pt in pts]
    cards = []
    for mid in c.named:   # each named member's own points: the closest few overall could all be one member's
        for pt in pts:
            cards += keep_items(c.f, _query(c.store, CARDS, emb, card_where(c.f, [mid], branches, [pt]), 6 if fetch_wider(c.f) else 2), ("platform", "period"))[:2]
    comments = _examples_each(c.store, emb, c.f, c.named, max_themes=4, per_theme=1) if "comments" in c.text_sources and c.named else []
    return cards, comments


async def _text_issues(c, emb):
    """WHICH issues come up across the members in scope, no topic named ("what societal issues are the members interested in?"):
    the mirror of the topic overview. The issue sorting is made offline (build_issues.py -> issue_tags); here only counting within
    the scope (members, platforms), policy issues before general ones (elections, the region, the Diet), and a few examples
    per issue for the answer. The general search returned the closest 3 members for such a question."""
    st = c.store
    if "issue_tags" not in st.tables:   # not built: the general search, as before
        return await _text_default(c, emb)
    where, params = [], []
    if c.ids is not None:
        where.append(f"t.member_id IN ({','.join('?' * len(c.ids))})")
        params += list(c.ids)
    rows = st.q("SELECT t.*, i.label, i.generic, i.ord FROM issue_tags t JOIN issues i USING(issue)"
                + (f" WHERE {' AND '.join(where)}" if where else ""), params)
    with_cards = "comment_cards" in c.text_sources   # posts-about points are comment-card points: "Comments" alone counts comment themes
    rows, want = issue_rows(st, c.f, rows, with_cards)
    plats = set(platforms_of(c.f))
    by = collections.defaultdict(lambda: {"post": {}, "theme": []})
    label = {}
    for r in rows:
        label[r["issue"]] = r
        if r["kind"] == "posts_about":
            by[r["issue"]]["post"].setdefault(r["member_id"], r)
        else:
            by[r["issue"]]["theme"].append(r)
    th_members = lambda k: {t["member_id"] for t in by[k]["theme"]}   # noqa: E731
    order = sorted(by, key=lambda k: (label[k]["generic"], -len(by[k]["post"]), -len(th_members(k)), label[k]["ord"]))
    analysed = {r["member_id"] for r in rows}
    trows = [{"issue": label[k]["label"], "members_posting": len(by[k]["post"]), "members_whose_commenters_discuss_it": len(th_members(k)),
              "comments_in_those_themes": sum(t["comments"] or 0 for t in by[k]["theme"]),
              "kind": "general" if label[k]["generic"] else "policy"} for k in order]
    kinds = issue_kinds(c.f)
    if want or not with_cards or "posts_about" not in kinds:
        for r in trows:
            r.pop("members_posting")
    if "theme" not in kinds:   # a column of zeros would read as "nobody discusses it"
        for r in trows:
            r.pop("members_whose_commenters_discuss_it")
            r.pop("comments_in_those_themes")
    c.res["table"] = {
        "target": "issues", "metric": "count", "columns": list(trows[0]) if trows else [], "rows": trows,
        "description": ("issues across the members in scope, automatically classified from posts-about points and comment themes; "
                        "policy issues first, general ones (elections, the region, the "
                        "Diet itself) after"), "totals": {"members_with_analysed_posts": len(analysed), "issues": len(trows)},
        "shown": len(trows), "total_rows": len(trows), "partial": False, "sql": "issue_tags (build_issues.py)",
        "covers": {"platform": sorted(plats) or "all", "stance": sorted(want) or "all"}, "not_applied": unapplied(c.f, table_sql("issues", c.f)[2])}
    c.res["shape"] = "issues_overview"
    # examples for the answer: per issue (policy issues first) up to 3 members' posts-about points + its biggest comment theme;
    # members spread across issues (the least-used first), so the examples aren't the same few members everywhere
    used, post_ids, theme_keys = collections.Counter(), [], []
    weight = lambda m: (st.by_id.get(m) or {}).get("comments_total") or 0   # noqa: E731
    for k in [k for k in order if not label[k]["generic"]][:10] + [k for k in order if label[k]["generic"]][:2]:
        for m in sorted(by[k]["post"], key=lambda m: (used[m], -weight(m)))[:3]:
            used[m] += 1
            post_ids.append(by[k]["post"][m]["item_id"])
        big = max(by[k]["theme"], key=lambda t: t["comments"] or 0, default=None)
        if big:
            theme_keys.append(big["item_id"])
    cards = []
    post_ids = list(dict.fromkeys(post_ids))
    if post_ids and with_cards:
        g = st.cols[CARDS].get(ids=post_ids, include=["documents", "metadatas"])
        cards += [{"kind": "card", "id": i, "text": d, "md": md or {}, "distance": None} for i, d, md in zip(g["ids"], g["documents"], g["metadatas"])]
    if theme_keys and with_cards:
        g = st.cols[CARDS].get(where={"theme_key": {"$in": list(dict.fromkeys(theme_keys))}}, include=["documents", "metadatas"])
        cards += [{"kind": "card", "id": i, "text": d, "md": md or {}, "distance": None} for i, d, md in zip(g["ids"], g["documents"], g["metadatas"])]
    comments = []
    if not with_cards and "comments" in c.text_sources:   # the examples are then comments of each issue's biggest theme
        for tk in dict.fromkeys(theme_keys):
            comments += _query(st, COMMENTS, emb, _and([comment_where(without_stance(c.f), c.ids), {"theme_key": tk}]), 2)
    return cards, comments


async def _text_change(c, emb):
    """A change for one member or a few: example comments from EACH of the two periods [T] compares, half from each, so a quote
    can't come from outside them (they came from any date, 19 Nov). Comments only: a comment card covers every date. A ticked period
    is a hard limit: the examples then come from it alone (it is B, or, when it can't be split, the table says so)."""
    if "comments" not in c.text_sources:
        return [], []
    a, b, _, _ = change_periods(c.store, c.route.get("change") or {}, c.f)
    ticked = period_of(c.f)
    periods = ((ticked[0], ticked[1]),) if ticked else (a, b)
    _, k_comments, per = _spread(c)
    comments = []
    for lo, hi in periods:
        comments += search(c.store, emb, with_period(c.f, lo, hi), c.ids, ["comments"], 0, max(4, k_comments // len(periods)),
                           per_member=per)[1]
    return [], comments


async def _text_default(c, emb):   # topic_search, and the facts-only types when facts isn't allowed
    k_cards, k_comments, per = _spread(c)
    return search(c.store, emb, c.f, c.ids, c.text_sources, k_cards, k_comments, per_member=per)


TEXT = [
    (lambda c: c.route.get("issues_overview") is True and not c.route.get("topic_keywords") and (not c.named or len(c.named) > 3)
     and bool({"comment_cards", "comments"} & set(c.text_sources)), _text_issues),
    (_is_topic, _text_topic),
    (lambda c: c.qt == "tobacco_position", _text_tobacco),
    (lambda c: c.qt in ("count_rank", "member_facts") and "facts" in c.scope.sources, _text_sql_only),
    (lambda c: c.qt == "public_opinion", _text_opinion),
    (lambda c: c.qt == "comment_examples", _text_examples),
    (lambda c: c.qt == "compare", _text_compare),
    (lambda c: c.qt == "overview" and c.named, _text_member_overview),
    (lambda c: c.qt == "change_over_time", _text_change),
    (lambda c: True, _text_default),
]


# ---------------------------------------------------------------- main entry: scope -> strategies -> gate
async def retrieve(store, route, user_filters, requested_sources, ignore=(), member_from=None):
    qt = route["query_type"]
    used, suggested, missing = effective_sources(requested_sources, route)
    requested_used = list(used)
    t0 = time.perf_counter()
    scope = build_scope(store, route, user_filters, used, ignore, member_from)
    used = scope.sources
    res = {"query_type": qt, "sources_used": used, "suggested_sources": suggested, "missing_sources": missing, "filters_used": scope.f,
           "sources_narrowed": [s for s in requested_used if s not in used],
           "passages": [], "comments": [], "members": [], "table": None, "themes": {}, "no_members": False, "timings": {}}
    ctx = Ctx(store, route, scope, res)
    # how described members were found (post, committee, role, district lookups): the answer must know WHY they are listed
    res["who_found"] = [w for w in route.get("who") or [] if w.get("members") and not str(w.get("descriptor", "")).startswith("evidence type")]
    res["limits"] = list(route.get("limits") or [])   # limits the router's code found in the question: said first (prompts.build_context)
    if route.get("ambiguous") and not scope.named:
        return _finish(ctx)   # a named member couldn't be matched: ask "which member?" instead of searching everyone
    for key in ("date_from", "date_to"):   # a period that was asked for but can't be read: say so, never answer for all dates
        raw = (user_filters or {}).get(key) or route.get(key)
        if raw and not scope.f.get(key) and key not in (ignore or ()) and "period" not in (ignore or ()):
            res["bad_date"] = str(raw)
            return _finish(ctx)
    if route.get("confirm") and (route["confirm"]["kind"] == "focus" or route.get("member_ids")):
        return _finish(ctx)   # unsure who this is about: ask first, answer about nobody
    if route.get("list_missing") and scope.ids is None:
        res["list_missing"] = True   # "these members" with no list and no filter: ask, never answer about everyone
        return _finish(ctx)
    pre_emb = None
    if qt == "out_of_scope":
        # The user TICKED text sources: they chose to search there, and commenters talk about anything (副首都, rice prices,
        # an earthquake). So search them: a strong match turns it into a topic search, nothing close = "found nothing there".
        # On "All sources" the router's (narrow) out_of_scope stands, so tasks / forecasts / hijack attempts are refused.
        if requested_sources == "auto" or not requested_sources or not ctx.text_sources:
            res["sources_used"] = []
            return _finish(ctx)
        t1 = time.perf_counter()
        pre_emb = await store.embed_query(route["standalone_question"])
        res["timings"]["embed"] = round((time.perf_counter() - t1) * 1000)
        cards, comments = search(store, pre_emb, scope.f, scope.ids, ctx.text_sources, config.TOP_K_CARDS, config.TOP_K_COMMENTS, per_member=3)
        if not any(p["distance"] <= config.EXTRA_MAX_DISTANCE for p in cards + comments):
            res["query_type"] = "topic_search"   # the user chose where to look: say nothing was found there
            return _finish(ctx)
        qt = ctx.qt = route["query_type"] = res["query_type"] = "topic_search"
        route["scope_by_data"] = True
    if scope.ids == []:
        res["no_members"] = True
        res["timings"]["sql"] = round((time.perf_counter() - t0) * 1000)
        return _finish(ctx)
    scope_ids = scope.named or (scope.ids if scope.ids and len(scope.ids) <= 40 else [])
    if scope_ids:   # who the question covers (named, described, or a small group), for the "nothing found" reply
        res["matched"] = [{"name_en": store.by_id[i]["name_en"], "has_comments": bool(store.by_id[i]["analysis_id"])}
                          for i in scope_ids if i in store.by_id]

    # facts: tables, groups and member records
    if "facts" in scope.sources:
        for fits, run in FACTS:
            if fits(ctx):
                run(ctx)
                break
        # member records: everyone named (a table answers a long list by itself); not for a description like "agriculture committee
        # members", which can match dozens
        f, ids = ctx.f, ctx.ids
        named = ctx.named   # the named members inside the rest of the scope (a ticked "strong ties" can exclude some of a list)
        res["member_scope"] = (named if named and (len(named) <= NAMED_MAX or not res["table"])
                               else (ids[:3] if ids and len(ids) <= 3 else []))
    # facts-only types are answered from SQL when facts is allowed; otherwise they fall back to text search (with missing_sources)
    f = ctx.f
    if qt == "member_facts" and f["member_ids"] and evidence_asked(f) \
            and {"tobacco", "facts"} & set(scope.sources) and record_allows(f, "evidence_lines"):
        # "what did the newspaper report about X": the member's evidence cards themselves (they carry the source links)
        got = store.cols[CARDS].get(where=card_where(f, f["member_ids"], ["public_record"]), include=["documents", "metadatas"])
        res["passages"] = tag(keep_items(f, [{"kind": "card", "id": i, "text": d, "md": m or {}, "distance": None}
                                            for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]), "member's evidence")
    sql_only_q = qt in ("count_rank", "member_facts") and "facts" in scope.sources   # exact answer from SQL; text is extra context
    res["timings"]["sql"] = round((time.perf_counter() - t0) * 1000)
    if qt == "change_over_time" and not 0 < len(ctx.named) <= NAMED_MAX:
        # a change across many members IS its table: a comment search near "changes in the data" only brought unrelated comments,
        # listed as the answer's sources and carried into its follow-ups (18 Nov). One member or a few still get their comments.
        return _finish(ctx)
    earlier_c, earlier_k = route.get("earlier_sources") or ([], [])
    if route.get("about_earlier_answer") == "explain" and (earlier_c or earlier_k or 0 < len(ctx.named) <= 3):
        # "what do you mean …?" is answered from what that answer was built from (added again in _finish), plus the comment card of the
        # member or two it is about; no new comment search, so the sources stay the answer's (18 Nov). "expand" ("tell me more about
        # the second point") asks for new material: it keeps the earlier sources first and searches as usual. With nothing to bring
        # back (a table answer lists no comments or cards) and nobody named, the question is searched as usual: explaining from
        # nothing gave "I found nothing" (19 Nov)
        cards = [p for mid in ctx.named for p in member_card(store, mid, f)] if 0 < len(ctx.named) <= 3 and "comment_cards" in ctx.text_sources else []
        have = {p["id"] for p in res["passages"]}
        res["passages"] += [c for c in tag(cards, "earlier answer: the member's comment card") if c["id"] not in have]
        attach_member_records(store, res, scope.sources, qt, sql_only_q, [], [], ctx.scope)
        return _finish(ctx)
    if not ctx.text_sources:
        attach_member_records(store, res, scope.sources, qt, sql_only_q, [], [], ctx.scope)
        return _finish(ctx)

    t1 = time.perf_counter()
    emb = pre_emb or await store.embed_query(topic_only(store, route["standalone_question"], ctx.f["member_ids"]))
    res["timings"]["embed"] = round((time.perf_counter() - t1) * 1000)
    t2 = time.perf_counter()
    strategy = next(run for fits, run in TEXT if fits(ctx))
    cards, comments = await strategy(ctx, emb)
    # a point type picks the kinds of card a path may bring: one place, because whole-card and per-issue paths fetch by member or by id
    cards, comments = keep_items(ctx.f, cards, ("point_type",)), keep_items(ctx.f, comments, ("point_type",))
    via = strategy.__name__.lstrip("_")
    tag(cards, via)
    tag(comments, via)
    res["timings"]["chroma"] = round((time.perf_counter() - t2) * 1000)
    overview = bool(res.get("overview"))
    attach_member_records(store, res, scope.sources, qt, sql_only_q, [] if overview else cards, [] if overview else comments, ctx.scope)
    direct = [p for p in res["passages"] if p not in cards]   # cards fetched directly earlier (e.g. a member's newspaper evidence)
    res["passages"] = direct + [c for c in cards if c["id"] not in {d["id"] for d in direct}]
    res["comments"] = comments
    return _finish(ctx)


def add_earlier_sources(ctx):
    """A question about the previous answer ("what do you mean when you say …?", "tell me more about the second point") gets the
    comments and cards that answer cited, fetched again by id and put first. A new search finds other comments: without these the
    model saw its earlier points but not their sources and disowned them (18 Nov). They then pass the same gate as everything else."""
    comment_ids, card_ids = ctx.route.get("earlier_sources") or ([], [])
    if not ctx.route.get("about_earlier_answer"):
        return
    if not (comment_ids or card_ids):
        # nothing to bring back: the question keeps its own type's instruction, except an explanation built from the named members'
        # cards (retrieve); "answer from the earlier answer's material" with no such material replaced the right instruction (19 Nov)
        if ctx.route.get("about_earlier_answer") == "explain" and 0 < len(ctx.named) <= 3:
            ctx.res["shape"] = "earlier_answer"
        return
    ctx.res["shape"] = "earlier_answer"
    res, store = ctx.res, ctx.store
    have = {p["id"] for p in res["passages"] + res["comments"]}

    def fetch(coll, ids):
        ids = [i for i in ids if i not in have][:40]
        if not ids or coll not in store.cols:
            return []
        got = store.cols[coll].get(ids=ids, include=["documents", "metadatas"])
        return tag([{"kind": "comment" if coll == COMMENTS else "card", "id": i, "text": d,
                     "md": {**(m or {}), "earlier_answer": True}, "distance": None}
                    for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])], "earlier answer")
    res["comments"] = fetch(COMMENTS, comment_ids) + res["comments"]
    res["passages"] = fetch(CARDS, card_ids) + res["passages"]


def _finish(ctx):
    """The gate, then what the answer and the panel need: themes, the sources table, the scope (for the user and the model)."""
    store, res, scope = ctx.store, ctx.res, ctx.scope
    add_earlier_sources(ctx)
    res["scope_drops"] = enforce(scope, res, store)
    res["filters_used"] = scope.f
    res["themes"] = theme_rows(store, [p["md"].get("theme_key") for p in res["comments"] + res["passages"]])
    if "stakeholders" not in res:
        res["stakeholders"] = stakeholders(store, res["comments"], res["passages"])
    else:   # the topic overview's sources table counts everything kept on the topic: it passes the same gate
        res["stakeholders"] = [s for s in res["stakeholders"] if scope.ids is None or s["member_id"] in scope.ids]
    if res.get("table"):
        # members a table lists are sources too: "how many LDP members have strong ties" gave the 33 nowhere on screen (the text
        # names only a few, by the rule that the sources table lists everyone, and the raw table isn't shown)
        have = {r["member_id"] for r in res["stakeholders"]}
        by_name = {m["name_en"]: m for m in store.members}
        for r in res["table"].get("rows") or []:
            m = by_name.get(r.get("name_en") or r.get("member"))
            if m and m["member_id"] not in have:
                have.add(m["member_id"])
                res["stakeholders"].append({"member_id": m["member_id"], "member": m["name_en"], "member_ja": m["name_ja"],
                                            "people_index": m.get("people_index"), "comments": "", "card": "", "evidence": []})
        # the list under the answer follows the table: "the first one" must be the table's first, not the member with the most material
        order = {}
        for r in res["table"].get("rows") or []:
            n = r.get("name_en") or r.get("member")
            if n:
                order.setdefault(n, len(order))
        res["stakeholders"].sort(key=lambda s: order.get(s["member"], len(order)))
        if res["table"].get("ranked"):
            for s in res["stakeholders"]:
                if s["member"] in order:
                    s["rank"] = order[s["member"]] + 1
    named = [m for m in scope.named if scope.ids is None or m in scope.ids]
    if named and not ctx.route.get("confirm") and not any(res.get(k) for k in ("table_refused", "bad_date", "no_members", "list_missing")):
        text_led = ctx.qt not in ("count_rank", "member_facts") and bool(ctx.text_sources)
        items = res["passages"] + res["comments"]
        if ctx.qt in ("public_opinion", "comment_examples"):
            items = [p for p in items if p["kind"] == "comment" or p["md"].get("source") == "commenters"]
        reached = {p["md"].get("member_id") for p in items}
        if not text_led:
            reached |= {m["id"] for m in res["members"]}
        rows = {r.get("name_en") or r.get("member") for r in (res.get("table") or {}).get("rows") or []}
        missing = [m for m in named if m not in reached and store.by_id[m]["name_en"] not in rows]
        if missing:
            labels = [store.by_id[mid]["name_en"] for mid in missing]
            shown = ", ".join(labels[:10]) + (f" and {len(labels)-10} more" if len(labels) > 10 else "")
            res["coverage_note"] = (f"Matching source material was included for {len(named)-len(missing)} of the {len(named)} requested members. "
                                    f"No matching source material was included in this response for {shown}. "
                                    "This describes the retrieved material, not proof that nothing exists in the dataset.")
            res["coverage"] = {"requested": len(named), "covered": len(named)-len(missing), "missing_member_ids": missing,
                               "note": res["coverage_note"]}
    res["scope"] = describe(scope, store, ctx.route.get("standalone_question"))
    if res.get("sources_narrowed"):
        labels = {"tobacco": "tobacco evidence", "comment_cards": "whole-period comment cards", "comments": "raw comments", "facts": "member facts"}
        res["scope"]["parts"].append({"key": None, "value": "filters excluded " + ", ".join(labels.get(x, x) for x in res["sources_narrowed"]),
                                      "origin": None, "from": None})
    res["scope_obj"] = scope
    return res
