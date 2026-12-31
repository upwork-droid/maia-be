"""Retriever: "Search in" limits -> SQL first (who) -> Chroma (meaning) per query type, + safe SQL tables + the member-context block.
Plan section 6.
"""
import asyncio
import collections
import contextvars
import random
import math
import os
import hashlib
import datetime
import re
import time

from . import config, llm, prompts
from .country import C, INST
from .router import ALL_SOURCES, DEFAULT_SOURCES, NEEDS, TOBACCO_ORDER
from .scope import (CROSS_PLATFORM_POINTS, FILTER_KEYS, PLATFORM_WORD, Scope, _and, _evidence_clause, _in, _ts, build_scope,  # noqa: F401
                    card_where, comment_sentiments, comment_sql_filter, comment_where, describe, enforce, merge_filters, post_where,
                    model_lines, on_platforms, who_member_ids, who_sql)
from .scope import (PLATFORM_MEASURES, PLENARY_SUMMARY, STAT_EXPR, describes_group, evidence_asked, evidence_filter_on, evidence_stats,  # noqa: F401
                    fetch_wider, filters_applied, in_period, keep_items, period_of, platform_rows, platforms_of, read_evidence, read_votes,
                    record_allows, stance_on, table_sql, table_target, theme_where, tobacco_filter_on, unapplied,
                    without_stance, asked_stances, with_period)
from .shared import CARDS, COMMENTS, PLATFORM_CARDS, PLATFORM_NAMES, PLATFORM_POSTS, POST_TOPICS, SENTIMENT_TO_STANCE
from .scope import stance_first, text_sources_for
from .shared import ACTIVITY, OWN_POST_WORDS, is_abbreviation
from .store import words_sql


def who(m):
    """'Erika MUSTERFRAU (Austria)': how a member is named in the material (KAI: the Japanese name in brackets)."""
    return f"{m['name_en']} ({m.get('member_state_name') or m.get('member_state') or '—'})"

BRANCH_OF_SOURCE = {"tobacco": "public_record", "comment_cards": "commenters"}
TEXT_SOURCES = ("tobacco", "comment_cards", "comments", "posts")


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
        used = [s for s in requested if s in ("tobacco", "comment_cards", "comments", "facts", "posts")]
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
    if coll == COMMENTS:   # specific comments first, as quotes (the tags order, never count: config.SPECIFIC_FIRST)
        out.sort(key=lambda p: p["distance"] + (0 if p["md"].get("tag_kind") == "S" else config.SPECIFIC_FIRST))
    return out


# every limit that cuts records it here, per question (retrieve sets the list): what it had, what it kept. Shown to admins, in the
# inspector, the test runs and the Q&A page, so a cut is seen, not assumed (27 Nov: KAI's limits were sized for 465 members)
CUTS = contextvars.ContextVar("maia_cuts", default=None)


def note_cut(limit, had, kept, where=""):
    cuts = CUTS.get()
    if cuts is not None and had > kept:
        cuts.append({"limit": limit, "had": had, "kept": kept, "where": where})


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
    note_cut(f"top {k} (at most {per_theme} per theme" + (f", {per_member} per member" if per_member else "") + ")",
             len(items), len(out), "search")
    return out


def relevant(items, margin=None):
    """Keep hits within `margin` of the best hit (same collection): cuts off-topic filler when few records really match."""
    margin = config.RELEVANCE_MARGIN if margin is None else margin
    if not items:
        return items
    best = min(p["distance"] for p in items)
    out = [p for p in items if p["distance"] <= best + margin]
    note_cut(f"within {margin} of the best match (RELEVANCE_MARGIN)", len(items), len(out), "search")
    return out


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
                    "text": f"{who(m)} | comments_theme · {t['platform']} | Comment theme on {t['platform']} "
                            f"({share}%{of}, {t['stance']}): {t['label']}. {t['description'] or ''}".strip(),
                    "md": {"member_id": mid, "name_en": m["name_en"], "name_ja": m["name_ja"], "source": "commenters", "point_type": "theme",
                           "category": "comments_theme", "platform": t["platform"], "sentiment": t["sentiment"], "stance": t["stance"],
                           "theme": t["label"], "theme_key": t["theme_key"], "share_pct": share, "theme_comments": t["comments"],
                           "platform_comments": t["platform_comments"], "from_themes_table": True}})
    pts = keep_items(f or {}, pts, ("stance", "platform"))   # "FB" ticked: no X / IG / YT themes; a stance: only the matching part
    platforms = platforms_of(f)
    pts.sort(key=lambda p: (CARD_ORDER.get(p["md"].get("point_type"), 9), p["md"].get("platform") or "", -(p["md"].get("share_pct") or 0)))
    # the card's "What comes up on each platform" header: comments and stance mix per platform
    mix = store.q("SELECT t.platform, t.stance, ROUND(SUM(t.share) * 100) AS pct, MAX(mp.platform_comments) AS n FROM themes t "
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
            "text": f"{who(m)} · comment card overview | {ov} By platform: {'; '.join(lines)}.",
            "md": {"member_id": mid, "name_en": m["name_en"], "name_ja": m["name_ja"], "point_type": "overview", "source": "commenters",
                   "category": "comments_overview"}}
    return ([] if stance_on(f) else [head]) + pts   # an all-stance overview cannot satisfy a selected stance


def per_theme_examples(store, emb, f, member_ids, max_themes=6, per_theme=2, by="share * comments"):
    """For named members: the best-matching comments from EACH of their relevant themes (biggest first: by share × comments, or by
    share), across all their platforms, instead of the closest few overall (which can all come from one platform)."""
    where, params = theme_where(f, member_ids)
    themes = store.q(f"SELECT theme_key FROM themes WHERE {' AND '.join(where)} ORDER BY {stance_first(f)}{by} DESC LIMIT {max_themes}", params)
    out = []
    for t in themes:
        tw = without_stance(f)
        out += _query(store, COMMENTS, emb, _and([comment_where(tw, member_ids), {"theme_key": t["theme_key"]}]), per_theme)
    return out


# ---------------------------------------------------------------- topic overview: everything on a topic, no caps
TOPIC_TYPES = ("topic_search", "public_opinion", "comment_examples", "compare")


def _kw_regex(keywords):
    """English words match whole words (+ plural), so "tax" doesn't match "taxi", in any case; an abbreviation ("WHO", "US":
    shared.is_abbreviation) only in capitals. Terms in other scripts match as written."""
    def part(k):
        if not re.search(r"[A-Za-z]", k):
            return re.escape(k)
        p = r"(?<![A-Za-z])" + re.escape(k) + r"(?:e?s)?(?![A-Za-z])"
        return f"(?-i:{p})" if is_abbreviation(k) else p
    parts = [part(k) for k in keywords]
    return re.compile("|".join(parts), re.I)


GENERIC_TOPIC_WORDS = {"spending", "budget", "budgets", "policy", "policies", "issue", "issues", "plan", "plans", "cost", "costs",
                       "money", "funding", "increase", "increases", "member", "members", "government", "europe", "european", "eu", "public"}


def core_words(keywords):
    """The words inside multi-word English topic phrases, without generic ones ("defence spending" -> "defence"): for the members'
    own records, which summarise a speech or a news item in their own words. "defence spending" matched none of the records on
    the defence tax; "defence" finds them, and the relevance check keeps those really on the topic (19 Nov)."""
    words = [w for k in keywords if len(re.findall(r"[A-Za-z]+", k)) > 1 for w in re.findall(r"[A-Za-z][A-Za-z'-]{3,}", k)]
    return list(dict.fromkeys(w for w in words if w.lower() not in GENERIC_TOPIC_WORDS))


PLATFORM_ORDER = list(PLATFORM_NAMES.values())   # Facebook … LinkedIn, TikTok (shared.PLATFORM_NAMES)


EVIDENCE_SHORT = [tuple(x) for x in C["tobacco"]["evidence_labels"]]   # app/country/<code>.json
# a tobacco question's topic words only count where tobacco is in sight (topic_overview): "excise duties" for "tobacco taxes"
# brought Italian fuel-excise comments, 51 of 121 (27 Nov). Word stems in the EU's languages (app/country/<code>.json)
_STEMS = C["tobacco"].get("anchor_stems") or []
TOBACCO_ANCHOR = re.compile("|".join(re.escape(x) for x in _STEMS), re.I) if _STEMS else None


def _evidence_label(md):
    t = md.get("evidence_type") or (PLENARY_SUMMARY if md.get("point_type") == "plenary" else "Evidence")
    short = next((v for k, v in EVIDENCE_SHORT if t.startswith(k)), t.split(" (")[0])
    year = (md.get("date") or "")[:4]
    return short + (f" {year}" if year.isdigit() else "")


def stakeholders(store, comments, cards):
    """The table under the answer, the ONLY place sources are listed (no inline citations): every member the comments, comment-card
    points and tobacco evidence come from, with the platforms and the evidence (linked to the original document); most-used member
    first; no counts, no stance. Built from the data, so it is complete and can't be misattributed."""
    com, card, own, weight = collections.defaultdict(set), collections.defaultdict(set), collections.defaultdict(set), collections.Counter()
    ev = collections.defaultdict(dict)   # member -> {label: url}
    for p in comments:
        mid = p["md"].get("member_id")
        com[mid].add(p["md"].get("platform") or "")
        weight[mid] += 1
    for p in cards:
        mid = p["md"].get("member_id")
        if p["md"].get("source") == "own_posts":   # the MEP's own posts: a column of their own, never "comment card"
            own[mid].add(p["md"].get("platform") or "")
            weight[mid] += 1
            continue
        if p["md"].get("source") == "public_record":   # tobacco evidence and plenary speeches: label + link to the document
            ev[mid].setdefault(_evidence_label(p["md"]), p["md"].get("source_url") or "")
            weight[mid] += 1
            continue
        plats = {p["md"]["platform"]} if p["md"].get("platform") else \
            set(PLATFORM_WORD.findall((p["text"] or "").split("|", 2)[-1]))   # "(YouTube, about 44% …)"
        card[mid] |= plats or {""}
        weight[mid] += 1
    order = lambda ps: ", ".join([x for x in PLATFORM_ORDER if x in ps] + (["yes"] if "" in ps and not ps - {""} else []))   # noqa: E731
    rows = []
    for mid, _ in weight.most_common():
        m = store.by_id.get(mid)
        if m:
            rows.append({"member_id": mid, "member": m["name_en"], "member_ja": m.get("member_state_name") or "", "people_index": m.get("people_index"),
                         "comments": order(com.get(mid, set())), "card": order(card.get(mid, set())), "posts": order(own.get(mid, set())),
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


def _cut(text, width, *rxs):
    """A long comment cut to width for the answer and the sources: its start when that already shows the first of rxs that
    matches (the tobacco anchor first, then the topic words), else the part around it. A tax list naming cigarettes after 700
    characters was cut before the cigarettes, so the answer saw a general tax complaint (opinion-07: 76 of 79, 27 Nov)."""
    text = text or ""
    if len(text) <= width:
        return text
    for rx in (r for r in rxs if r is not None):
        m = rx.search(text)
        if m:
            return text[:width] + "…" if m.end() <= width else _window(text, rx, width)
    return text[:width] + "…"


# Relevance verdicts already given (2 Dec 2026): a comment judged on a topic is not judged again, so a topic asked again (tobacco,
# vaping, defence) skips most of its 3,000-candidate check. Keyed by the topic words, the item and a hash of its text: a changed
# comment is judged again, a new one is new. Only finished batches are kept (a failed batch keeps its items unchecked: never a
# verdict). In this process's memory, at most VERDICTS_MAX; VERDICTS=0 turns it off
VERDICTS_ON = os.environ.get("VERDICTS", "1") != "0"
VERDICTS_MAX = 400_000
_VERDICTS = collections.OrderedDict()


def _verdict_key(topic, p):
    return (topic, p["id"], hashlib.sha1((p.get("text") or "").encode()).hexdigest()[:12])


async def judge_topic(question, keywords, items, rx, anchor=None):
    """The router model reads every candidate and keeps only those really on the topic (prompts.RELEVANCE: drops cheers / emoji,
    idioms and metaphors, zodiac symbolism, other senses of the word). Parallel batches; a failed batch keeps its items.
    Time budget (TOPIC_JUDGE_BUDGET_S): batches not finished by then are dropped, so a broad topic always fits inside
    its step (config.STEP_MAX_S); batches run in the order of `items`, so put first what must be checked. Returns (kept ids, info);
    info["judged"] = the ids that were checked."""
    topic = "|".join(sorted({k.lower() for k in keywords})) + ("#anchor" if anchor is not None else "")
    known_keep, known = set(), set()
    if VERDICTS_ON:
        todo = []
        for p in items:
            v = _VERDICTS.get(_verdict_key(topic, p))
            if v is None:
                todo.append(p)
            else:
                known.add(p["id"])
                if v:
                    known_keep.add(p["id"])
        items = todo
    head = f"Question: {question}\nTopic words used to find the candidates: {', '.join(keywords)}\n\nItems:\n"
    sem = asyncio.Semaphore(config.TOPIC_JUDGE_PARALLEL)
    failed = []
    # a tobacco question: the window is around the tobacco word when there is one, so a long tax list is judged on its cigarettes
    see = lambda t: anchor if anchor is not None and anchor.search((t or "").replace("\n", " ")) else rx   # noqa: E731

    async def one(batch):
        lines = []
        for n, p in enumerate(batch):
            md = p["md"]
            if p["kind"] == "comment":
                lines.append(f"[{n}] ({md.get('platform')} comment) EN: {_window(p['text'], see(p['text']), 360)} | JA: {_window(md.get('text_original'), see(md.get('text_original')), 180)}"
                             + (f" | WRITTEN UNDER THE MEP'S POST: {md['on_post'][:300]}" if md.get("on_post") else ""))
            else:
                kind = "tobacco evidence" if md.get("source") == "public_record" else "comment-card point"
                lines.append(f"[{n}] ({kind}) {_window(p['text'].split('|', 2)[-1], rx, 360)}")
        async with sem:
            try:
                out = await llm.complete_json([{"role": "system", "content": prompts.RELEVANCE},
                                               {"role": "user", "content": head + "\n".join(lines)}], RELEVANCE_SCHEMA, name="relevance")
                keep = {i for i in out.get("keep") or [] if isinstance(i, int)}
                if VERDICTS_ON:   # a finished batch: its verdicts are kept
                    for n, p in enumerate(batch):
                        _VERDICTS[_verdict_key(topic, p)] = n in keep
                    while len(_VERDICTS) > VERDICTS_MAX:
                        _VERDICTS.popitem(last=False)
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
    note_cut(f"relevance check time limit ({config.TOPIC_JUDGE_BUDGET_S:g} s: candidates not checked in time)", len(items), len(judged), "topic")
    kept |= known_keep   # (the verdicts kept from earlier questions on the same topic)
    judged |= known
    return kept, {"candidates": len(items) + len(known), "failed_batches": failed, "judged": judged, "batches": len(batches),
                  "unchecked": len(items) - (len(judged) - len(known)), "budget_s": config.TOPIC_JUDGE_BUDGET_S, "known": len(known)}


def _anchored(store, rows, anchor, on_post=None):
    """The word-net comments where tobacco is in sight: in the comment, in its theme's label or description, or in the post it was
    written under (the MEPs' own posts maia-db holds: LinkedIn, X, ...). rows: comment_text rows by id. on_post (a dict): gets
    the post's text for those kept only because of their post, so the relevance check can judge the reply with its post."""
    keep = {i: r for i, r in rows.items() if anchor.search(r["text_en"] or "") or anchor.search(r["text_original"] or "")}
    rest = {i: r for i, r in rows.items() if i not in keep}
    if not rest:
        return keep
    tk = sorted({r["theme_key"] for r in rest.values() if r.get("theme_key")})
    tobacco_themes = set()
    for i in range(0, len(tk), 400):
        part = tk[i:i + 400]
        tobacco_themes |= {t["theme_key"] for t in store.q(f"SELECT theme_key, label, description FROM themes WHERE theme_key IN "
                                                           f"({','.join('?' * len(part))})", part)
                           if anchor.search((t["label"] or "") + " " + (t["description"] or ""))}
    for i, r in list(rest.items()):
        if r.get("theme_key") in tobacco_themes:
            keep[i] = rest.pop(i)
    if rest:   # the posts they were written under: each comment by its exact key (the table's key: one index lookup each) -> post id
        keys = [k for k in (i.split(":", 2) for i in rest) if len(k) == 3 and k[0].isdigit()]
        post_of = {}
        for j in range(0, len(keys), 2000):
            part = keys[j:j + 2000]
            # by exact key, never "these MEPs AND these comment keys": with hundreds of MEPs that read all their comments per
            # chunk (posts-03: 424 s of search, 27 Nov)
            for r in store.q("SELECT c.member_id, c.platform_key, c.comment_key, c.post_id FROM comments_search c "
                             "JOIN unnest(?::int[], ?::text[], ?::text[]) AS k(m, p, ck) "
                             "ON c.member_id = k.m AND c.platform_key = k.p AND c.comment_key = k.ck",
                             [[int(k[0]) for k in part], [k[1] for k in part], [k[2] for k in part]]):
                post_of[f"{r['member_id']}:{r['platform_key']}:{r['comment_key']}"] = (r["platform_key"], r["post_id"])
        posts = sorted({p for p in post_of.values() if p[1]})
        tobacco_posts = {}
        for j in range(0, len(posts), 1000):
            part = posts[j:j + 1000]
            got = store.q("SELECT p.platform_key, p.comments_post_id AS post_id, p.document, p.text_original FROM platform_posts_search p "
                          "JOIN unnest(?::text[], ?::text[]) AS k(pk, pid) ON p.platform_key = k.pk AND p.comments_post_id = k.pid",
                          [[x[0] for x in part], [x[1] for x in part]])
            tobacco_posts.update({(r["platform_key"], r["post_id"]): (r["document"] or "")[:400] for r in got
                                  if anchor.search(r["document"] or "") or anchor.search(r["text_original"] or "")})
        for i in list(rest):
            if post_of.get(i) in tobacco_posts:
                keep[i] = rest.pop(i)
                if on_post is not None:
                    on_post[i] = tobacco_posts[post_of[i]]
    return keep


async def topic_overview(store, emb, f, member_ids, text_sources, keywords, question="", own_words=False, anchor=None):
    """ALL comments and card points on a topic: every one whose text contains one of the topic's words (the English text, or the
    Japanese original of a comment) + everything within TOPIC_MAX_DISTANCE in meaning. No per-theme / per-member caps. The answer
    model gets up to TOPIC_MAX_COMMENTS comments, spread across members; the table holds the exact counts for all of them.
    own_words (what members themselves say: their tobacco records only): the core words of the topic's phrases count too.
    anchor (a tobacco question: TOBACCO_ANCHOR): a comment found by a topic WORD stays only when the comment, its theme or the
    post it was written under mentions tobacco, and a theme only brings its comments when the theme itself does; comment-card
    points the same. Kept: "Excise up again!" under a post on the tobacco excise directive. Dropped: fuel excise. The meaning
    net is not anchored (its distance is to the whole question). The drops are counted in the table (anchor_dropped)."""
    if own_words:
        keywords = list(dict.fromkeys(list(keywords) + core_words(keywords)))
    rx = _kw_regex(keywords)
    cards, worded = [], set()   # worded: the card points whose text has a topic word
    for b in [BRANCH_OF_SOURCE[s] for s in ("tobacco", "comment_cards") if s in text_sources]:
        where = card_where(f, member_ids, [b])
        got = store.cols[CARDS].get(where=where, include=["documents", "metadatas"])
        hit = {i: {"kind": "card", "id": i, "text": d, "md": md or {}, "distance": None}
               for i, d, md in zip(got["ids"], got["documents"], got["metadatas"]) if rx.search(d.split("|", 2)[-1])   # not the name header
               and (anchor is None or b != "commenters" or anchor.search(d.split("|", 2)[-1]))}
        worded |= set(hit)
        for p in _query(store, CARDS, emb, where, 150):
            if p["distance"] <= config.TOPIC_MAX_DISTANCE:
                hit.setdefault(p["id"], p)
        cards += keep_items(f, list(hit.values()), ("platform", "period"))
    found = {}
    sql = ""
    mentioning = 0
    sample = None   # a very broad topic: {"top": ids, "rand": ids, "rest_size": n} (stratified: most-liked + a random draw)
    anchor_dropped = 0   # comments with a topic word but no tobacco in sight (anchor)
    on_post = {}   # comment id -> the post's text, for those kept only because of their post (shown to the relevance check)
    if "comments" in text_sources:
        # All three nets are gathered in SQL (comment_text: fast even for tens of thousands of comments); only the comments that
        # will be checked are then read from the index. Reading every candidate from the index took minutes on one CPU for very
        # broad topics (42,673 comments mention the LDP) and held up the whole question.
        where = comment_where(f, member_ids)   # platform / stance / dates, as everywhere else
        fsql, fparams = comment_sql_filter(f, member_ids)   # the same filters for comment_text
        cols = "id, likes, similar_count, text_en, text_original"
        # the word index on the English text (store.words_sql) finds the candidates; the regex keeps the whole words
        wsql, params = words_sql(store.pool, keywords, mark="?", text="text_en")
        sql = f"SELECT {cols} FROM comment_text WHERE {wsql}" + (f" AND {fsql}" if fsql else "")
        rows = {r["id"]: r for r in store.q(sql, params + fparams) if rx.search(r["text_en"] or "") or rx.search(r["text_original"] or "")}
        if anchor is not None and rows:
            worded_n = len(rows)
            rows = _anchored(store, rows, anchor, on_post)
            anchor_dropped = worded_n - len(rows)
            note_cut("tobacco anchor (a topic word, but no tobacco in the comment, its theme or its post)", worded_n, len(rows), "topic")
        sim = {p["id"]: p for p in _query(store, COMMENTS, emb, where, config.TOPIC_SIM_N) if p["distance"] <= config.TOPIC_MAX_DISTANCE}
        if anchor is not None and sim:
            # the meaning net too: "tobacco excise duties" lies close to any tax complaint, and 61 of 188 comments had no tobacco
            # in sight (opinion-07, 27 Nov). The same rule as the word net: the comment, its theme or its post
            as_rows = {i: {"text_en": p["text"], "text_original": p["md"].get("text_original"), "theme_key": p["md"].get("theme_key")}
                       for i, p in sim.items()}
            kept = _anchored(store, as_rows, anchor, on_post)
            note_cut("tobacco anchor on the meaning net (close in meaning, but no tobacco in the comment, its theme or its post)",
                     len(sim), len(kept), "topic")
            anchor_dropped += len(sim) - len(kept)
            sim = {i: p for i, p in sim.items() if i in kept}
        # third net: comment THEMES about the topic (their label / description has a topic word, or their theme card is close in
        # meaning) bring ALL their comments, whatever words those use; the relevance check then keeps the ones on the topic
        tw, tp = [], []
        if member_ids is not None:
            tw.append(f"member_id IN ({','.join('?' * len(member_ids))})")
            tp += list(member_ids)
        themes = store.q("SELECT theme_key, label, description FROM themes" + (f" WHERE {' AND '.join(tw)}" if tw else ""), tp)
        theme_keys = {t["theme_key"] for t in themes if (rx.search(t["label"] or "") or rx.search(t["description"] or ""))
                      and (anchor is None or anchor.search((t["label"] or "") + " " + (t["description"] or "")))}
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
        note_cut("TOPIC_MAX_CANDIDATES (relevance-checked: the most-liked + a random draw)", mentioning, cap, "topic")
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
        for p in every:   # a reply kept for its post is judged WITH that post ("Too cheap!" under a post on tobacco tax)
            if p["id"] in on_post:
                p["md"]["on_post"] = on_post[p["id"]]
        rand_first = [p for p in every if sample and p["id"] in sample["rand"]]
        rest_after = [p for p in every if not (sample and p["id"] in sample["rand"])]
        keep, judge = await judge_topic(question, keywords, rand_first + to_judge + rest_after, rx, anchor)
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
             "description": desc, "totals": {**totals, **({"anchor_dropped": anchor_dropped} if anchor is not None else {})}, "sampled": sampled,
             "shown": min(len(rows), 60), "total_rows": len(rows), "partial": len(rows) > 60, "sql": sql, "relevance": judge,
             "keywords": keywords,
             "stakeholders": stakeholders(store, every, cards)}   # everything kept, not only what the answer model reads

    # what the answer model reads: all of them, or (too many) a spread across members, most-liked first within a member
    keep = every
    note_cut("TOPIC_MAX_COMMENTS (read by the answer model, spread across MEPs)", len(every), config.TOPIC_MAX_COMMENTS, "topic")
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
    keep = [dict(p, text=_cut(p["text"], cut, anchor, rx)) for p in keep]
    keep.sort(key=lambda p: (p["md"].get("theme_key") or "", -(p["md"].get("likes") or 0)))
    return cards, keep, table


# ---------------------------------------------------------------- SQL tables (parameterised templates, whitelisted columns)
def platform_measure(name, platforms=()):
    """A member's followers / posts / reactions summed over the chosen platforms (all when none), from the platform_stats rows
    (maia-db 010; KAI had a column per platform). Platform names only from the known list, so nothing else reaches the SQL."""
    names = [PLATFORM_NAMES[k] for k in PLATFORM_NAMES if PLATFORM_NAMES[k] in (platforms or PLATFORM_NAMES.values())]
    return (f"(SELECT SUM(ps.{name}) FROM platform_stats ps WHERE ps.member_id = m.member_id AND ps.period = 'all' "
            f"AND ps.platform IN ({', '.join(repr(n) for n in names)}))")


MEMBER_EXPR = {
    "party": "m.party", "ep_group": "m.ep_group", "member_state": "m.member_state_name", "gender": "m.gender",
    "tobacco_seat": "m.tobacco_seat", "member": "m.name_en",
    "comments_total": "m.comments_total", "terms": "m.terms", "age": "m.age",
    # tobacco-tie measures = the dashboard's own evidence items (point_type 'evidence'; the plenary SUMMARY is not an item, the
    # dashboard already has each plenary speech as its own item): industry-aligned items, tobacco-control items, their difference
    "industry_evidence": "(SELECT COUNT(*) FROM evidence e2 WHERE e2.member_id = m.member_id AND e2.point_type = 'evidence' "
                         "AND e2.tobacco_side = 'industry-aligned')",
    "control_evidence": "(SELECT COUNT(*) FROM evidence e2 WHERE e2.member_id = m.member_id AND e2.point_type = 'evidence' "
                        "AND e2.tobacco_side = 'tobacco-control')",
    "tie_score": "((SELECT COUNT(*) FROM evidence e2 WHERE e2.member_id = m.member_id AND e2.point_type = 'evidence' "
                 "AND e2.tobacco_side = 'industry-aligned') - (SELECT COUNT(*) FROM evidence e2 WHERE e2.member_id = m.member_id "
                 "AND e2.point_type = 'evidence' AND e2.tobacco_side = 'tobacco-control'))",
    "pct_critical": "m.pct_critical", "pct_supportive": "m.pct_supportive", "evidence_items": "m.tobacco_evidence_items",
    **{k: platform_measure(k) for k in PLATFORM_MEASURES},   # over all platforms; run_table narrows them to the chosen ones
}
WHO_COLUMNS = ("party", "ep_group", "member_state", "gender", "tobacco_seat", "member")   # what a table can be grouped by (who)
TARGETS = {
    "members": {"from": "members m", "group": {}, "order": {}, "sum": None,
                "list": ["m.name_en", "m.party", "m.ep_group", "m.member_state_name AS member_state", "m.tobacco_seat"]},
    "evidence": {"from": "evidence e JOIN members m USING(member_id)", "group": {"evidence_type": "e.evidence_type", "tobacco_side": "e.tobacco_side"},
                 "order": {}, "sum": None,
                 "list": ["m.name_en", "m.party", "m.member_state_name AS member_state", "e.point_type", "e.evidence_type",
                          "e.tobacco_side", "e.strength", "e.date", "e.source_url"]},
    "themes": {"from": "themes t JOIN members m USING(member_id)", "group": {"sentiment": "t.sentiment", "platform": "t.platform"},
               "order": {"share": "t.share", "comments": "t.comments"}, "sum": "t.comments", "sum_name": "comments",
               "list": ["m.name_en", "m.party", "t.platform", "t.label", "t.stance", "ROUND(t.share*100) AS share_pct", "t.comments"]},
    "votes": {"from": "votes v JOIN members m USING(member_id)", "group": {"position": "v.position", "file": "v.file"},
              "order": {}, "sum": None, "default_order": "v.date DESC, m.people_index ASC",
              "list": ["m.name_en", "m.party", "m.ep_group", "m.member_state_name AS member_state", "v.file", "v.date", "v.position"]},
    "member_platforms": {"from": "member_platforms mp JOIN members m USING(member_id)", "group": {"platform": "mp.platform"},
                         "order": {"comments": "mp.platform_comments"}, "sum": "mp.platform_comments", "sum_name": "comments",
                         "list": ["m.name_en", "m.party", "mp.platform", "mp.platform_comments"]},
}


TIE_STATS = {"tie_score", "industry_evidence", "control_evidence"}
MEMBER_STATS = {"comments_total", "terms", "age", "pct_critical", "pct_supportive", "evidence_items"} | TIE_STATS | set(PLATFORM_MEASURES)
# member columns that are a per-member summary of another table: ranking that table by them means its own measure
# (None = by the row count, which grouped lists already use)
OWN_MEASURE = {("themes", "comments_total"): "comments", ("evidence", "evidence_items"): None}


LIST_MAX = 100   # the most rows a list shows


def with_ties(rows, spec, by=None):
    """A ranking whose length nobody asked for (shape.votes: ties): its first rows, and those level with the last one. "Which MEPs have
    no comments?" ranks the fewest first, and cut at ten it named ten of the thirty who have none."""
    n, by = int(spec.get("limit") or 0), by or spec.get("order_by")
    return [r for i, r in enumerate(rows) if i < n or r.get(by) == rows[n - 1].get(by)] if spec.get("ties") and n else rows


STANCE_PCT = {"pct_critical": "critical", "pct_supportive": "supportive"}
FEW_COMMENTS = 100   # as the dashboard cards: fewer comments on a platform -> "few comments", too few for a share ranking


def platform_stance_table(store, spec, f):
    """"Most critical" with a platform chosen: each member's share on THAT platform (the comment card's themes there), not the
    all-platform figure (an all-platform figure of 74% critical was given for a member who is 0% critical on Facebook). Members with fewer
    than FEW_COMMENTS comments on the platform are left out (a share of a handful of comments ranks nothing)."""
    col, stance = spec["order_by"], STANCE_PCT[spec["order_by"]]
    where, params, done = table_sql("stance_ranking", f, col)
    params = [stance] + params
    limit = LIST_MAX if spec.get("ties") else max(1, min(int(spec.get("limit") or 50), LIST_MAX))
    direction = "DESC" if spec.get("desc", True) else "ASC"
    base = (f"SELECT m.name_en, m.party, m.member_state_name AS member_state, t.platform, "
            f"ROUND(SUM(CASE WHEN t.stance = ? THEN t.share ELSE 0 END) * 100, 1) "
            f"AS {col}, MAX(mp.platform_comments) AS platform_comments FROM themes t JOIN members m USING(member_id) "
            f"LEFT JOIN member_platforms mp ON mp.member_id = t.member_id AND mp.platform = t.platform "
            f"WHERE {' AND '.join(where)} GROUP BY t.member_id, t.platform, m.name_en, m.party, m.member_state_name "
            f"HAVING MAX(mp.platform_comments) >= {FEW_COMMENTS}")
    every = store.q(base, params)
    rows = with_ties(store.q(f"{base} ORDER BY {col} {direction}, platform_comments DESC LIMIT {limit}", params), spec)
    desc = (f"list over comment-card themes, ordered by {col} on {', '.join(platforms_of(f))} only (share of that platform's "
            f"comments in {stance} themes; members with at least {FEW_COMMENTS} comments there)")
    used = filters_applied(f, done)
    desc += ("; filters: " + "; ".join(f"{k}={v}" for k, v in used.items())) if used else ""
    desc += f"; the data's dates: {store.data_dates()}"
    return {"target": "themes", "metric": "list", "columns": list(rows[0].keys()) if rows else [], "rows": rows, "description": desc,
            "totals": {"members": len({(r["name_en"]) for r in every})}, "shown": len(rows), "total_rows": len(every),
            "partial": len(rows) < len(every), "sql": base, "covers": {"platform": list(platforms_of(f))}, "ranked": True,
            "ranked_by": col, "ranked_on": list(platforms_of(f)), "desc": spec.get("desc", True), "dates": store.data_dates(),
            "not_applied": unapplied(f, done)}


GROUP_TOTALS = {"comments_total", "evidence_items"} | set(PLATFORM_MEASURES)


def orders_expr(name, f=None):
    if name in PLATFORM_MEASURES:
        return platform_measure(name, platforms_of(f or {}))
    return STAT_EXPR.get(name) or MEMBER_EXPR.get(name) or f"m.{name}"


# a topic count (phase 4, 1 Dec 2026): the material counted -> where its rows are and how the table names them. all = where all of
# them are counted, for the shares: the comments from their totals per day (maia-db 029: the same numbers under the same conditions),
# because reading all 12M took 27-52 s on Cloud SQL (30 Dec 2026)
TOPIC_MATERIALS = {"comments": {"target": "topic_comments", "from": "comment_text c", "text": "text_en", "noun": "comments",
                                "all": ("SUM(c.comments)", "comment_counts c")},
                   "own_posts": {"target": "topic_posts", "from": "platform_posts_search p", "text": "document", "noun": "own posts",
                                 "all": ("COUNT(*)", "platform_posts_search p")}}
TOPIC_GROUP_OF = {"ep_group": "ep_group", "member_state": "member_state_name", "party": "party", "member": "name_en"}   # member attribute


def topic_mentions_table(store, spec, f):
    """"Which EP group's commenters talk most about vaping?": per group, the comments (or the MEPs' own posts) that name any of
    the topic's words, all of the group's comments (or posts) under the same filters, and the share. The words are found as the
    word search finds them (store.words_sql: the tsv index, roots and plurals), so the count and the topic search agree. Counted
    per member (and platform) in SQL, then added up per group here: the same count through the members join read all 12M
    comments for 87 s (1 Dec 2026). Every filter goes through scope.table_sql (who, platform, period, stance)."""
    material = spec.get("material") if spec.get("material") in TOPIC_MATERIALS else "comments"
    m = TOPIC_MATERIALS[material]
    gb = spec.get("group_by") if spec.get("group_by") in (*TOPIC_GROUP_OF, "platform") else None
    words = [w for w in dict.fromkeys(spec.get("keywords") or []) if isinstance(w, str) and w.strip()]
    where, params, done = table_sql(m["target"], f)
    alias = m["from"].split()[-1]
    keys = f"{alias}.member_id::text AS member_id" + (f", {alias}.platform AS platform" if gb == "platform" else "")
    by = "1" + (", 2" if gb == "platform" else "")
    wsql, wparams = words_sql(store.pool, words, mark="?", text=f"{alias}.{m['text']}")
    cond = " AND ".join(where)
    hits_sql = f"SELECT {keys}, COUNT(*) AS n FROM {m['from']} WHERE {wsql}{' AND ' + cond if cond else ''} GROUP BY {by}"
    count, rows_of = m["all"]
    all_sql = f"SELECT {keys}, {count} AS n FROM {rows_of}{' WHERE ' + cond if cond else ''} GROUP BY {by}"
    hits = store.q(hits_sql, wparams + params) if words else []
    whole = store.q(all_sql, params)

    def group(r):
        if gb == "platform":
            return r["platform"]
        if gb is None:
            return "all"
        member = store.by_id.get(r["member_id"]) or {}
        return member.get(TOPIC_GROUP_OF[gb]) or "unknown"
    found, total = collections.Counter(), collections.Counter()
    for r in hits:
        found[group(r)] += r["n"]
    for r in whole:
        total[group(r)] += r["n"]
    noun = m["noun"]
    col_total = "all_" + noun.replace(" ", "_")
    name = gb or "all"
    every = [{name: g, "mentions": found[g], col_total: n, "share_pct": round(100 * found[g] / n, 2) if n else None}
             for g, n in total.items()]
    # a group is ordered by its share (a big group doesn't win by its size); a member by the number of mentions ("who posts most about
    # immigration": by share, an MEP with one post that names it came first, at 100%; 1 Dec 2026), the share shown with it
    every.sort(key=(lambda x: (-x["mentions"], -(x["share_pct"] or 0), str(x[name]))) if gb == "member"
               else (lambda x: (-(x["share_pct"] or 0), -x["mentions"], str(x[name]))))
    # every group, unless a number was asked for (16 Dec 2026: "which ECR MEPs post about farmers on Facebook" found 73 and showed
    # 50, the rest said to be left out; a count over members or groups is at most a few hundred short rows, and the answer leads
    # with the first)
    rows = every[:max(1, int(spec["limit"]))] if spec.get("limit") else every
    used = filters_applied(f, done)
    desc = ((f"grouped by {gb} over " if gb else "count over ") + f"{noun} containing any of: {', '.join(words) or '(no topic words)'} "
            f"(each word with its plural, as the word search finds them; the relevance check that topic searches use is not applied); "
            f"mentions = those {noun}, {col_total} = all their {noun} under the same filters, share_pct = mentions / {col_total}"
            + (", ordered by mentions" if gb == "member" else ", ordered by share_pct" if gb else "")
            + ("; filters: " + "; ".join(f"{k}={v}" for k, v in used.items()) if used else "; all members"))
    period = period_of(f)
    if period:
        desc += f"; dated {period[0] or 'the start'} to {period[1] or 'the end'}" if "date" in done else "; covers all dates, not only the period asked about"
    desc += f"; the data's dates: {store.data_dates()}" if "date" not in done else ""
    totals = {"mentions": sum(found.values()), col_total: sum(total.values())}
    return {"target": "topic_mentions", "metric": "count", "columns": list(rows[0].keys()) if rows else [], "rows": rows,
            "description": desc, "totals": totals, "shown": len(rows), "total_rows": len(every), "partial": len(rows) < len(every),
            "sql": f"{hits_sql};\n{all_sql}", "covers": {"platform": platforms_of(f) if "platform" in done else "all",
                                                         "period": period if "date" in done else "all"},
            "ranked": bool(gb), "not_applied": unapplied(f, done)}


def run_table(store, spec, f):
    """_run_table, and for a votes table limited to one position, how the same MEPs voted in all: "why did every EPP MEP vote
    against …?" listed the against votes and never said that not all did (h-premise-04, 2 Dec 2026). Whatever position the
    reading chose, the answer sees every position of the same group."""
    t = _run_table(store, spec, f)
    if (spec or {}).get("target") == "votes" and (spec or {}).get("vote_position") and t and "description" in t:
        whole = _run_table(store, {**spec, "vote_position": None, "group_by": "position", "metric": "count", "order_by": None}, f)
        counts = collections.Counter()
        for r in (whole or {}).get("rows") or []:
            counts[r.get("position")] += r.get("n") or 0
        if counts:
            t["description"] += ("; ALL POSITIONS of these MEPs on the same vote(s), for context: "
                                 + ", ".join(f"{p} {n}" for p, n in counts.most_common()))
    return t


def _run_table(store, spec, f):
    spec = dict(spec or {})
    if spec.get("target") == "topic_mentions":
        return topic_mentions_table(store, spec, f)
    if spec.get("metric") == "list" and spec.get("order_by") in STANCE_PCT and platforms_of(f):
        return platform_stance_table(store, spec, f)
    target = spec.get("target") if spec.get("target") in TARGETS else "members"
    metric = spec.get("metric") if spec.get("metric") in ("count", "list", "sum", "avg") else "count"
    target = table_target(store, target, f)   # make the table fit the question, whatever the router picked
    # more member measures beside each MEP of a list ("for each, their share of critical comments and their evidence"): a list
    # showed only the one it was ranked by, and the answer said the rest was "not shown" (c-shape-02, 30 Nov)
    # (a share is shown with the comments it is a share of: a Commissioner led "most criticised" with 100% of 439; 30 Dec 2026)
    share_of = ["comments_total"] if target == "members" and metric == "list" and spec.get("order_by") in STANCE_PCT else []
    also = [k for k in dict.fromkeys([*share_of, *(spec.get("also_show") or [])]) if k in MEMBER_STATS and k != spec.get("order_by")]
    # an average of a member measure, per group or over all ("do women get more criticism than men?", "EPP or S&D?"): each MEP
    # counts once, and how many have a value is said. Only over MEPs: over votes or evidence rows an MEP would count once per row
    # (and the vote's own filters would be lost), so those stay counts (gender-01, 30 Nov)
    measures = [k for k in dict.fromkeys([spec.get("order_by")] + also) if k in MEMBER_STATS] if metric == "avg" else []
    averaged = metric == "avg" and target == "members" and bool(measures)
    if metric == "avg" and not averaged:   # a count of those rows, without the measure (with it, the rule below made it a list of MEPs)
        metric, spec["order_by"] = "count", None
    if target == "evidence" and spec.get("order_by") == "evidence_items" and metric == "list":
        spec["group_by"] = "member"   # ranking evidence means counting it per member
    if (target, spec.get("order_by")) in OWN_MEASURE:
        # the member column that sums up THIS table (themes -> comments_total): rank by the table's own measure and keep its
        # filters. Switching to the members table here lost them (KAI: "how many received money, list names and amounts" gave all 465)
        spec["order_by"] = OWN_MEASURE[(target, spec["order_by"])]
    # a COUNT per group ranks by its count: "which member state has the most MEPs with strong ties?" came with order_by tie_score
    # (or evidence_items) and was turned into a list of members, its grouping dropped, or summed a column that was no longer
    # there (SUM(m.None)) (facts-04, 27 Nov). The member-measure and per-group-total rules below are for lists and sums
    counted_groups = metric == "count" and spec.get("group_by") and target == "members"
    if counted_groups and spec.get("order_by") in MEMBER_STATS:
        spec["order_by"] = None
    per_group = (spec.get("group_by") in ("party", "ep_group", "member_state") and spec.get("order_by") in GROUP_TOTALS
                 and not counted_groups and not averaged)
    if spec.get("order_by") in MEMBER_STATS and (target != "members" or spec.get("group_by")) and not per_group and not counted_groups \
            and not averaged:
        target, metric = "members", "list"   # "most Instagram followers": rank the members table by that column
        spec["group_by"] = None
    t = TARGETS[target]
    if per_group:   # "which party has the most followers?": a total per party, not a list of members
        target, metric = "members", "list"
        t = {**TARGETS["members"], "sum": orders_expr(spec["order_by"], f), "sum_name": spec["order_by"]}
    limit = max(1, int(spec.get("limit") or 50) if spec.get("whole") else min(int(spec.get("limit") or 50), 100))
    # the measure a list ranks by, or an average averages: a stance asked with its own measure ("more criticised" + pct_critical) is
    # that measure, not a filter the members table can't take (an average was refused and searched as material, 30 Nov)
    ranked_by = spec.get("order_by") if metric in ("list", "avg") else None
    # every filter is applied there, and recorded. measure: what a sum or a ranking is computed from (a count ignores its order_by)
    if target == "votes":   # which votes the table counts: the spec's (router.py), for this table only
        f = {**f, "vote_files": spec.get("vote_files") or [], "vote_part": spec.get("vote_part"), "vote_position": spec.get("vote_position")}
    where, params, done = table_sql(target, f, ranked_by, measure=spec.get("order_by") if metric in ("sum", "list") else None)
    period = period_of(f)
    dated = "date" in done and target in ("evidence", "votes")   # the rows themselves have dates
    with_stats, stats_params = evidence_stats(f)

    def q(sql, values=()):   # rankings count evidence under the same filters (the WITH clause), every query the same way
        return store.q(with_stats + sql, stats_params + list(values))
    wsql = f" WHERE {' AND '.join(where)}" if where else ""
    groups = {**{k: MEMBER_EXPR[k] for k in WHO_COLUMNS}, **t["group"]}
    orders = {**{k: v for k, v in MEMBER_EXPR.items() if k not in WHO_COLUMNS}, **STAT_EXPR, **t["order"],
              **{k: platform_measure(k, platforms_of(f)) for k in PLATFORM_MEASURES}}   # over the chosen platforms
    g, per_member = groups.get(spec.get("group_by")), None
    # the groupings after the first (the reading's group_by is a list, 7 Dec 2026): "for each EP group, the number with industry
    # ties, with tobacco-control, met only" is a count per group AND per category. With one grouping the categories became one
    # filter and one merged number per group (c-long-02, 4 Dec). Every combination is a row; none is cut (the limit grows to them)
    more = [(k, groups[k]) for k in dict.fromkeys(spec.get("then_by") or []) if k in groups and k != spec.get("group_by")
            # (a vote table grouped by who already counts each position: position as a further grouping would come twice)
            and not (target == "votes" and k == "position" and spec.get("group_by") in WHO_COLUMNS)] if g else []
    more_cols = [f"{e} AS {k}" for k, e in more]
    more_by = "".join(f", {e}" for _, e in more)
    o = orders.get(spec.get("order_by"))
    direction = "DESC" if spec.get("desc", True) else "ASC"

    undated = 0
    if dated:   # (the period is always the last condition)
        date_col = {"evidence": "e.date", "votes": "v.date"}[target]
        no_date = where[:-1] + [f"COALESCE({date_col}, '') = ''"]
        undated = q(f"SELECT COUNT(*) AS n FROM {t['from']} WHERE {' AND '.join(no_date)}", params[:-2])[0]["n"]
    sum_name = t.get("sum_name", "total")
    # exact totals with the same filters: the headline numbers the LLM must use (it never adds up rows itself)
    noun = {"members": "members", "evidence": "records", "themes": "themes", "votes": "votes"}.get(target, "rows")
    tot_cols = [f"COUNT(*) AS {noun}"] + (["COUNT(DISTINCT m.member_id) AS members"] if target != "members" else []) + \
               ([f"SUM({t['sum']}) AS {sum_name}"] if t["sum"] else [])
    totals = q(f"SELECT {', '.join(tot_cols)} FROM {t['from']}{wsql}", params)[0]

    desc_note, averages = "", {}
    if averaged:
        avg_cols = [c for k in measures for c in (f"ROUND(AVG({orders_expr(k, f)})::numeric, 1) AS avg_{k}", f"COUNT({orders_expr(k, f)}) AS with_{k}")]
        if g:
            gb = spec["group_by"]
            order = f"avg_{measures[0]} {direction} NULLS LAST" if spec.get("ranked") else f"members {direction}"
            total_rows = q(f"SELECT COUNT(*) AS k FROM (SELECT 1 FROM {t['from']}{wsql} GROUP BY {g}{more_by}) x", params)[0]["k"]
            if more:
                limit, order = max(limit, total_rows), f"{g}{more_by}, {order}"
            sql = (f"SELECT {', '.join([f'{g} AS {gb}'] + more_cols)}, COUNT(*) AS members, {', '.join(avg_cols)} FROM {t['from']}{wsql} "
                   f"GROUP BY {g}{more_by} ORDER BY {order} LIMIT {limit}")
        else:
            sql, total_rows = f"SELECT COUNT(*) AS members, {', '.join(avg_cols)} FROM {t['from']}{wsql}", 1
        rows = q(sql, params)
        desc_note = (f" (average per MEP of {', '.join(measures)}: each MEP counts once; with_<measure> = the MEPs who have a value, "
                     f"the others are left out of that average)")
    elif g:   # grouped: always one aggregated row per group (count + members + sum), for lists too
        gb = spec["group_by"]
        cols = [f"{g} AS {gb}"] + more_cols + ["COUNT(*) AS n"] + \
               (["COUNT(DISTINCT m.member_id) AS members"] if target != "members" and gb != "member" else []) + \
               ([f"SUM({t['sum']}) AS {sum_name}"] if t["sum"] else [])
        if gb in ("party", "ep_group", "member_state"):   # the group's size, so "4 of 4 members" can be said: big groups win raw counts
            g2 = g.replace("m.", "m2.")
            cols.append(f"(SELECT COUNT(*) FROM members m2 WHERE {g2} = {g}) AS all_members")
        order = sum_name if t["sum"] and metric in ("sum", "list") else "n"
        # the records of each member, ranked ("who has the most tobacco evidence?"): shown as a ranking of members too (main.member_list)
        per_member = order if gb == "member" and metric == "list" and spec.get("ranked") and target in ("evidence", "themes") and not more else None
        total_rows = q(f"SELECT COUNT(*) AS k FROM (SELECT 1 FROM {t['from']}{wsql} GROUP BY {g}{more_by}) x", params)[0]["k"]
        if more:   # every combination shown, each group's rows together
            limit = max(limit, total_rows)
            sql = f"SELECT {', '.join(cols)} FROM {t['from']}{wsql} GROUP BY {g}{more_by} ORDER BY {g}, {', '.join(e for _, e in more)}, n DESC LIMIT {limit}"
        else:
            sql = f"SELECT {', '.join(cols)} FROM {t['from']}{wsql} GROUP BY {g} ORDER BY {order} {direction} LIMIT {LIST_MAX if per_member and spec.get('ties') else limit}"
        many_files = target == "votes" and len([x for x in f.get("vote_files") or [] if x]) != 1
        if target == "votes" and gb in WHO_COLUMNS:
            # votes per group are per position too: "which groups voted against?" got one number per group, for and against
            # added together (s-long-01, s-long-05, 28 Nov). Per any who-grouping (9 Dec 2026): per member it was "1 vote" each,
            # without the position, so "how each voted" had no answer
            cols.insert(1 + len(more), "v.position AS position")
            by, first = f"{g}{more_by}, v.position", f"{g}{more_by}"
            if many_files:   # and per file when the question covers several: never two files' votes added together
                cols.insert(1, "split_part(v.file, ' — ', 1) AS vote_file")
                by, first = f"split_part(v.file, ' — ', 1), {by}", f"split_part(v.file, ' — ', 1), {g}"
            sql = f"SELECT {', '.join(cols)} FROM {t['from']}{wsql} GROUP BY {by} ORDER BY {first}, n DESC LIMIT {max(limit, 300, total_rows * 4)}"
        elif target == "votes" and gb == "position" and many_files:
            # "how did MEPs vote on the excise directive?" names two files: their final votes were added into one table (28 Nov)
            cols.insert(0, "split_part(v.file, ' — ', 1) AS vote_file")
            sql = (f"SELECT {', '.join(cols)} FROM {t['from']}{wsql} GROUP BY split_part(v.file, ' — ', 1), {g}{more_by} "
                   f"ORDER BY split_part(v.file, ' — ', 1), n DESC LIMIT {max(limit, 60, total_rows * 4)}")
        rows = with_ties(q(sql, params), spec, per_member) if per_member else q(sql, params)
    elif metric == "list":
        cols = list(t["list"]) + ([f"{o} AS {spec['order_by']}"] if o and o not in t["list"] else []) + \
            [f"{orders_expr(k, f)} AS {k}" for k in also]
        if o and spec.get("order_by") not in TIE_STATS:
            # a ranking ranks only rows that have the value: NULLs sorted first (KAI, SQLite) made "who is the least criticised" list members
            # whose comments were never analysed (19 Nov). The rows left out are counted and said; the tie measures have their own rule
            missing = q(f"SELECT COUNT(*) AS n FROM {t['from']}{wsql}{' AND' if wsql else ' WHERE'} {o} IS NULL", params)[0]["n"]
            if missing:
                where.append(f"{o} IS NOT NULL")
                wsql = f" WHERE {' AND '.join(where)}"
                totals = q(f"SELECT {', '.join(tot_cols)} FROM {t['from']}{wsql}", params)[0]
                have = q(f"SELECT COUNT(*) AS n FROM {t['from']}{wsql}", params)[0]["n"]
                # nobody in scope has the value (follower counts: none in the EU data for any MEP): a limit of the data, said as one,
                # never "the table returned no Spanish MEPs" (rp-07, 1 Dec 2026)
                desc_note = (f" (only rows with a value for {spec['order_by']}: {missing} without one are left out)" if have else
                             f". LIMIT: the data holds no {spec['order_by']} for any of these {missing} MEPs, so MAIA can't rank or list "
                             f"them by it")
        searched_none = 0
        if target == "members" and spec.get("order_by") in TIE_STATS:
            # rank only members WITH evidence: "Not searched, nothing on file" is unknown, not "no ties", and a searched member with
            # none has nothing to rank by. Ranking every known member gave 375 rows, 300 of them zeros, all in the sources table
            # ("who would be swayed …", 27 Nov). Those searched with none are counted and said
            has_ev = "EXISTS (SELECT 1 FROM evidence e3 WHERE e3.member_id = m.member_id)"
            searched_none = q(f"SELECT COUNT(*) AS n FROM {t['from']}{wsql}{' AND' if wsql else ' WHERE'} m.tobacco_searched AND NOT {has_ev}",
                              params)[0]["n"]
            where.append(has_ev)
            wsql = f" WHERE {' AND '.join(where)}"
            totals = q(f"SELECT {', '.join(tot_cols)} FROM {t['from']}{wsql}", params)[0]
            cols += [f"{STAT_EXPR[k]} AS {k}" for k in ("industry_evidence", "control_evidence") if k != spec["order_by"]]
            if spec["order_by"] == "tie_score":
                o = f"{o} {direction}, {STAT_EXPR['control_evidence']} {'ASC' if direction == 'DESC' else 'DESC'}"
                direction = ""
        default = t.get("default_order") or "m.people_index ASC"
        sql = f"SELECT {', '.join(cols)} FROM {t['from']}{wsql} ORDER BY {(o + ' ' + direction) if o else default} LIMIT {LIST_MAX if spec.get('ties') else limit}"
        if target == "members" and spec.get("order_by") in TIE_STATS:
            desc_note = (" (members with tobacco evidence"
                         + (f"; {searched_none} more were searched for tobacco ties and have none" if searched_none else "") + ")")
        total_rows = totals[noun]
        rows = with_ties(q(sql, params), spec)
        if spec.get("with_average") and target == "members":   # the average asked with the ranking (shape.table): over everyone, not the rows shown
            avg_of = [k for k in dict.fromkeys([spec.get("order_by")] + also) if k in MEMBER_STATS]
            got = q("SELECT " + ", ".join(f"ROUND(AVG({orders_expr(k, f)})::numeric, 1) AS {k}, COUNT({orders_expr(k, f)}) AS with_{k}" for k in avg_of)
                    + f" FROM {t['from']}{wsql}", params)[0] if avg_of else {}
            averages = {k: {"average": float(got[k]), "members": got[f"with_{k}"]} for k in avg_of if got[k] is not None}
            desc_note += "".join(f"; AVERAGE of {k} over all {a['members']} MEPs who have a value: {a['average']}" for k, a in averages.items())
    else:   # count / sum without a group: the totals are the answer
        sql, rows, total_rows = f"SELECT {', '.join(tot_cols)} FROM {t['from']}{wsql}", [totals], 1
        if target == "members" and 0 < (totals.get("members") or 0) <= COUNT_LISTS_MAX:
            # a short count also says WHO ("33 LDP members with strong ties": which?), so the answer can name them and a
            # follow-up ("tell me more about those members") has the list to refer to; the totals line stays the count
            sql = (f"SELECT {', '.join(list(t['list']) + [f'{orders_expr(k, f)} AS {k}' for k in also])} FROM {t['from']}{wsql} "
                   f"ORDER BY {t.get('default_order') or 'm.people_index ASC'}")
            rows = q(sql, params)
            total_rows = len(rows)
        elif target in ("evidence", "votes") and 0 < (totals.get("members") or 0) <= COUNT_LISTS_MAX:
            # the same for counts over records ("how many members met the industry": the distinct members)
            sql = (f"SELECT m.name_en, m.party, m.member_state_name AS member_state FROM {t['from']}{wsql} "
                   f"GROUP BY m.name_en, m.party, m.member_state_name, m.people_index ORDER BY m.people_index ASC")
            rows = q(sql, params)
            total_rows = len(rows)
    columns = list(rows[0].keys()) if rows else []
    used = filters_applied(f, done)
    desc = (f"{'grouped by ' + ', '.join([spec['group_by']] + [k for k, _ in more]) if g else metric} over {target}" + (", averages" if averaged and g else "")
            + (f", ordered by {spec.get('order_by')}" if o and metric == "list" and not g else "")
            + ("; filters: " + "; ".join(f"{k}={v}" for k, v in used.items()) if used else "; all members"))
    desc += desc_note
    cap = INST.get("comments_cap_per_platform")
    capped = [r for r in rows if cap and any(r.get(k) == cap for k in ("platform_comments", "comments"))]
    if capped:
        # the comment analysis keeps at most this many comments per MEP and platform: "who gets the most Facebook comments?" was
        # three MEPs tied at 50,000 (s-x02, 28 Nov). Their real numbers are higher and unknown here
        desc += (f"; {len(capped)} of these rows are at the analysis cap of {cap:,} comments per MEP and platform: their real "
                 "counts are higher and can't be ranked against each other")
    if metric == "list" and spec.get("order_by") == "comments_total" and not spec.get("desc", True) and rows \
            and (total_rows <= len(rows) or spec.get("ties")):   # (a ranking's top holds the lowest, and all who are level with it)
        low = min((r.get("comments_total") or 0) for r in rows)
        # the fewest first: say what the bottom is, so "which have no analysed comments?" can be answered "none" (h-neg-02)
        desc += (f"; every MEP in this table has at least {low:,} analysed comments" if low > 0 else
                 f"; {sum(1 for r in rows if not r.get('comments_total'))} of them have no analysed comments")
    if period:
        desc += (f"; dated {period[0] or 'the start'} to {period[1] or 'the end'}" + (f" ({undated} records with no date left out)" if undated else "")
                 if "date" in done else "; covers all dates, not only the period asked about")
    # activity is counted over the data's own dates: said with every such number (30 Dec 2026: "the figures do not show a reporting period")
    dates = store.data_dates() if ACTIVITY & ({spec.get("order_by"), *also, *measures} | set(columns)) else None
    if dates:
        desc += f"; the data's dates: {dates}"
    # a table grouped by several things also carries each grouping's own totals (8 Dec 2026): grouped by EP group AND member state,
    # c-brief-01's vote table had no total per EP group, and the answer couldn't say which group voted against most. Exact, the same
    # filters; per position too for votes (as the combined rows are)
    by_each = {}
    if g and more and not averaged:
        per_pos = target == "votes" and "v.position AS position" in cols
        for k, e in [(spec["group_by"], g)] + more:
            pos_col, pos_by = (", v.position AS position", ", v.position") if per_pos else ("", "")
            by_each[k] = q(f"SELECT {e} AS {k}{pos_col}, COUNT(*) AS n FROM {t['from']}{wsql} GROUP BY {e}{pos_by} "
                           f"ORDER BY {e}{pos_by}, n DESC", params)
    return {"target": target, "metric": metric, "columns": columns, "rows": rows, "description": desc, "totals": totals, "by_each": by_each,
            "shown": len(rows), "total_rows": total_rows, "partial": len(rows) < total_rows, "sql": with_stats + sql,
            "covers": {"platform": platforms_of(f) if "platform" in done and target == "member_platforms" else "all",
                       "period": period if "date" in done else "all"},
            "ranked": metric == "list" and not g and bool(o), "ranked_by": per_member if g else spec.get("order_by") if metric == "list" and o else None,
            "ranked_on": platforms_of(f) if spec.get("order_by") in PLATFORM_MEASURES else None, "desc": spec.get("desc", True), "dates": dates,
            "averages": averages, "not_applied": unapplied(f, done)}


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
    posts = "; ".join(r["post"] for r in store.q("SELECT post FROM posts WHERE member_id = ?", (mid,)))
    lines = [f"Member record: {m['name_en']} · {m['ep_group'] or 'no EP group'} · national party {m['party'] or '—'} · "
             f"{m['member_state_name']}",
             f"Profile: age {m.get('age') or '—'}, {m.get('gender') or ''}" + (f"; elected {m['terms']} times" if m.get("terms") else ""),
             f"Background: {m.get('background') or '—'}",
             f"Leadership posts in the Parliament: {posts or '—'}",
             f"Committees: {m.get('committees') or '—'}"]
    if store.role != "mep":   # a Commissioner's (roles.py): no EP group, posts in the Parliament or committees
        lines[0] = f"Commissioner's record: {m['name_en']} · {posts or '—'} · from {m['member_state_name']}"
        lines[1] += f"; European party {m['ep_group'] or '—'}, national party {m['party'] or '—'}"
        lines = lines[:3]
    if allow("tobacco_summary"):
        lines.append(f"Tobacco (dashboard category): {m.get('tobacco_seat')}; tobacco evidence items: {m.get('tobacco_evidence_items') or 0}; "
                     + ("searched for tobacco ties" if m.get("tobacco_searched") else
                        "not searched for tobacco ties (no evidence on file means not searched, not no ties)"))
    if short:
        return {"kind": "member", "id": mid, "text": "\n".join(lines),
                "md": {"member_id": mid, "name_en": m["name_en"], "name_ja": "", "evidence_ids": []}}
    if allow("followers"):   # one row per platform (platform_stats, the whole period)
        fol = [f"{r['platform']} " + (f"{r['followers']:,} followers / " if r["followers"] else "") + f"{r['posts'] or 0} posts"
               + (f", {r['reactions']:,} reactions" if r["reactions"] else "")
               for r in platform_rows(f, store.q("SELECT platform, followers, posts, reactions FROM platform_stats "
                                                 "WHERE member_id = ? AND period = 'all' ORDER BY platform", (mid,)))
               if r["followers"] or r["posts"]]
        if fol:
            lines.append("Social media (the whole period): " + "; ".join(fol))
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
    votes = read_votes(store, f, mid)
    if votes:
        lines.append(f"Votes on tobacco files ({len(votes)}): " + "; ".join(f"{v['date']} {v['file']}: {v['position']}" for v in votes[:8])
                     + (f"; … {len(votes) - 8} more" if len(votes) > 8 else ""))
    elif store.role == "mep" and record_allows(f, "votes") and m.get("member_state_name") not in INST["searched_countries"]:
        lines.append("Votes on tobacco files: not collected for this member's country (only MEPs from the searched countries).")
    evidence_ids = []
    if with_evidence:
        rows = [e for e in read_evidence(store, f, [mid], by="date") if e["chroma_id"] not in skip_evidence]
        for e in rows[:EVIDENCE_LINES]:
            evidence_ids.append(e["chroma_id"])
            lines.append(f"Tobacco {e['point_type']}: {e['evidence_type']} · {e['tobacco_side']} · {e['strength'] or ''} · {e['date'] or ''}")
        if len(rows) > EVIDENCE_LINES:
            lines.append(f"(Evidence: {EVIDENCE_LINES} of {len(rows)} shown, the most recent; there is more than this record lists.)")
    return {"kind": "member", "id": mid, "text": "\n".join(lines),
            "md": {"member_id": mid, "name_en": m["name_en"], "name_ja": "", "evidence_ids": evidence_ids,
                   "votes": len(votes)}}   # (main.covered: the record answers a question about how they voted)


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
    tobacco_table = route.get("about_tobacco") or t.get("order_by") in TOBACCO_ORDER or t.get("target") == "evidence" \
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
        self.text_sources = text_sources_for(scope, TEXT_SOURCES)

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
# the dashboard's two windows (2_dashboard/build_map.py windows_cfg): the first 3 months of the data and the last 3 months
CHANGE_MIN = 30      # comments a member needs in EACH period for their shares to be listed (fewer: counted in the totals only)
CHANGE_ROWS = 20
CHANGE_STANCES = ("critical", "supportive", "mixed", "neutral")


def dashboard_periods(store):
    """(first 3 months, last 3 months) of the comments, as the dashboard computes its two windows (90 and 91 days)."""
    r = store.q("SELECT MIN(day) AS a, MAX(day) AS b FROM comment_days WHERE day <> ''")[0]
    if not r["a"]:
        return None
    return (r["a"], min(r["b"], _shift(r["a"], 90))), (max(r["a"], _shift(r["b"], -91)), r["b"])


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
    dash = dashboard_periods(store) or ((first, first), (last, last))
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
    first3, last3 = dashboard_periods(store) or ((None, None), (None, None))
    names = {tuple(first3): "the first 3 months of the data", tuple(last3): "the last 3 months"}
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
               f"{' WHERE ' + ' AND '.join(where) if where else ''} GROUP BY m.member_id, m.name_en, m.party")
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
                    f"{' WHERE ' + ' AND '.join(where) if where else ''} GROUP BY cd.theme_key, cd.member_id, t.label, t.platform, "
                    f"t.stance, m.name_en")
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
        # posts and reactions per week (weekly_activity rows, every platform): the same two periods as the comments. KAI had them
        # for the dashboard's two periods only, as columns
        mw, mp, md = table_sql("members", f)
        plats = [p for p in PLATFORM_NAMES.values() if p in (platforms_of(f) or PLATFORM_NAMES.values())]
        sel = [f"SUM(CASE WHEN wa.week_start BETWEEN ? AND ? THEN wa.{k} ELSE 0 END) AS {k}_{p}"
               for p, per in (("a", a), ("b", b)) for k in ("posts", "reactions")]
        sp = [x for per in (a, b) for _ in ("posts", "reactions") for x in per]
        cond = mw + [f"wa.platform IN ({','.join('?' * len(plats))})"]
        got = [r for r in store.q(f"SELECT m.member_id, m.name_en, m.party, {', '.join(sel)} FROM weekly_activity wa JOIN members m "
                                  f"USING(member_id) WHERE {' AND '.join(cond)} GROUP BY m.member_id, m.name_en, m.party",
                                  sp + mp + plats)
               if r["posts_a"] or r["posts_b"]]
        done |= md | ({"platform"} if platforms_of(f) else set())
        sums = {k: sum(r[k] or 0 for r in got) for k in ("posts_a", "posts_b", "reactions_a", "reactions_b")}
        totals.update({"members_with_posts": len(got), **sums,
                       "posts_per_week_a": _per_week(sums["posts_a"], a), "posts_per_week_b": _per_week(sums["posts_b"], b),
                       "reactions_per_week_a": _per_week(sums["reactions_a"], a),
                       "reactions_per_week_b": _per_week(sums["reactions_b"], b)})
        for r in got:
            members.setdefault(r["member_id"], {"name_en": r["name_en"], "party": r["party"]}).update(
                {k: r[k] for k in ("posts_a", "posts_b", "reactions_a", "reactions_b")})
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
        worded = spec.get("stance") if spec.get("stance") in ("critical", "supportive") else None   # (router: the reading's change.stance)
        stance = asked[0] if len(asked) == 1 else worded or "critical"
        pick = ranked([r for r in members.values() if r.get("_enough")], lambda r: r.get(f"{stance}_change_pts") or 0)
        rule = f"the members whose {stance} share {verb} (at least {CHANGE_MIN} comments in each period; the first row is the largest)"
    elif "comments" in measures:
        pick = ranked([r for r in members.values() if "comments_a" in r], lambda r: r["comments_per_week_b"] - r["comments_per_week_a"])
        rule = f"the members whose comments per week {verb} (the first row is the largest)"
    else:
        pick = ranked(list(members.values()), lambda r: _per_week(r.get("reactions_b") or 0, b) - _per_week(r.get("reactions_a") or 0, a))
        rule = f"the members whose reactions per week {verb} (the first row is the largest)"
    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in pick[:CHANGE_ROWS]]
    columns = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{c: r.get(c) for c in columns} for r in rows]
    desc = (f"change over time: period A {label(a)}, period B {label(b)}"
            + (" (the dashboard's two windows: the first and the last 3 months of the data)" if dashboard else "")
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
    spec = ctx.route.get("table")
    if (spec or {}).get("target") == "topic_mentions" and not spec.get("keywords"):
        spec = {**spec, "keywords": ctx.route.get("topic_keywords") or []}   # a reading's own topic count: the route's topic words
    res["table"] = run_table(store, spec, ctx.f)
    if wants_listed_evidence(ctx.route, res["table"], ctx.f):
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
def _topic_count(c):
    """A topic count (route table target topic_mentions, phase 4): the material it counts ("comments" or "own_posts"), else None.
    The table is the answer; what was written on the topic comes with it as examples, from that material: the commenters' comments
    (the topic search) or the MEPs' own posts and post topics (own_posts). Without them "who posts most about immigration on
    Facebook?" had numbers and no post (router_cases shapes and topics, 1 Dec 2026)."""
    t = c.route.get("table") or {}
    if t.get("target") != "topic_mentions" or not c.route.get("topic_keywords"):
        return None
    return t.get("material") if t.get("material") in ("comments", "own_posts") else "comments"


def _is_topic(c):
    # members' own words (router own_words) are their tobacco records and, in MAIA, their own posts: the topic search reads those
    texts = {"comments", "comment_cards"} | ({"tobacco", "posts"} if c.route.get("own_words") else set())
    return bool(c.route.get("topic_keywords")) and c.qt in TOPIC_TYPES and bool(texts & set(c.text_sources))


async def _text_topic(c, emb):
    # a question with a topic: everything on it, with exact counts (no top-k, no per-theme / per-member caps). Under a topic count
    # (_topic_count) the count's table is the answer and stays shown: this search only adds the comments on the topic as examples
    counted = (c.res.get("table") or {}).get("target") == "topic_mentions"
    cards, comments, table = await topic_overview(c.store, emb, c.f, c.ids, c.text_sources, c.route["topic_keywords"],
                                                  c.route.get("standalone_question") or "", own_words=bool(c.route.get("own_words")),
                                                  anchor=TOBACCO_ANCHOR if c.route.get("about_tobacco") else None)
    if table.get("relevance"):
        c.res["timings"]["relevance"] = table["relevance"]["ms"]
    if table.get("not_checked"):
        c.res["not_checked"] = True
    c.res["stakeholders"] = table.pop("stakeholders")
    c.res["overview"] = not counted
    if c.route.get("own_words") and not c.route.get("about_tobacco") and "description" in table:   # (none when the check didn't finish)
        table["description"] += (". LIMIT: members' own words in this data are their tobacco records (plenary speeches, meetings, "
                                 f"news, statements) and their own posts on {OWN_POST_WORDS}: the topic appears only where they wrote about it")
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
    if comments and TOBACCO_ANCHOR is not None:
        # the comments the meaning search adds keep the topic search's anchor: tobacco in the comment, its theme or the post it was
        # written under. A question on vapes brought "Are you an MEP?" and the like (s-y05, 30 Nov)
        rows = {p["id"]: {"text_en": p["text"], "text_original": p["md"].get("text_original"), "theme_key": p["md"].get("theme_key")} for p in comments}
        kept = _anchored(c.store, rows, TOBACCO_ANCHOR)
        note_cut("tobacco anchor on a tobacco position's comments", len(comments), len(kept), "tobacco")
        comments = [p for p in comments if p["id"] in kept]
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
                                         f"ORDER BY {stance_first(f)}share DESC LIMIT {int(k)}", params)]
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
    pts = [pt for b, pts in (("public_record", ("evidence", "plenary")), ("commenters", ("praised", "criticised", "posts_about", "theme")))
           if b in branches for pt in pts]
    cards = []
    for mid in c.named:   # each named member's own points: the closest few overall could all be one member's
        for pt in pts:
            cards += keep_items(c.f, _query(c.store, CARDS, emb, card_where(c.f, [mid], branches, [pt]), 6 if fetch_wider(c.f) else 2), ("platform", "period"))[:2]
    comments = _examples_each(c.store, emb, c.f, c.named, max_themes=4, per_theme=1) if "comments" in c.text_sources and c.named else []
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
    (_is_topic, _text_topic),
    (lambda c: _topic_count(c) == "comments" and bool({"comments", "comment_cards"} & set(c.text_sources)), _text_topic),
    (lambda c: c.qt == "tobacco_position", _text_tobacco),
    (lambda c: c.qt in ("count_rank", "member_facts") and "facts" in c.scope.sources, _text_sql_only),
    (lambda c: c.qt == "public_opinion", _text_opinion),
    (lambda c: c.qt == "comment_examples", _text_examples),
    (lambda c: c.qt == "compare", _text_compare),
    (lambda c: c.qt == "overview" and c.named, _text_member_overview),
    (lambda c: c.qt == "change_over_time", _text_change),
    (lambda c: True, _text_default),
]


# ---------------------------------------------------------------- background: the countries in question and checked notes (24 Nov)
COUNTRIES_MAX = 3   # more countries than this: their facts would crowd out the material
POLITICS = ("politics", "languages")
TOBACCO_SECTIONS = ("laws", "tobacco_bodies", "tobacco_regions", "product_words")
EU_TOBACCO = ("primacy", "tpd", "room_to_go_further", "tpd_revision", "excise", "nicotine_pouches", "snus")


def background(ctx):
    """The researched facts of the member states the question is about (the named MEPs' countries, or the member-state filter):
    their politics always, their tobacco laws, bodies and regions when the question is about tobacco, and then also how EU law and
    national law relate (the EU row). Plus the hand-written edge cases for the MEPs in scope or the question's words. Background
    for the answer, never an MEP's position (prompts.SYSTEM)."""
    st, f, route = ctx.store, ctx.f, ctx.route
    if "facts" not in ctx.scope.sources:   # "Search in" is a hard limit: the background is part of Member facts
        return [], []
    states = list(f.get("member_state") or [])
    for mid in ctx.named[:NAMED_MAX]:
        name = (st.by_id.get(mid) or {}).get("member_state_name")
        if name and name not in states:
            states.append(name)
    facts = []
    if 0 < len(states) <= COUNTRIES_MAX:
        sections = POLITICS + (TOBACCO_SECTIONS if route.get("about_tobacco") else ())
        facts = st.q(f"SELECT * FROM country_facts WHERE country IN ({','.join('?' * len(states))}) "
                     f"AND section IN ({','.join('?' * len(sections))}) ORDER BY country, section, field", states + list(sections))
    if route.get("about_tobacco") and (facts or not states):
        facts += st.q(f"SELECT * FROM country_facts WHERE code = 'EU' AND field IN ({','.join('?' * len(EU_TOBACCO))}) ORDER BY field",
                      list(EU_TOBACCO))
    question = (route.get("standalone_question") or "").lower()
    ids = set(ctx.named) | (set(ctx.ids) if ctx.ids is not None and len(ctx.ids) <= 40 else set())
    notes = [n for n in st.q("SELECT * FROM edge_cases")
             if (n["member_id"] and n["member_id"] in ids) or any(t and t.lower() in question for t in n["match_terms"] or [])]
    return facts, notes


# ---------------------------------------------------------------- the MEPs' own posts (source "posts"; 24 Nov)
OWN_POSTS_EACH = 4    # a named MEP: their posts closest to the question (their platform cards come whole)
OWN_POSTS_K = 8       # nobody named: the posts closest to the question across the MEPs in scope
OWN_POSTS_WORDS = 20  # a topic: posts that contain its words, at most this many
OWN_TOPICS_K = 8      # nobody named: the post topics closest to the question (one per MEP, platform and topic; 30 Nov)
OWN_TOPICS_WORDS = 12  # a topic: post topics whose label or description contains its words, at most this many
TOPIC_POSTS = 2       # each Facebook / X post topic found: its posts closest to the question, as examples


def _cards(got):
    return [{"kind": "card", "id": i, "text": d, "md": m, "distance": None} for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]


def own_posts(ctx, emb):
    """The MEPs' own posts, their post topics and platform cards, the same way for every question type: a named MEP's platform cards
    and post topics whole (as their member card is) and their posts closest to the question; otherwise the closest posts, topics and
    cards in the scope, within the relevance band and EXTRA_MAX_DISTANCE (most MEPs have no posts here: nothing near is better than
    filler); a topic adds the posts and post topics that contain its words. A Facebook / X post topic found brings its posts closest
    to the question (LinkedIn topics have no post list). What stays is decided by the gate's rules (scope.RULES, kind "post"):
    platform, period (a topic, like a card, covers the whole period), point type, stance."""
    st, f, route = ctx.store, ctx.f, ctx.route
    if "posts" not in ctx.scope.sources or ctx.scope.ids == [] or PLATFORM_POSTS not in st.cols:
        return []
    out = []
    named = ctx.named if 0 < len(ctx.named) <= NAMED_MAX else []
    if named:
        out += _cards(st.cols[PLATFORM_CARDS].get(where=post_where(f, named)))
        if POST_TOPICS in st.cols:
            out += _cards(st.cols[POST_TOPICS].get(where=post_where(f, named)))
        for mid in named:
            out += _query(st, PLATFORM_POSTS, emb, post_where(f, [mid]), OWN_POSTS_EACH)
    else:
        near = _query(st, PLATFORM_POSTS, emb, post_where(f, ctx.ids), OWN_POSTS_K) + \
            _query(st, PLATFORM_CARDS, emb, post_where(f, ctx.ids), OWN_POSTS_K // 2) + \
            _query(st, POST_TOPICS, emb, post_where(f, ctx.ids), OWN_TOPICS_K)
        out += [p for p in relevant(sorted(near, key=lambda p: p["distance"])) if p["distance"] <= config.EXTRA_MAX_DISTANCE]
    words = route.get("topic_keywords") or []
    if words:   # every post and post topic that names the topic (whole words; the database finds candidates, the regex keeps whole words)
        rx = _kw_regex(words)
        got = st.cols[PLATFORM_POSTS].get(where=post_where(f, named or ctx.ids), where_document={"$contains_any": words},
                                          limit=5 * OWN_POSTS_WORDS)
        out += [p for p in _cards(got) if rx.search(p["text"] or "")][:OWN_POSTS_WORDS]
        if POST_TOPICS in st.cols:   # the label and description only: the record's text starts with the MEP's name and party
            got = st.cols[POST_TOPICS].get(where=post_where(f, named or ctx.ids), where_document={"$contains_any": words},
                                           limit=5 * OWN_TOPICS_WORDS)
            out += [p for p in _cards(got) if rx.search(p["text"].split("|", 2)[-1])][:OWN_TOPICS_WORDS]
    topics = [p["id"] for p in keep_items(f, out) if p["md"].get("category") == "post_topic" and p["md"].get("platform_key") != "linkedin"]
    if topics:   # each topic's posts closest to the question: what the MEP actually wrote under it
        by_topic = _query(st, PLATFORM_POSTS, emb, _and([post_where(f, named or ctx.ids), _in("topic_key", topics)]), TOPIC_POSTS * len(topics))
        each = collections.Counter()
        for p in by_topic:
            each[p["md"].get("topic_key")] += 1
            if each[p["md"].get("topic_key")] <= TOPIC_POSTS:
                out.append(p)
    seen, kept = set(), []
    for p in keep_items(f, out):
        if p["id"] not in seen:
            seen.add(p["id"])
            kept.append(p)
    return kept


# ---------------------------------------------------------------- main entry: scope -> strategies -> gate
async def retrieve(store, route, user_filters, requested_sources, ignore=(), member_from=None):
    CUTS.set([])   # this question's cuts (note_cut), returned as res["cuts"]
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
    if route.get("population_error"):
        return _finish(ctx)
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
        # what the empty scope started from: the members carried (a list on screen, the conversation's), and the who-fields that
        # emptied it, so the reply says what the list holds (answer.fixed_reply)
        res["no_members_from"] = {"members": list(scope.f.get("member_ids") or []),
                                  "fields": [k for k in ("party", "ep_group", "member_state", "tobacco_seat") if scope.f.get(k)]}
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
    if qt == "member_facts" and ctx.named and (evidence_asked(f) or route.get("about_tobacco")) \
            and {"tobacco", "facts"} & set(scope.sources) and record_allows(f, "evidence_lines"):
        # "what did the newspaper report about X": the member's evidence cards themselves (they carry the source links). Also when
        # the question is about tobacco without naming a kind of evidence: "What tobacco evidence is there on X?" read as member
        # facts had no evidence point type, and 19 of 30 MEPs got none of their evidence (dashboard_check, 27 Nov)
        # the named members INSIDE the scope (ctx.named), never the router's whole list: a ticked group / member state excludes
        # some, and their evidence was fetched and then dropped by the gate (snapshot, mx:member_facts:group:*, 27 Nov)
        got = store.cols[CARDS].get(where=card_where(f, ctx.named, ["public_record"]), include=["documents", "metadatas"])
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
    if qt not in ("count_rank", "change_over_time") or _topic_count(ctx) == "own_posts":   # the MEPs' own posts: one step for every question type
        have = {p["id"] for p in cards}
        cards += [p for p in tag(own_posts(ctx, emb), "own posts") if p["id"] not in have]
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
        items = [{"kind": "comment" if coll == COMMENTS else "card", "id": i, "text": d, "md": {**(m or {}), "earlier_answer": True}, "distance": None}
                 for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]
        # under THIS question's filters and members, as every other path: the earlier answer's evidence came back under a Facebook
        # filter it can't meet and the gate dropped 21 items ("summarise this whole conversation", h-d10, 27 Nov)
        items = [p for p in keep_items(ctx.f, items) if ctx.ids is None or p["md"].get("member_id") in ctx.ids]
        return tag(items, "earlier answer")
    res["comments"] = fetch(COMMENTS, comment_ids) + res["comments"]
    res["passages"] = fetch(CARDS, card_ids) + res["passages"]


def _finish(ctx):
    """The gate, then what the answer and the panel need: themes, the sources table, the scope (for the user and the model)."""
    store, res, scope = ctx.store, ctx.res, ctx.scope
    add_earlier_sources(ctx)
    res["cuts"] = list(CUTS.get() or [])
    res["scope_drops"] = enforce(scope, res, store)
    if res.get("query_type") != "out_of_scope" and (res["passages"] or res["comments"] or res["members"] or res.get("table")):
        res["country_facts"], res["notes"] = background(ctx)   # every path that found something: tables and records too
    res["filters_used"] = scope.f
    res["themes"] = theme_rows(store, [p["md"].get("theme_key") for p in res["comments"] + res["passages"]])
    if "stakeholders" not in res:
        res["stakeholders"] = stakeholders(store, res["comments"], res["passages"])
    else:   # the topic overview's sources table counts everything kept on the topic: it passes the same gate
        res["stakeholders"] = [s for s in res["stakeholders"] if scope.ids is None or s["member_id"] in scope.ids]
        # … plus what the answer also read that the topic's count doesn't hold: the MEPs' own posts, evidence and comments passed in
        # by other paths. An answer built on their posts had an empty sources table (c-p03, 30 Nov)
        read = {r["member_id"]: r for r in stakeholders(store, res["comments"], res["passages"])}
        for r in res["stakeholders"]:
            extra = read.pop(r["member_id"], None)
            if extra:
                for k in ("posts", "comments", "card"):
                    if extra.get(k) and not r.get(k):
                        r[k] = extra[k]
                r["evidence"] = r.get("evidence") or extra.get("evidence") or []
        res["stakeholders"] += [r for r in read.values() if scope.ids is None or r["member_id"] in scope.ids]
    if res.get("table"):
        # members a table lists are sources too: "how many LDP members have strong ties" gave the 33 nowhere on screen (the text
        # names only a few, by the rule that the sources table lists everyone, and the raw table isn't shown)
        have = {r["member_id"] for r in res["stakeholders"]}
        by_name = {m["name_en"]: m for m in store.members}
        for r in res["table"].get("rows") or []:
            m = by_name.get(r.get("name_en") or r.get("member"))
            if m and m["member_id"] not in have:
                have.add(m["member_id"])
                res["stakeholders"].append({"member_id": m["member_id"], "member": m["name_en"], "member_ja": m.get("member_state_name") or "",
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
        # their own posts on a platform asked for: checked against the whole data, so "none" is said as a fact when it is one. "what
        # about his IG?" answered "this does not mean he has no Instagram posts" while the data holds none of his (835 Facebook and
        # 26 LinkedIn posts: 2 Dec 2026). The caveat stays for those who have posts there that this search didn't bring
        plats = list(platforms_of(ctx.f))   # (the filters are read through scope.py)
        facts = []
        if missing and plats and "own_posts" in (ctx.route.get("point_type") or []):
            held = collections.defaultdict(dict)
            for r in store.q(f"SELECT member_id::text AS m, platform, COUNT(*) AS n FROM api.platform_posts_search WHERE member_id::text IN "
                             f"({','.join('?' * len(missing))}) GROUP BY 1, 2", list(missing)):
                held[r["m"]][r["platform"]] = r["n"]
            for m in list(missing):
                if not any(held[m].get(p) for p in plats):
                    other = ", ".join(f"{n:,} {p}" for p, n in sorted(held[m].items(), key=lambda x: -x[1]))
                    facts.append(f"The data holds no {' or '.join(plats)} posts by {store.by_id[m]['name_en']}"
                                 + (f" (it holds {other} posts by them)" if other else " (no own posts of theirs on any platform)") + ".")
                    missing.remove(m)
        if facts:
            res["coverage_note"] = " ".join(facts)
        if missing:
            labels = [store.by_id[mid]["name_en"] for mid in missing]
            shown = ", ".join(labels[:10]) + (f" and {len(labels)-10} more" if len(labels) > 10 else "")
            res["coverage_note"] = ((res.get("coverage_note", "") + " ") if facts else "") + (
                f"Matching source material was included for {len(named)-len(missing)} of the {len(named)} requested members. "
                f"No matching source material was included in this response for {shown}. "
                "This describes the retrieved material, not proof that nothing exists in the dataset.")
        if facts or missing:
            res["coverage"] = {"requested": len(named), "covered": len(named) - len(missing) - len(facts), "missing_member_ids": missing,
                               "note": res["coverage_note"]}
    res["scope"] = describe(scope, store, ctx.route.get("standalone_question"))
    if res.get("sources_narrowed"):
        labels = {"tobacco": "tobacco evidence", "comment_cards": "whole-period comment cards", "comments": "raw comments", "facts": "member facts"}
        res["scope"]["parts"].append({"key": None, "value": "filters excluded " + ", ".join(labels.get(x, x) for x in res["sources_narrowed"]),
                                      "origin": None, "from": None})
    res["scope_obj"] = scope
    return res
