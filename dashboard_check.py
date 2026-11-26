"""Dashboard check: does MAIA find what the dashboard shows, in single questions, follow-ups and under panel filters?

Ported from KAI's dashboard_check.py (the user's, 9 Nov 2026) on 26 Nov 2026: the scoring, the stages and the report are KAI's,
unchanged; only the cases are the EU's (political-fund payments are Japan only; prefectures are member states; EP groups and
national parties; the EU tobacco categories, worded as the router defines them). The dashboard is the ground truth, and MAIA reads
the same build (maia-db). So for questions with a dashboard answer, the right material is computed from maia-db, and the check is
whether retrieval put it in front of the answer model. No answers are written and no app code is changed: router (real AI reading)
-> retriever -> compare with the dashboard data. Reads the real data (MAIA_DATABASE_URL, maia-be/.env).

  ../.venv/bin/python dashboard_check.py                     # 15-30 MEPs per pattern (~400 questions, a few cents on OpenAI)
  ../.venv/bin/python dashboard_check.py --per-pattern 0     # every MEP (~2,000 questions, ~$1-2, slower)
  ../.venv/bin/python dashboard_check.py --reuse             # replay saved AI readings: free, measures code changes only
  ../.venv/bin/python dashboard_check.py --only conv         # only the patterns whose name starts with "conv"

Conversations run turn by turn like the panel: the history (with the "Listed under this answer" line), the memory the router returns
(known_names, pending_names, focus_members) sent back with the next question, and the "is this still about …?" pop-up answered the
way the user in that case would (counted in the "asked" column: it is not a miss, but each one is a click the user has to make).

Every miss gets the stage where it was lost:
  reading        the router didn't pick up the expected member (or kept an old one: "reading: kept ...")
  stopped early  no match, ambiguous name, unreadable date, list missing
  sources        the source holding the material wasn't searched
  gate           collected, then removed by the scope gate
  search         member and sources right, material not retrieved
  wrong number   a count that doesn't match the dashboard; "no table" when no count was made
Leaks: retrieved comment material on a platform or with a stance outside what the question or the panel asked for.
Output: reports/dashboard_check_<time>.md (summary + every miss) and .json (every turn).
"""
import argparse
import asyncio
import collections
import contextvars
import copy
import datetime
import json
import os
import random
import sys
import time

os.environ.setdefault("TOPIC_JUDGE", "0")   # no relevance AI calls: the same reading always gives the same retrieval
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

CACHE = os.path.join(HERE, "reports", "dashboard_check_cache.json")
TOP = 3
STRONG = "Industry ties · strong"
CRITICISED = ("critical", "mixed")   # "criticise" / Critical takes critical + mixed themes (scope.comment_sentiments)

# wording -> the dashboard categories it means, per the router's own definitions (router.py, tobacco_seat)
MET = "Met tobacco-industry representatives only"
COUNT_WORDINGS = [
    ("How many MEPs have strong tobacco industry ties?", [STRONG]),
    ("How many MEPs have strong ties to the tobacco industry?", [STRONG]),
    ("How many MEPs are strongly tied to the tobacco industry?", [STRONG]),
    ("Wie viele Abgeordnete haben starke Verbindungen zur Tabakindustrie?", [STRONG]),
    ("How many MEPs have some tobacco industry ties?", ["Industry ties · some"]),
    ("How many MEPs have ties to the tobacco industry?", [STRONG, "Industry ties · some"]),
    ("How many MEPs have any link to the tobacco industry?", [STRONG, "Industry ties · some", MET]),
    ("How many MEPs only met tobacco-industry representatives?", [MET]),
    ("How many MEPs have strong tobacco-control evidence?", ["Tobacco-control · strong"]),
    ("How many MEPs are strongly tobacco-control?", ["Tobacco-control · strong"]),
    ("How many MEPs have some tobacco-control evidence?", ["Tobacco-control · some"]),
    ("How many tobacco-control MEPs are there?", ["Tobacco-control · strong", "Tobacco-control · some"]),
    ("How many MEPs have a mixed stance on tobacco?", ["Mixed evidence"]),
    ("How many MEPs were searched but have no clear tobacco position?", ["Searched: unclear / no position"]),
]


def T(q, label=None, **kw):
    """One turn. label=None: a set-up turn (run, not scored). Expectations: expect (items), expect_count, must_read, must_not_read,
    platforms / stances (allowed for comment material), source (which material the expect items are)."""
    return {"q": q, "label": label, **kw}


# ---------------------------------------------------------------- the cases, from the dashboard data
def build_cases(q, name_of, per_pattern=30, seed=1):
    rnd = random.Random(seed)
    n_pick = lambda k: k if per_pattern <= 0 else min(k, per_pattern)   # noqa: E731

    def pick(ids, k=None):
        ids = sorted(ids)
        k = len(ids) if per_pattern <= 0 else min(len(ids), k or per_pattern)
        return sorted(rnd.sample(ids, k))

    def grouped(sql):
        g = collections.defaultdict(list)
        for r in q(sql):
            g[r["member_id"]].append(r)
        return g

    themes = grouped("SELECT member_id, platform, stance, theme_key, card_id, label, share FROM themes ORDER BY share DESC")
    ev = grouped("SELECT member_id, chroma_id, evidence_type FROM evidence ORDER BY chroma_id")
    com = grouped("SELECT member_id, committee FROM committees ORDER BY committee")
    seat = {r["member_id"]: r for r in q("SELECT member_id, tobacco_seat, party, ep_group, member_state_name FROM members")}

    def items(rows):
        return [{"theme_key": r["theme_key"], "card_id": r["card_id"], "label": f"{r['label']} ({r['platform']})"} for r in rows[:TOP]]

    def crit(mid, platform=None):
        return [r for r in themes[mid] if r["stance"] == "critical" and (platform is None or r["platform"] == platform)]

    def crit_or_mixed(mid, platform):
        return [r for r in themes[mid] if r["stance"] in CRITICISED and r["platform"] == platform]

    has_crit = [m for m in themes if crit(m)]
    cases = []

    def add(pattern, key, turns):
        cases.append({"id": f"{pattern}:{key}", "pattern": pattern, "turns": turns})

    # ---- single questions
    for mid in pick(has_crit):
        add("single: critical themes", mid, [T(f"What do commenters criticise {name_of(mid)} for?", "single: critical themes",
                                              must_read=[mid], expect=items(crit(mid)), source="comments")])
    for mid in pick(themes):
        pl = rnd.choice(sorted({r["platform"] for r in themes[mid]}))
        add("single: platform themes", mid, [T(f"What do {pl} commenters say about {name_of(mid)}?", "single: platform themes",
                                              must_read=[mid], expect=items([r for r in themes[mid] if r["platform"] == pl]),
                                              platforms=[pl], source="comments")])
    for mid in pick(ev):
        add("single: evidence", mid, [T(f"What tobacco evidence is there on {name_of(mid)}?", "single: evidence", must_read=[mid],
                                       expect=[{"card_id": r["chroma_id"], "label": r["evidence_type"]} for r in ev[mid]], source="evidence")])
    for mid in pick(com):
        add("single: committees", mid, [T(f"Which committees is {name_of(mid)} on?", "single: committees", must_read=[mid],
                                         expect=[{"text": r["committee"], "label": r["committee"]} for r in com[mid]], source="facts")])

    # ---- counts: the same category in different words (the definitions)
    count_of = lambda cats, where=lambda r: True: sum(1 for r in seat.values() if r["tobacco_seat"] in cats and where(r))   # noqa: E731
    for i, (question, cats) in enumerate(COUNT_WORDINGS):
        add("counts: wording", i, [T(question, "counts: wording", expect_count=[count_of(cats)])])
    for i, r in enumerate(q("SELECT ep_group, COUNT(*) AS n FROM members WHERE ep_group IS NOT NULL GROUP BY ep_group ORDER BY n DESC")):
        add("counts: EP group", i, [T(f"How many MEPs are in the {r['ep_group']} group?", "counts: EP group", expect_count=[r["n"]])])
    for i, r in enumerate(q("SELECT party, COUNT(*) AS n FROM members WHERE party IS NOT NULL GROUP BY party ORDER BY n DESC LIMIT 15")):
        add("counts: national party", i, [T(f"How many {r['party']} MEPs are there?", "counts: national party", expect_count=[r["n"]])])
    for i, r in enumerate(q("SELECT member_state_name AS ms, COUNT(*) AS n FROM members GROUP BY 1 ORDER BY n DESC")):
        add("counts: member state", i, [T(f"How many MEPs does {r['ms']} have?", "counts: member state", expect_count=[r["n"]])])

    # ---- panel filters
    for mid in pick([m for m in has_crit if len({r["platform"] for r in crit(m)}) >= 1], 20):
        pl = rnd.choice(sorted({r["platform"] for r in crit(mid)}))
        add("filter: platform", mid, [T(f"What do commenters criticise {name_of(mid)} for?", "filter: platform", filters={"platform": [pl]},
                                       must_read=[mid], expect=items(crit(mid, pl)), platforms=[pl], source="comments")])
    for mid in pick(has_crit, 20):
        add("filter: stance", mid, [T(f"What do commenters say about {name_of(mid)}?", "filter: stance", filters={"sentiment": ["critical"]},
                                     must_read=[mid], expect=items(crit(mid)), stances=list(CRITICISED), source="comments")])
    for mid in pick(has_crit, 20):
        add("filter: member box", mid, [T("What do commenters criticise this member for?", "filter: member box", filters={"member_id": [mid]},
                                         member_from="box", must_read=[mid], expect=items(crit(mid)), source="comments")])
    # the strong-ties MEPs by EP group, national party and member state, most first, plus the biggest with none: it must say 0, not
    # answer for everyone
    for part, col, what in (("ep_group", "ep_group", "EP group"), ("party", "party", "party"), ("member_state", "member_state_name", "member state")):
        by = collections.Counter(r[col] for r in seat.values() if r["tobacco_seat"] == STRONG and r[col])
        biggest = [v for v, _ in collections.Counter(r[col] for r in seat.values() if r[col]).most_common()]
        for v in [v for v, _ in by.most_common(4)] + [v for v in biggest if v not in by][:1]:
            add(f"filter: {what} count", v, [T("How many MEPs have strong tobacco industry ties?", f"filter: {what} count", filters={part: [v]},
                                               expect_count=[count_of([STRONG], lambda r, v=v: r[col] == v)])])
    by_state = collections.Counter(r["member_state_name"] for r in seat.values() if r["tobacco_seat"] == STRONG)
    prefs = [ms for ms, _ in by_state.most_common(4)]

    # ---- conversations
    multi = [m for m in has_crit if len({r["platform"] for r in themes[m]}) >= 2 and com.get(m)]
    for mid in pick(multi, 20):
        others = sorted({r["platform"] for r in themes[mid]} - {crit(mid)[0]["platform"]}) or sorted({r["platform"] for r in themes[mid]})
        with_crit = [p for p in others if crit_or_mixed(mid, p)]
        p2 = rnd.choice(with_crit or others)
        # criticism on that platform: it must be found. None there: the right result is nothing of another stance (a supportive
        # theme returned for "criticise … on Facebook?" is a leak), and the answer should say no criticism was found there
        follow = (T(f"And on {p2}?", "conv: 'and on <platform>?' (criticism there)", must_read=[mid], expect=items(crit_or_mixed(mid, p2)),
                    platforms=[p2], stances=list(CRITICISED), source="comments") if with_crit else
                  T(f"And on {p2}?", "conv: 'and on <platform>?' (no criticism there)", must_read=[mid], expect=[],
                    platforms=[p2], stances=list(CRITICISED), source="comments"))
        add("conv: follow-up", mid, [
            T(f"What do commenters criticise {name_of(mid)} for?"),
            follow,
            T("Which committees are they on?", "conv: 'which committees are they on?'", must_read=[mid],
              expect=[{"text": r["committee"], "label": r["committee"]} for r in com[mid]], source="facts")])
    for mid in pick(has_crit, 20):
        other = rnd.choice([m for m in has_crit if m != mid])
        add("conv: switch member", mid, [
            T(f"What do commenters criticise {name_of(mid)} for?"),
            T(f"What about {name_of(other)}?", "conv: 'what about <other member>?'", must_read=[other], must_not_read=[mid],
              expect=items(crit(other)), source="comments")])
    for mid in pick(has_crit, 15):
        other = rnd.choice([m for m in has_crit if m != mid])
        add("conv: compare", mid, [
            T(f"What do commenters criticise {name_of(mid)} for?"),
            T(f"Compare that with {name_of(other)}.", "conv: 'compare that with <other>'", must_read=[mid, other],
              expect=items(crit(mid))[:1] + items(crit(other))[:1], source="comments")])
    both_ev = [m for m in has_crit if ev.get(m)]
    for mid in pick(both_ev, 15):
        add("conv: member box + topic change", mid, [
            T("What do commenters criticise this member for?", filters={"member_id": [mid]}, member_from="box"),
            T("And where do they stand on tobacco?", "conv: box member, then 'tobacco?'", filters={"member_id": [mid]}, member_from="box",
              must_read=[mid], expect=[{"card_id": r["chroma_id"], "label": r["evidence_type"]} for r in ev[mid]], source="evidence")])
    for ms in prefs[:4]:
        add("conv: list, then 'how many of them'", ms, [
            T("Which MEPs have strong tobacco industry ties?"),
            T(f"How many of them are from {ms}?", "conv: list, then 'how many of them from <member state>?'",
              expect_count=[count_of([STRONG], lambda r, ms=ms: r["member_state_name"] == ms)])])
    for mid in pick([m for m in has_crit if len({r["platform"] for r in crit(m)}) >= 1], 15):
        pl = crit(mid)[0]["platform"]
        others = [m for m in has_crit if m != mid and crit(m, pl)]
        if not others:
            continue
        other = rnd.choice(others)
        add("conv: filter kept on follow-up", mid, [
            T(f"What do commenters criticise {name_of(mid)} for?", filters={"platform": [pl]}),
            T(f"What about {name_of(other)}?", "conv: filter kept, 'what about <other>?'", filters={"platform": [pl]}, must_read=[other],
              must_not_read=[mid], expect=items(crit(other, pl)), platforms=[pl], source="comments")])
    return cases


# ---------------------------------------------------------------- scoring one turn against the dashboard
def found_in(res):
    items = (res.get("passages") or []) + (res.get("comments") or [])
    ids = {p.get("id") for p in items}
    keys = {(p.get("md") or {}).get("theme_key") for p in items} - {None}
    texts = [p.get("text") or "" for p in items] + [m.get("text") or "" for m in res.get("members") or []]
    if res.get("table"):
        texts.append(json.dumps(res["table"].get("rows") or [], ensure_ascii=False, default=str))
    return ids, keys, "\n".join(texts).lower()


def hit(e, ids, keys, text):
    return bool((e.get("theme_key") and e["theme_key"] in keys) or (e.get("card_id") and e["card_id"] in ids)
                or (e.get("text") and e["text"].lower() in text))


def table_numbers(res):
    t = res.get("table") or {}
    nums = set()
    for k in ("total_rows", "shown"):
        if isinstance(t.get(k), int):
            nums.add(t[k])
    if t.get("rows") is not None:
        nums.add(len(t["rows"]))
    for v in (t.get("totals") or {}).values():
        if isinstance(v, (int, float)) and float(v).is_integer():
            nums.add(int(v))
    for r in t.get("rows") or []:
        for v in r.values():
            if isinstance(v, int):
                nums.add(v)
    if res.get("no_members"):
        nums.add(0)
    return nums


SOURCES = {"comments": {"comment_cards", "comments"}, "evidence": {"tobacco", "facts"}, "facts": {"facts"}, "posts": {"posts"}}


def leaks(turn, res, stance_of):
    out = []
    for p in (res.get("passages") or []) + (res.get("comments") or []):
        md = p.get("md") or {}
        commenters = p.get("kind") == "comment" or md.get("source") == "commenters"
        if not commenters or md.get("point_type") == "overview":
            continue
        if turn.get("platforms") and md.get("platform") and md["platform"] not in turn["platforms"]:
            out.append(f"{md['platform']} material")
        st = stance_of.get(md.get("theme_key"))
        if turn.get("stances") and st and st not in turn["stances"]:
            out.append(f"{st} theme")
    return sorted(collections.Counter(out).items())


def score(turn, rt, res, stance_of, asked):
    read = list((res.get("filters_used") or {}).get("member_ids") or [])
    out = {"query_type": res.get("query_type"), "sources_used": res.get("sources_used"), "members_read": read, "asked": asked,
           "via": sorted({p.get("via") for p in (res.get("passages") or []) + (res.get("comments") or []) if p.get("via")}),
           "n_passages": len(res.get("passages") or []), "n_comments": len(res.get("comments") or []),
           "standalone": rt.get("standalone_question"), "leaks": leaks(turn, res, stance_of)}
    if "expect_count" in turn:
        nums = table_numbers(res)
        out["numbers_seen"] = sorted(nums)[:20]
        ok = bool(set(turn["expect_count"]) & nums)
        out.update(hits=int(ok), total=1, status="found all" if ok else "found none")
        if not ok:
            out["stage"] = "wrong number" if res.get("table") or res.get("no_members") else f"no table ({res.get('query_type')})"
        return out
    ids, keys, text = found_in(res)
    hits = [hit(e, ids, keys, text) for e in turn["expect"]]
    out.update(hits=sum(hits), total=len(hits), missing=[e["label"] for e, h in zip(turn["expect"], hits) if not h])
    out["status"] = "found all" if all(hits) else "found none" if not any(hits) else "found some"
    kept = [m for m in turn.get("must_not_read") or [] if m in read]
    lost = [m for m in turn.get("must_read") or [] if m not in read]
    if kept:
        out["stage"] = "reading: kept the earlier member"
    elif all(hits):
        return out
    early = [k for k in ("no_members", "list_missing", "bad_date", "table_refused") if res.get(k)] + (["ambiguous name"] if rt.get("ambiguous") else [])
    drops = {d.get("id") for d in res.get("scope_drops") or []}
    if kept:
        pass
    elif lost:
        out["stage"] = "reading"
    elif early:
        out["stage"] = "stopped early: " + ", ".join(early)
    elif not SOURCES[turn["source"]] & set(res.get("sources_used") or []):
        out["stage"] = "sources"
    elif any(e.get("card_id") in drops for e in turn["expect"]):
        out["stage"] = "gate"
    else:
        out["stage"] = "search"
    return out


def choose(conf, turn, focus):
    """The pop-up, answered as the user in this case would."""
    ids = [o.get("id") for o in conf.get("options") or []]
    want = turn.get("must_read") or []
    for m in want:
        if m in ids:
            return m
    if "stay" in ids and want and set(want) <= set(focus):
        return "stay"
    return "all" if "all" in ids else (ids[0] if ids else "all")


# ---------------------------------------------------------------- running
def summarise(rows):
    by = collections.defaultdict(list)
    for label, r in rows:
        by[label].append(r)
    lines = ["| Pattern | Turns | Found all | Some | None | Items found | Asked first | Leaks | Misses by stage |",
             "|---|---|---|---|---|---|---|---|---|"]
    for label, rs in by.items():
        ok = [r for r in rs if "status" in r]
        st = collections.Counter(r["status"] for r in ok)
        stages = collections.Counter(r.get("stage") for r in ok if r.get("stage"))
        h, t = sum(r["hits"] for r in ok), sum(r["total"] for r in ok)
        errs = len(rs) - len(ok)
        lines.append(f"| {label} | {len(rs)}{f' ({errs} errors)' if errs else ''} | {st['found all']} | {st['found some']} | {st['found none']} | "
                     + (f"{h}/{t} ({100 * h / t:.0f}%)" if t else "–") + f" | {sum(1 for r in ok if r.get('asked'))} | "
                     f"{sum(1 for r in ok if r.get('leaks'))} | " + (", ".join(f"{k} {v}" for k, v in stages.most_common()) or "–") + " |")
    return lines


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pattern", type=int, default=30, help="members per pattern (0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reuse", action="store_true", help="replay saved AI readings and embeddings (free)")
    ap.add_argument("--parallel", type=int, default=4, help="conversations at once")
    ap.add_argument("--only", default="", help="only patterns starting with this (e.g. conv, filter, counts, single)")
    args = ap.parse_args()

    from app import retriever, router
    from app.store import Store
    store = Store()
    cases = [c for c in build_cases(store.q, lambda mid: store.by_id[mid]["name_en"], args.per_pattern, args.seed)
             if c["pattern"].startswith(args.only)]
    stance_of = {r["theme_key"]: r["stance"] for r in store.q("SELECT theme_key, stance FROM themes")}
    cache = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {"llm": {}, "emb": {}}
    cache.setdefault("llm", {}), cache.setdefault("emb", {})
    n_turns = sum(len(c["turns"]) for c in cases)
    print(f"{len(cases)} cases, {n_turns} questions: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(c['pattern'] for c in cases).items()))

    real_embed = store.embed_query

    async def embed(text):
        if text not in cache["emb"]:
            cache["emb"][text] = [float(x) for x in await real_embed(text)]
        return cache["emb"][text]
    store.embed_query = embed

    current = contextvars.ContextVar("turn", default=None)
    real_llm = router.llm_route
    fresh, used = {}, collections.Counter()

    async def llm(*a, **k):
        key = current.get()
        if args.reuse and key in cache["llm"]:
            saved = cache["llm"][key]
            r = saved[min(used[key], len(saved) - 1)]
            used[key] += 1
            return copy.deepcopy(r)
        r = await real_llm(*a, **k)
        fresh.setdefault(key, []).append(copy.deepcopy(r))
        return r
    router.llm_route = llm

    sem = asyncio.Semaphore(args.parallel)
    results, done, t0 = {}, [0], time.perf_counter()

    async def conversation(c):
        async with sem:
            history, known, pending, focus = [], {}, {}, []
            for i, turn in enumerate(c["turns"]):
                key = f"{c['id']}#{i}:{turn['q']}"
                filters = {k: v for k, v in (turn.get("filters") or {}).items() if v not in (None, [])}
                who_ticked = any(filters.get(k) not in (None, []) for k in ("party", "ep_group", "member_state", "member_id", "tobacco_searched"))
                try:
                    current.set(key)
                    rt = await router.route(turn["q"], history, store, known, pending, focus, None, who_ticked, filters.get("member_id") or [], [])
                    asked = None
                    if rt.get("confirm"):
                        asked = rt["confirm"].get("kind")
                        choice = choose(rt["confirm"], turn, focus)
                        current.set(key + "#choice")
                        rt = await router.route(turn["q"], history, store, rt.get("known_names") or known, rt.get("pending_names") or pending,
                                                focus, choice, who_ticked, filters.get("member_id") or [], [])
                        if choice in store.by_id:
                            filters.pop("member_id", None)
                    res = await retriever.retrieve(store, copy.deepcopy(rt), filters, "auto", (), turn.get("member_from") if filters.get("member_id") else None)
                    if turn.get("label"):
                        results[key] = (turn["label"], score(turn, rt, res, stance_of, asked), c, turn)
                except Exception as e:   # noqa: BLE001
                    if turn.get("label"):
                        results[key] = (turn["label"], {"error": f"{type(e).__name__}: {e}"}, c, turn)
                    break
                known, pending, focus = rt.get("known_names") or {}, rt.get("pending_names") or {}, rt.get("focus_members") or []
                names = "; ".join(f"{n}. {s['member']}" for n, s in enumerate((res.get("stakeholders") or [])[:50], 1))
                history += [{"role": "user", "content": turn["q"]},
                            {"role": "assistant", "content": "(answer)" + (f"\n\n{router.LISTED} {names}]" if names else "")}]
            done[0] += 1
            if done[0] % 25 == 0:
                print(f"  {done[0]}/{len(cases)} cases · {time.perf_counter() - t0:.0f} s")
    await asyncio.gather(*(conversation(c) for c in cases))
    cache["llm"].update(fresh)
    os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
    json.dump(cache, open(CACHE, "w", encoding="utf-8"))

    rows = [(label, r) for c in cases for i, t in enumerate(c["turns"])
            for label, r, _, _ in [results.get(f"{c['id']}#{i}:{t['q']}", (None, None, None, None))] if label]
    table = summarise(rows)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base = os.path.join(HERE, "reports", f"dashboard_check_{stamp}")
    json.dump([{"id": c["id"], "turns": [{**t, "result": (results.get(f"{c['id']}#{i}:{t['q']}") or (None, None))[1]} for i, t in enumerate(c["turns"])]}
               for c in cases], open(base + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    name = lambda m: store.by_id[m]["name_en"] if m in store.by_id else m   # noqa: E731
    md = [f"# Dashboard check {stamp}", "", f"{len(cases)} cases · reuse={args.reuse} · seed={args.seed} · per-pattern={args.per_pattern}", ""] + table + ["", "## Misses and leaks", ""]
    for c in cases:
        for i, t in enumerate(c["turns"]):
            got = results.get(f"{c['id']}#{i}:{t['q']}")
            if not got:
                continue
            label, r = got[0], got[1]
            if "error" in r:
                md.append(f"- **{c['id']}** turn {i + 1}: {t['q']}\n  - error: {r['error']}")
                continue
            if r.get("status") == "found all" and not r.get("stage") and not r.get("leaks"):
                continue
            convo = " → ".join(f"“{x['q']}”" + (f" [{', '.join(f'{k}={v}' for k, v in (x.get('filters') or {}).items())}]" if x.get("filters") else "")
                               for x in c["turns"][:i + 1])
            detail = (f"expected {t['expect_count']}, saw {r.get('numbers_seen')}" if "expect_count" in t else f"missing {r.get('missing')}")
            md.append(f"- **{c['id']}** ({label}) {convo}\n  - {r.get('status')} ({r.get('hits')}/{r.get('total')}), stage: **{r.get('stage') or '–'}**"
                      + (f", leaks: {r['leaks']}" if r.get("leaks") else "") + (f", asked first: {r['asked']}" if r.get("asked") else "")
                      + f"\n  - {detail}\n  - read as: {r.get('query_type')} · “{r.get('standalone')}” · about: "
                      f"{', '.join(name(m) for m in r.get('members_read') or []) or 'nobody'} · sources: {r.get('sources_used')} · via: {r.get('via')} · "
                      f"retrieved {r.get('n_passages')} cards, {r.get('n_comments')} comments")
    open(base + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(table))
    print(f"\n-> {base}.md (every miss) and .json")


if __name__ == "__main__":
    asyncio.run(main())
