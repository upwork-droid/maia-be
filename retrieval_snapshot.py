"""Retrieval snapshot: what MAIA collects (members, comments, card points, evidence, own posts, tables) for a fixed set of cases,
recorded once and replayed after every code change, then compared. Ported from KAI's retrieval_snapshot.py (26 Nov 2026), EU cases.

  ../.venv/bin/python retrieval_snapshot.py record --out reports/snap_base.json     # router calls on OpenAI (cost printed first)
  ../.venv/bin/python retrieval_snapshot.py replay --out reports/snap_step1.json    # free: the saved AI replies, no AI calls
  ../.venv/bin/python retrieval_snapshot.py diff reports/snap_base.json reports/snap_step1.json

Deterministic on purpose: the router's raw replies and the question embeddings are saved at record time and reused (replay runs
today's router CODE on the saved reply, so the code is tested too), and the topic relevance check (an AI call) is off, so a
difference between two snapshots comes from the code, not from AI variation. Reads the real data (MAIA_DATABASE_URL, maia-be/.env).

Cases: a scope matrix (every question type x no member / one member / a group from the list on screen, under 11 panel filter
sets: platforms incl. LinkedIn, EP group, member state, national party, stance, tobacco category, searched for tobacco ties, a
period, the member chip) and short chats turn by turn. KAI's 65 graded eval questions have no EU version yet: add them as
eval_questions.jsonl ({"id", "q", "filters", "sources", "history"} per line) and they are picked up. Every case is checked by an
independent scope checker (`violations`, not the retriever's own rules): anything collected outside its filters is counted.
"""
import argparse
import asyncio
import copy
import datetime
import json
import os
import re
import sys
import time

os.environ["TOPIC_JUDGE"] = "0"   # before the app is imported: no relevance AI calls, deterministic
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

from app import config, llm, retriever, router  # noqa: E402
from app.scope import comment_sentiments, in_period  # noqa: E402
from app.shared import PLATFORM_NAMES  # noqa: E402
from app.store import Store  # noqa: E402

CACHE = os.path.join(HERE, "reports", "snap_cache.json")   # the AI's raw replies + embeddings saved at record time
LISTED = router.LISTED
PLATFORM_WORD = re.compile(r"\b(" + "|".join(PLATFORM_NAMES.values()) + r")\b")
CHIP = "Tomáš ZDECHOVSKÝ"   # the panel's member chip in the matrix: EPP, Czechia, searched; comments, evidence and LinkedIn posts
OTHER = "Carlo FIDANZA"     # the second member of a comparison: ECR, Italy

# the matrix: question type -> (no member, one member, a group from the list on screen); None = not meaningful
MATRIX_Q = {
    "count_rank": ("How many MEPs in each political group have strong tobacco industry ties?",
                   "How many comments does Tomáš Zdechovský get on each platform?", "how many of these are in the EPP?"),
    "member_facts": ("Who chairs the ENVI committee?", "Which committees is Carlo Fidanza on?", "which committees are these MEPs on?"),
    "tobacco_position": ("Which Renew Europe MEPs have tobacco-control evidence?", "Where does Tomáš Zdechovský stand on tobacco?",
                         "what are their tobacco ties?"),
    "public_opinion": ("What do commenters criticise EPP MEPs for?", "What do commenters criticise Tomáš Zdechovský for?",
                       "what do commenters say about them?"),
    "comment_examples": ("Show me critical comments about tobacco taxes", "Show me critical comments about Carlo Fidanza",
                         "show me some comments about these MEPs"),
    "topic_search": ("What do commenters say about nicotine pouches?", "What do commenters say about migration on Tomáš Zdechovský's posts?",
                     "which of these get comments about migration?"),
    "own_posts": ("What do MEPs post on LinkedIn about the Tobacco Excise Directive?", "What does Tomáš Zdechovský post about on LinkedIn?",
                  "what do these MEPs post about?"),
    "compare": ("Compare what commenters say about the EPP and the S&D", "Compare Tomáš Zdechovský and Carlo Fidanza", None),
    "overview": (None, "Tell me about Carlo Fidanza", "tell me more about those MEPs"),
    "change_over_time": ("How has criticism of MEPs changed over the last months?", "How have comments on Tomáš Zdechovský changed?", None),
    "out_of_scope": ("What is the weather in Brussels tomorrow?", None, None),
}
SCOPES = {
    "none": {}, "FB": {"platform": ["Facebook"]}, "LinkedIn": {"platform": ["LinkedIn"]},
    "EPP": {"ep_group": ["European People's Party (EPP)"]}, "EPP+X": {"ep_group": ["European People's Party (EPP)"], "platform": ["X"]},
    "Italy": {"member_state": ["Italy"]}, "Lega": {"party": ["Lega"]}, "critical": {"sentiment": ["critical"]},
    "strong": {"tobacco_seat": ["Industry ties · strong"]}, "searched": {"tobacco_searched": True},
    "period": {"date_from": "2026-03-01", "date_to": "2026-05-31"},
    "chip": {"member_id": None},   # filled with CHIP's id (the panel's member chip)
}
CHATS = {   # short chats as colleagues will use MAIA: each turn gets the earlier turns (and the list under each answer) as history
    "A-group-then-member": ["Which MEPs are most related to tobacco?", "what do commenters say about the third one?",
                            {"q": "and only on LinkedIn?", "filters": {"platform": ["LinkedIn"]}}],
    "B-member-follow-ups": ["What do commenters criticise Carlo Fidanza for?", "and what does he post about himself?",
                            "does he have any tobacco evidence?"],
    "C-country-then-topic": [{"q": "Which Italian MEPs get the most comments?", "filters": {"member_state": ["Italy"]}},
                             "what do their commenters say about tobacco?"],
    "D-period": [{"q": "What did commenters criticise MEPs for in spring?", "filters": {"date_from": "2026-03-01", "date_to": "2026-05-31"}},
                 "and the EPP ones?"],
}
GROUP_LEAD = "Which MEPs are most related to tobacco?"


def load_cases():
    cases = []
    path = os.path.join(HERE, "eval_questions.jsonl")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                e = json.loads(line)
                cases.append({"id": f"eval:{e['id']}", "q": e["q"], "history": e.get("history", []), "filters": e.get("filters", {}),
                              "sources": e.get("sources", "auto")})
    for name, turns in CHATS.items():
        chain = []
        for n, t in enumerate(turns, 1):
            t = t if isinstance(t, dict) else {"q": t}
            chain.append({"id": f"chat:{name}-t{n}", "q": t["q"], "filters": t.get("filters") or {}, "sources": "auto"})
        cases.append({"chain": chain})
    for qt, qs in MATRIX_Q.items():
        for shape, q in zip(("none", "one", "group"), qs):
            if q:
                for sname in SCOPES:
                    cases.append({"id": f"mx:{qt}:{shape}:{sname}", "q": q, "group": shape == "group", "scope": sname, "sources": "auto"})
    return cases


def compact(res):
    """What a snapshot keeps of a retrieval result: enough to compare, and to check the scope."""
    t = res.get("table") or {}

    def item(p):
        md = p["md"]
        return {"id": p["id"], "kind": p["kind"], "member_id": md.get("member_id"), "platform": md.get("platform"), "source": md.get("source"),
                "point_type": md.get("point_type"), "category": md.get("category"), "ts": md.get("comment_ts"), "date": md.get("date"),
                "sentiment": md.get("sentiment"), "tobacco_side": md.get("tobacco_side"), "strength": md.get("strength"), "via": p.get("via"),
                "names": sorted(set(PLATFORM_WORD.findall((p.get("text") or "").split("|", 2)[-1])))}
    return {"query_type": res.get("query_type"), "sources_used": res.get("sources_used"), "no_members": res.get("no_members"),
            "table_refused": res.get("table_refused"),
            "filters_used": {k: v for k, v in (res.get("filters_used") or {}).items() if v not in (None, [], "")},
            "passages": sorted((item(p) for p in res.get("passages") or []), key=lambda x: x["id"]),
            "comments": sorted((item(p) for p in res.get("comments") or []), key=lambda x: x["id"]),
            "members": [m["id"] for m in res.get("members") or []],
            "member_text": {m["id"]: m["text"] for m in res.get("members") or []},
            "table": {"target": t.get("target"), "metric": t.get("metric"), "totals": t.get("totals"),
                      "rows": [r.get("name_en") or r.get("member") or r.get("ep_group") or r.get("party") or r.get("member_state")
                               for r in t.get("rows") or []], "description": t.get("description")} if t else None,
            "stakeholders": [s.get("member") for s in res.get("stakeholders") or []],
            "notes": sorted(str(n.get("member_id") or n.get("id") or n)[:60] for n in res.get("notes") or [] if isinstance(n, dict)),
            "gate_drops": [f"{d['via']}: {d['why']}" for d in res.get("scope_drops") or []]}


def kind(p):
    if p["kind"] == "comment":
        return "comment"
    return {"commenters": "comment_card", "public_record": "evidence", "own_posts": "post"}.get(p.get("source"), "other")


def violations(store, c, searched):
    """Independent scope check (not the retriever's or the gate's code): what in the result lies outside its filters. The rules as the
    plan states them: who filters hold for everything; a platform, stance or tobacco filter leaves out what can't have it (evidence
    has no platform or stance; comments, cards and posts have no tobacco side); a period holds for dated material and leaves out
    whole-period summaries; material only comes from the sources searched."""
    f, out = c["filters_used"], []
    who = {}
    for k, col in (("party", "party"), ("ep_group", "ep_group"), ("member_state", "member_state_name"), ("tobacco_seat", "tobacco_seat")):
        if f.get(k):
            who[k] = {m["member_id"] for m in store.members if m.get(col) in f[k]}
    if f.get("tobacco_searched") is not None:
        who["tobacco_searched"] = {i for i, s in searched.items() if bool(s) == bool(f["tobacco_searched"])}
    if f.get("member_ids"):
        who["members"] = set(f["member_ids"])
    plats = set(f.get("platform") or [])
    stance = set(comment_sentiments(f.get("sentiment") or []))
    lo, hi = retriever._ts(f.get("date_from")), retriever._ts(f.get("date_to"), end=True)
    dated = bool(f.get("date_from") or f.get("date_to"))
    for p in c["passages"] + c["comments"]:
        k, label = kind(p), f"{p['kind']}:{p.get('point_type') or p.get('category') or ''}"
        overview = p.get("point_type") == "overview"
        for w, ok in who.items():
            if p["member_id"] and p["member_id"] not in ok:
                out.append(f"{label} outside {w}")
        if plats:
            if k == "evidence":
                out.append(f"{label}: evidence under a platform filter")
            elif k in ("comment", "post") and p["platform"] not in plats:
                out.append(f"{label} on {p['platform']}")
            elif k == "comment_card" and not overview:
                if p["platform"] and p["platform"] not in plats:
                    out.append(f"{label} on {p['platform']}")
                elif not p["platform"] and not set(p["names"]) & plats:
                    out.append(f"card point naming {'/'.join(p['names']) or 'no platform'}")
        if stance:
            if k in ("evidence", "post"):
                out.append(f"{label}: no stance, under a stance filter")
            elif not overview and p["sentiment"] not in stance:
                out.append(f"{label} with stance {p['sentiment']}")
        for key in ("tobacco_side", "strength"):
            if f.get(key) and (k != "evidence" or p.get(key) not in f[key]):
                out.append(f"{label} outside the {key.replace('_', ' ')}")
        if dated:
            if k == "comment" and (not p["ts"] or (lo and p["ts"] < lo) or (hi and p["ts"] >= hi)):
                out.append("comment outside the period")
            elif k == "comment_card" and not overview:
                out.append(f"{label}: whole-period summary under a date filter")
            elif k == "evidence" and in_period(p.get("date"), f.get("date_from"), f.get("date_to")) is not True:
                out.append("evidence outside the period")
            elif k == "post" and (p.get("category") != "post" or in_period(p.get("date"), f.get("date_from"), f.get("date_to")) is not True):
                out.append(f"{label}: own post outside the period")
        need = {"comment": ("comments",), "comment_card": ("comment_cards",), "evidence": ("tobacco", "facts"), "post": ("posts",)}.get(k)
        if need and c.get("sources_used") and not set(need) & set(c["sources_used"]):
            out.append(f"{label} from a source not chosen")
    for mid, text in (c.get("member_text") or {}).items():
        for w, ok in who.items():
            if mid not in ok:
                out.append(f"member record outside {w}")
        if plats:
            for pl in set(re.findall(r"^\s+(" + "|".join(PLATFORM_NAMES.values()) + r"): \d+ comments analysed", text, re.M)) - plats:
                out.append(f"member record shows {pl}")
    t = c.get("table")
    if t and plats and "pct_" in (t.get("description") or "") and not any(p in (t.get("description") or "") for p in plats):
        out.append("stance ranking not split by platform")
    return out


async def run(mode, out_path):
    store = Store()
    searched = {r["member_id"]: r["tobacco_searched"] for r in store.q("SELECT member_id, tobacco_searched FROM members")}
    cache = json.load(open(CACHE, encoding="utf-8")) if mode == "replay" else {"routes": {}, "emb": {}}
    real_embed = store.embed_query
    usage0 = llm.usage_snapshot()

    async def embed(text):
        if text not in cache["emb"]:
            if mode == "replay":
                print(f"  (new embedding needed: {text[:60]!r})")
            cache["emb"][text] = [float(x) for x in await real_embed(text)]
        return cache["emb"][text]
    store.embed_query = embed
    chip = next(m["member_id"] for m in store.members if m["name_en"] == CHIP)

    new_cases = []

    class NotInBaseline(Exception):
        pass

    # the AI's raw reply is what is saved: replay runs today's router code on it (saving only the router's result never tested that code)
    cache.setdefault("llm", {})
    real_llm_route = router.llm_route
    old_routes = []

    async def route(key, q, history):
        if key in cache["llm"]:
            saved = copy.deepcopy(cache["llm"][key])

            async def replay_llm(*_a, **_k):
                return saved.pop(0) if len(saved) > 1 else saved[0]
            router.llm_route = replay_llm
            try:
                return await router.route(q, history, store)
            finally:
                router.llm_route = real_llm_route
        if mode == "replay":
            if key not in cache["routes"]:   # a case added after the baseline: skipped (free replay), listed at the end
                raise NotInBaseline(key)
            old_routes.append(key)           # an old baseline: only the router's saved result
            return copy.deepcopy(cache["routes"][key])
        replies = []

        async def capture_llm(*a, **k):
            r = await real_llm_route(*a, **k)
            replies.append(copy.deepcopy(r))
            return r
        router.llm_route = capture_llm
        try:
            rt = await router.route(q, history, store)
        finally:
            router.llm_route = real_llm_route
        cache["llm"][key] = replies
        cache["routes"][key] = rt
        return copy.deepcopy(rt)

    async def one(cid, q, history, filters, sources):
        rt = await route(cid, q, history)
        t0 = time.perf_counter()
        res = await retriever.retrieve(store, rt, {k: v for k, v in filters.items() if v not in (None, [])}, sources)
        c = compact(res)
        c["ms"] = round((time.perf_counter() - t0) * 1000)
        c["violations"] = violations(store, c, searched)
        return c, res

    def listed(res):
        names = "; ".join(f"{i}. {s['member']}" for i, s in enumerate((res.get("stakeholders") or [])[:50], 1))
        return f"\n\n{LISTED} {names}]" if names else ""

    out, t_all = {}, time.perf_counter()
    lead, lead_res = await one("lead", GROUP_LEAD, [], {}, "auto")
    group_hist = [{"role": "user", "content": GROUP_LEAD}, {"role": "assistant", "content": "(answer)" + listed(lead_res)}]
    for case in load_cases():
        if "chain" in case:
            hist = []
            for t in case["chain"]:
                try:
                    c, res = await one(t["id"], t["q"], hist[-12:], t["filters"], t["sources"])
                except NotInBaseline:
                    new_cases.append(t["id"])
                    break
                out[t["id"]] = c
                hist += [{"role": "user", "content": t["q"]}, {"role": "assistant", "content": "(answer)" + listed(res)}]
            continue
        filters = dict(case.get("filters") or {})
        if case.get("scope"):
            filters = dict(SCOPES[case["scope"]])
            if "member_id" in filters:
                filters["member_id"] = [chip]
        rkey = case["id"].rsplit(":", 1)[0] if case["id"].startswith("mx:") else case["id"]   # matrix: one route per question
        try:
            out[case["id"]], _ = await one(rkey, case["q"], group_hist if case.get("group") else case.get("history", []), filters,
                                           case.get("sources", "auto"))
        except NotInBaseline:
            new_cases.append(case["id"])
            continue
        if len(out) % 25 == 0:
            print(f"  {len(out)} cases · {time.perf_counter() - t_all:.0f} s", flush=True)
    if mode == "record":
        json.dump(cache, open(CACHE, "w", encoding="utf-8"))
        used = {m: {k: u[k] - usage0.get(m, {}).get(k, 0) for k in u} for m, u in llm.usage_snapshot().items()}
        cost = config.cost_usd(used)
        print(f"router calls: {sum(u['calls'] for u in used.values())}" + (f", ${cost:.3f}" if cost is not None else ""))
    json.dump({"time": datetime.datetime.now().isoformat(timespec="seconds"), "mode": mode, "cases": out},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    n_v = {k: v["violations"] for k, v in out.items() if v["violations"]}
    print(f"{len(out)} cases in {time.perf_counter() - t_all:.0f} s -> {out_path}")
    if new_cases:
        print(f"{len(new_cases)} case(s) added after the baseline, not replayed (record a new baseline to include them): "
              + ", ".join(new_cases[:10]))
    if old_routes:
        print(f"{len(set(old_routes))} case(s) from an old baseline without the AI's raw replies: the router's code was not tested for them (record a new baseline)")
    print(f"scope check: {len(n_v)} cases with material outside their filters ({sum(len(v) for v in n_v.values())} items)")
    summary = {}
    for v in n_v.values():
        for x in v:
            summary[x] = summary.get(x, 0) + 1
    for x, n in sorted(summary.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {n:>5}  {x}")


def diff(a_path, b_path):
    a, b = json.load(open(a_path))["cases"], json.load(open(b_path))["cases"]
    same, changed = 0, []
    for k in a:
        if k not in b:
            changed.append((k, ["missing in the second snapshot"]))
            continue
        x, y, d = a[k], b[k], []
        for field in ("query_type", "sources_used", "no_members", "filters_used", "members", "stakeholders", "notes"):
            if x.get(field) != y.get(field):
                d.append(f"{field}: {str(x.get(field))[:90]} -> {str(y.get(field))[:90]}")
        for field in ("passages", "comments"):
            xi, yi = {p["id"] for p in x[field]}, {p["id"] for p in y[field]}
            if xi != yi:
                d.append(f"{field}: {len(xi)} -> {len(yi)} (-{len(xi - yi)} +{len(yi - xi)})")
        xt, yt = x.get("table") or {}, y.get("table") or {}
        for field in ("target", "metric", "totals", "rows"):
            if xt.get(field) != yt.get(field):
                d.append(f"table {field}: {str(xt.get(field))[:80]} -> {str(yt.get(field))[:80]}")
        if len(x["violations"]) != len(y["violations"]):
            d.append(f"scope violations: {len(x['violations'])} -> {len(y['violations'])}")
        if d:
            changed.append((k, d))
        else:
            same += 1
    print(f"{same} cases identical, {len(changed)} changed")
    for k, d in changed:
        print(f"- {k}")
        for x in d:
            print(f"    {x}")
    gd = {k: v.get("gate_drops") for k, v in b.items() if v.get("gate_drops")}
    print(f"gate drops in the second snapshot: {sum(len(v) for v in gd.values())} items in {len(gd)} cases")
    for k, v in list(gd.items())[:15]:
        print(f"  {k}: {v[:3]}")
    va = sum(len(v["violations"]) for v in a.values())
    vb = sum(len(v["violations"]) for v in b.values())
    print(f"scope violations: {va} -> {vb}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for m in ("record", "replay"):
        s = sub.add_parser(m)
        s.add_argument("--out", required=True)
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "diff":
        diff(a.a, a.b)
    else:
        os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
        asyncio.run(run(a.cmd, a.out))
