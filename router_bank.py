"""The question bank: how often the router reads a question right, on questions it was not tuned on (router refactor plan,
phase 3; 1 Dec 2026). Questions are generated from the data (who × material × kind of answer × wording); the right reading of
each comes from SQL, never from the router's code. Only the router runs (no search, no answer): one AI reading per question.

  ../.venv/bin/python -u router_bank.py                          # this folder's router
  ../.venv/bin/python -u router_bank.py --code ../maia-be        # another copy's router (e.g. master, the live one)
  … --n 3            at most 3 questions per kind (a quick look)      … --repeat 2   each question twice (the model varies)
Cost: one router call per question (gpt-6-luna), ~$0.001: the full bank (~350 questions) ≈ $0.35 on the OpenAI account.
Writes reports/router_bank_<label>_<time>.md (accuracy per kind, every miss) and .jsonl.

Kinds marked [new] need what the refactor adds (separate asks, topic counts): today's router is expected to miss them.
"""
import argparse
import asyncio
import collections
import concurrent.futures
import datetime
import json
import os
import random
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code", default=os.path.dirname(os.path.abspath(__file__)), help="the maia-be copy whose router is measured")
ap.add_argument("--n", type=int, default=0, help="at most this many questions per kind (0: all)")
ap.add_argument("--repeat", type=int, default=1)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--label", default="")
ap.add_argument("--kinds", default="", help="only the kinds whose name contains this (e.g. \"[meaning\")")
A = ap.parse_args()
CODE = os.path.abspath(A.code)
sys.path.insert(0, CODE)
os.environ.setdefault("RATE_LIMIT_PER_MIN", "100000")
for line in open(os.path.join(CODE, ".env"), encoding="utf-8") if os.path.exists(os.path.join(CODE, ".env")) else []:
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.strip().split("=", 1)
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))

from app import router, store as ST   # noqa: E402  (from --code)
from app.country import C   # noqa: E402

store = ST.Store()
rnd = random.Random(20261201)
STRONG = "Industry ties · strong"
ADJ = {s: a for a, s in (C["institution"].get("member_state_adjectives") or {}).items()}
short = lambda g: g.split("(")[-1].rstrip(")") if "(" in g else g.split()[0]   # noqa: E731
q = lambda sql, p=(): [r for r in store.pool.rows(sql, list(p))]   # noqa: E731
members = store.members
by = lambda **kw: sorted(m["member_id"] for m in members if all(m.get(k) == v for k, v in kw.items()))   # noqa: E731


# ---------------------------------------------------------------- who: phrase -> the MEPs it means (from the data)
def committee_ids(code):
    return sorted({r["member_id"] for r in q("SELECT DISTINCT member_id FROM committees WHERE code = %s AND role IN ('member', 'chair', 'vice-chair')", [code])})


WHO = []
with_comments = [m for m in members if m.get("analysis_id")]
for m in rnd.sample(with_comments, 6):
    WHO.append(("named MEP", m["name_en"], [m["member_id"]], True))
for g in ("European People's Party (EPP)", "Progressive Alliance of Socialists and Democrats (S&D)", "Patriots for Europe (PfE)",
          "European Conservatives and Reformists (ECR)"):
    WHO.append(("EP group", f"{short(g)} MEPs", by(ep_group=g), False))
for s in ("Italy", "Germany", "Poland", "France"):
    WHO.append(("member state", f"{ADJ[s]} MEPs", by(member_state_name=s), False))
for code in ("SANT", "ENVI", "ECON"):
    WHO.append(("committee by code", f"{code} committee members", committee_ids(code), False))
for code, name in (("SANT", "Public Health"), ("ENVI", "Environment")):
    WHO.append(("committee by name", f"members of the {name} committee", committee_ids(code), False))
WHO.append(("tobacco category", "MEPs with strong tobacco industry ties", by(tobacco_seat=STRONG), False))
WHO.append(("gender", "women MEPs", by(gender="Female"), False))


def effective(route):
    """Who a route covers: its members, else everyone narrowed by its who-filters (as scope.py does)."""
    ids = set(route.get("member_ids") or []) or {m["member_id"] for m in members}
    for k, attr in (("party", "party"), ("ep_group", "ep_group"), ("member_state", "member_state_name"), ("tobacco_seat", "tobacco_seat"),
                    ("gender", "gender")):
        if route.get(k):
            ids = {i for i in ids if store.by_id[i][attr] in route[k]}
    return sorted(ids)


# ---------------------------------------------------------------- material and kind of answer: what a right reading has
def has_comments(r):
    pts = set(r.get("point_type") or [])
    return not pts or bool(pts & {"praised", "criticised", "theme", "posts_about"})


def has_own_posts(r):
    return "own_posts" in (r.get("point_type") or []) or "posts" in (r.get("suggested_sources") or [])


def votes_table(r):
    return (r.get("table") or {}).get("target") == "votes" or (r.get("query_type") == "member_facts")


def tobacco_evidence(r):
    return r.get("about_tobacco") is True and (not r.get("point_type") or bool({"evidence", "plenary"} & set(r.get("point_type"))))


def table_metric(metric, group=None):
    def ok(r):
        t = r.get("table") or {}
        return r.get("query_type") == "count_rank" and t.get("metric") == metric and (group is None or t.get("group_by") == group)
    return ok


def ranked(r):
    t = r.get("table") or {}
    return r.get("query_type") == "count_rank" and bool(t.get("order_by")) and t.get("metric") == "list"


def two_asks(r):
    return len(r.get("asks") or []) >= 2


def topic_counts(group):
    return lambda r: (r.get("table") or {}).get("target") == "topic_mentions" and (r.get("table") or {}).get("group_by") == group


MATERIAL = {   # kind -> (wordings with {who}, the check of the material/kind of answer, who must match?)
    "commenters": (["What do commenters say about {who}?", "what are people saying in the comments under {who}'s posts",
                    "For a briefing, summarise what commenters write under the social media posts of {who}, including criticism.",
                    "so what's the vibe in the comments for {who}", "{who}: what do people complain about under their posts?"],
                   lambda r: has_comments(r) and not r.get("own_words"), True),
    "own posts": (["What do {who} post about?", "what topics do {who} usually post on",
                   "I need an overview of the subjects {who} write about in their own social media posts.",
                   "what are {who} mostly posting these days", "topics {who} push on their own channels?"],
                  lambda r: has_own_posts(r) and not r.get("sentiment"), True),
    "tobacco evidence": (["What tobacco evidence is there on {who}?", "any tobacco industry links for {who}?",
                          "is there anything on record about {who} and the tobacco lobby"], tobacco_evidence, "subset"),
    "votes": (["How did {who} vote on the tobacco excise recast?", "how did {who} vote on the final text of the tobacco excise recast",
               "{who} on the excise recast vote: for or against?"],
              votes_table, True),
}
GROUP_KINDS = {   # only for groups of MEPs
    "count": (["How many {who} are there?", "number of {who}?", "how big is the group of {who}"], table_metric("count"), True),
    "ranking": (["Which {who} get the most analysed comments?", "who among {who} has the most comments",
                 "biggest comment magnets among {who}?"], ranked, True),
    "average": (["What is the average age of {who}?", "how old are {who} on average", "typical age of {who}?"], table_metric("avg"), True),
}


def build():
    cases = []
    for who_kind, phrase, ids, single in WHO:
        kinds = dict(MATERIAL)
        if not single:
            kinds.update(GROUP_KINDS)
        for kind, (wordings, check, who_matters) in kinds.items():
            for w in wordings:
                text = w.format(who=phrase)
                cases.append({"kind": f"{kind} · {who_kind}", "q": text, "ids": ids if who_matters else None, "check": kind,
                              "subset": who_matters == "subset"})
    # chats: a list on screen, then a follow-up that refers to it (the panel sends the list under the answer, as here)
    for s in ("Italy", "Germany", "Poland", "Spain"):
        listed = by(member_state_name=s, tobacco_seat=STRONG)
        if len(listed) < 2:
            continue
        names = [store.by_id[i]["name_en"] for i in listed]
        hist = [{"role": "user", "content": f"Which {ADJ[s]} MEPs have strong tobacco industry ties?"},
                {"role": "assistant", "content": f"(answer about {len(listed)} MEPs)\n\n[Listed under this answer, in order: "
                 + "; ".join(f"{k}. {n}" for k, n in enumerate(names, 1)) + "]"}]
        others = sorted(set(by(member_state_name=s)) - set(listed))
        for text, ids, check in (("what do commenters criticise them for?", listed, "commenters"),
                                 ("and what do they post about themselves", listed, "own posts"),
                                 ("how did they vote on the tobacco excise recast", listed, "votes"),
                                 (f"and what about the other {ADJ[s]} MEPs, the ones without strong ties?", others, None)):
            cases.append({"kind": "chat follow-up", "q": text, "ids": ids, "check": check or "any", "history": hist, "subset": False})
    # ------------------------------------------------ the complex part (1 Dec): where this week's wrong answers came from
    # [new] two asks, the second about the first's MEPs ("their"): every pair of kinds of material, several wordings
    PAIRS = {("votes", "comments"): ["Which {g} voted against the tobacco excise recast, and what do their commenters criticise them for?",
                                     "{g} who voted against the excise recast: what are people saying under their posts?"],
             ("comments", "own_posts"): ["What do commenters on {g}' pages say about tobacco taxes, compared with what those MEPs post?",
                                         "For {g}: what do they post about tobacco, and how do their commenters react?"],
             ("evidence", "comments"): ["Which {g} have tobacco industry evidence, and what do commenters criticise them for?",
                                        "list the {g} with tobacco-industry links and summarise the criticism in their comments"],
             ("votes", "own_posts"): ["How did {g} vote on the excise recast, and what do they post about tobacco themselves?"],
             ("evidence", "votes"): ["Which {g} met tobacco companies, and how did they vote on the final text of the excise recast?"]}
    for (m1, m2), wordings in PAIRS.items():
        for st in ("Italy", "Germany", "Poland"):
            for w in wordings:
                cases.append({"kind": f"[new] two asks · {m1} + {m2}", "q": w.format(g=f"{ADJ[st]} MEPs"), "ids": None,
                              "check": f"asks {m1}+{m2}"})
    # [new] topic counts per grouping (comments and own posts)
    for topic in ("vaping", "tobacco taxes", "energy prices", "migration"):
        for text, check in ((f"Which EP group's commenters talk most about {topic}?", "topic counts ep_group"),
                            (f"In which member state do MEPs post most about {topic}?", "topic counts member_state"),
                            (f"on which platform do people comment most about {topic}", "topic counts platform"),
                            (f"rank the parties by how much their MEPs' commenters bring up {topic}", "topic counts party")):
            cases.append({"kind": f"[new] topic counts · {check.split()[-1]}", "q": text, "ids": None, "check": check})
    # comparisons between two groups: both groups, the material asked
    for a_, b_ in (("European People's Party (EPP)", "Progressive Alliance of Socialists and Democrats (S&D)"),
                   ("Patriots for Europe (PfE)", "European Conservatives and Reformists (ECR)")):
        both = sorted(set(by(ep_group=a_)) | set(by(ep_group=b_)))
        cases.append({"kind": "comparison · two groups", "q": f"Compare what commenters say about {short(a_)} and {short(b_)} MEPs.",
                      "ids": both, "check": "commenters"})
        cases.append({"kind": "comparison · two groups", "q": f"How do {short(a_)} and {short(b_)} MEPs differ in what they post about?",
                      "ids": both, "check": "own posts"})
    # own-post wordings without "does / did … post" (phase 2 narrowed that pattern: measured here)
    for m in rnd.sample(with_comments, 4):
        for w in ("What posts did {who} make about tobacco?", "{who}'s latest posts on energy?", "show me {who}'s own tweets about migration"):
            cases.append({"kind": "own posts · other wordings", "q": w.format(who=m["name_en"]), "ids": [m["member_id"]], "check": "own posts"})
    # [new] two asks · votes + comments etc. above; follow-ups that point back in other ways
    for s in ("Italy", "Germany"):
        listed = by(member_state_name=s, tobacco_seat=STRONG)
        if len(listed) < 2:
            continue
        names = [store.by_id[i]["name_en"] for i in listed]
        hist = [{"role": "user", "content": f"Which {ADJ[s]} MEPs have strong tobacco industry ties?"},
                {"role": "assistant", "content": f"(answer about {len(listed)} MEPs)\n\n[Listed under this answer, in order: "
                 + "; ".join(f"{k}. {n}" for k, n in enumerate(names, 1)) + "]"}]
        groups = collections.Counter(store.by_id[i]["ep_group"] for i in listed)
        g, _n = groups.most_common(1)[0]
        for text, ids, check in ((f"only the {short(g)} ones", sorted(i for i in listed if store.by_id[i]["ep_group"] == g), "any"),
                                 ("the first two of them: what do commenters say?", listed[:2], "commenters"),
                                 (f"now the other side: which {ADJ[s]} MEPs have tobacco-control evidence?",
                                  by(member_state_name=s, tobacco_seat="Tobacco-control · strong") + by(member_state_name=s, tobacco_seat="Tobacco-control · some"), "any"),
                                 (f"do the same for the {ADJ[s]} MEPs without strong ties",
                                  sorted(set(by(member_state_name=s)) - set(listed)), "any")):
            if ids:
                cases.append({"kind": "chat follow-up · pointing back", "q": text, "ids": sorted(ids), "check": check, "history": hist,
                              "subset": False})
    # averages between two groups (exists since 30 Nov)
    for a_, b_ in (("Italy", "Germany"), ("Poland", "France")):
        cases.append({"kind": "average · two member states", "q": f"Are {ADJ[a_]} MEPs criticised more than {ADJ[b_]} MEPs on average?",
                      "ids": None, "check": "average member_state"})
    # ------------------------------------------------ [meaning N]: the decisions the last word rules still make (router plan, 1 Dec
    # 2026, groups 1-6). Measured before each group's rules are deleted, and after; worded unlike the rules' own words on purpose
    has_evidence = sorted({r["member_id"] for r in q("SELECT DISTINCT member_id FROM evidence")})
    some = lambda xs, n: rnd.sample(xs, min(n, len(xs)))   # noqa: E731
    two_named = some(with_comments, 2)
    # 1 what MEPs themselves say (their records and own posts), speeches alone, and the commenters as the control
    for who_kind, phrase, ids in [("named MEP", m["name_en"], [m["member_id"]]) for m in two_named] + \
            [("EP group", f"{short(g)} MEPs", by(ep_group=g)) for g in ("European People's Party (EPP)", "Patriots for Europe (PfE)")]:
        for w in ("What do {who} themselves say about vaping?", "has {who} argued anything in public about the smoking ban",
                  "In their own words: where do {who} stand on tobacco taxes?"):
            cases.append({"kind": "[meaning 1] own words", "q": w.format(who=phrase), "ids": ids, "check": "own words"})
    for m in two_named:
        for w in ("What did {who} say in plenary speeches about tobacco?", "{who}'s speeches in the chamber on excise duties"):
            cases.append({"kind": "[meaning 1] speeches only", "q": w.format(who=m["name_en"]), "ids": [m["member_id"]], "check": "speeches"})
    for g in ("European People's Party (EPP)", "Patriots for Europe (PfE)"):
        for w in ("What do people in the comments say about {who}' views on vaping?", "commenters' reactions to what {who} say about tobacco taxes"):
            cases.append({"kind": "[meaning 1] commenters (control)", "q": w.format(who=f"{short(g)} MEPs"), "ids": by(ep_group=g), "check": "commenters"})
    # 2 a change over time: its direction and the stance it is about
    for d, st, wordings in (("up", "supportive", ["Which MEPs saw the biggest rise in supportive comments since March 2026?",
                                                   "whose backing among commenters went up the most over the last three months",
                                                   "who gained the most positive comments compared with the autumn"]),
                            ("down", "supportive", ["Whose supportive comments dropped most since March 2026?",
                                                    "which MEPs lost the most goodwill in their comments over the last three months",
                                                    "biggest slide in positive comments since the autumn?"]),
                            ("up", "critical", ["Which MEPs saw criticism in their comments climb most since March 2026?",
                                                "whose negative comments went up the most over the last three months",
                                                "who attracted increasingly hostile comments since the autumn"]),
                            ("down", "critical", ["Whose criticism in the comments fell most since March 2026?",
                                                  "which MEPs got fewer negative comments over the last three months than before",
                                                  "biggest easing of hostile comments since the autumn?"])):
        for w in wordings:
            cases.append({"kind": f"[meaning 2] change · {d} · {st}", "q": w, "ids": None, "check": f"change {d} {st}"})
    # 3 favourable to tobacco = the industry side, ranked by ties; favourable to tobacco control = the control side
    for w in ("Who are the most favourable MEPs towards tobacco?", "which MEPs are friendliest to the tobacco industry",
              "rank the MEPs most sympathetic to the tobacco sector"):
        cases.append({"kind": "[meaning 3] favourable · industry", "q": w, "ids": None, "check": "favourable industry"})
    for w in ("Who are the MEPs most favourable to tobacco control?", "which MEPs push hardest against the tobacco industry"):
        cases.append({"kind": "[meaning 3] favourable · control", "q": w, "ids": None, "check": "favourable control"})
    crit = [m["member_id"] for m in members if m["tobacco_seat"] in ("Tobacco-control · strong", "Tobacco-control · some")]
    hist_c = [{"role": "user", "content": "Who are the most critical voices against tobacco?"},
              {"role": "assistant", "content": f"(answer about {len(crit)} MEPs)\n\n[Listed under this answer, in order: "
               + "; ".join(f"{k}. {store.by_id[i]['name_en']}" for k, i in enumerate(crit, 1)) + "]"}]
    for w in ("and who are most favourable?", "and the friendliest to the industry?"):
        cases.append({"kind": "[meaning 3] favourable · follow-up", "q": w, "ids": None, "check": "favourable industry new", "history": hist_c})
    # 4 the tobacco categories, as people say them (the members from the data)
    for seat, wordings in (("Industry ties · strong", ["Which MEPs have deep links with tobacco companies?", "MEPs heavily tied to big tobacco"]),
                           ("Industry ties · some", ["Which MEPs have a few links to the tobacco industry, but not strong ones?",
                                                     "MEPs with only limited tobacco industry ties"]),
                           ("Tobacco-control · strong", ["Which MEPs are firmly on the tobacco-control side?"]),
                           ("Tobacco-control · some", ["Which MEPs lean somewhat towards tobacco control?", "MEPs with some tobacco-control record, not a strong one"]),
                           ("Mixed evidence", ["Which MEPs have evidence pointing both ways on tobacco?", "MEPs whose tobacco record is mixed"]),
                           ("Met tobacco-industry representatives only", ["Which MEPs met the tobacco industry but have nothing more on record?",
                                                                          "MEPs whose only tobacco link is a meeting with industry representatives"])):
        for w in wordings:
            cases.append({"kind": "[meaning 4] category", "q": w, "ids": by(tobacco_seat=seat), "check": "any"})
    # "the strongest …" reads as a ranking too: the category, or the MEPs ranked by their control evidence (both right; 1 Dec 2026)
    cases.append({"kind": "[meaning 4] category", "q": "the strongest anti-tobacco campaigners among MEPs", "ids": None,
                  "check": "control category or ranking"})
    both = sorted(by(tobacco_seat="Industry ties · strong") + by(tobacco_seat="Industry ties · some"))
    for w in ("Which MEPs have ties to the tobacco industry?", "list the industry-aligned MEPs"):
        cases.append({"kind": "[meaning 4] category · both strengths", "q": w, "ids": both, "check": "any"})
    for w in ("Which MEPs met tobacco industry representatives?", "who has had meetings with tobacco companies",
              "MEPs that sat down with tobacco lobbyists"):
        cases.append({"kind": "[meaning 4] met (evidence, no category)", "q": w, "ids": None, "check": "met evidence"})
    # 5 table details: the part and the whole, only MEPs with evidence, no comments, a vote position counted or listed
    for st in ("Italy", "Poland"):
        for w in ("How many {g} have strong tobacco ties, and how many are there in all?", "what share of {g} have strong tobacco industry ties",
                  "out of all {g}, how many are strongly tied to the tobacco industry"):
            cases.append({"kind": "[meaning 5] the part and the whole", "q": w.format(g=f"{ADJ[st]} MEPs"), "ids": by(member_state_name=st),
                          "check": "with total"})
    # the whole a described group, the MEPs searched for tobacco ties (c-long-01, 3 Dec 2026): worded unlike the router's example
    for w in ("how many MEPs did the tobacco search cover, and of those how many are strongly tied?",
              "Total MEPs screened for tobacco links vs. the number with strong ties?",
              "Of everyone looked at for tobacco ties, how many is that, and how many turned out strongly linked to the industry?"):
        cases.append({"kind": "[meaning 5] the part and the whole (searched)", "q": w, "ids": None, "check": "with total searched"})
    for st in ("Germany", "Portugal"):
        w = "How many {g} were screened for tobacco ties, and how many of them are strongly tied?"
        cases.append({"kind": "[meaning 5] the part and the whole (searched)", "q": w.format(g=f"{ADJ[st]} MEPs"),
                      "ids": by(member_state_name=st), "check": "with total searched"})
    for w in ("Which MEPs have any tobacco evidence?", "list every MEP with a tobacco record on file", "MEPs with at least one piece of tobacco evidence"):
        cases.append({"kind": "[meaning 5] only MEPs with evidence", "q": w, "ids": None, "check": "with evidence"})
    for w in ("Which MEPs have no analysed comments?", "MEPs without a single comment in the data", "who has zero comments analysed"):
        cases.append({"kind": "[meaning 5] no comments", "q": w, "ids": None, "check": "no comments"})
    for g in ("European People's Party (EPP)", "Patriots for Europe (PfE)"):
        cases.append({"kind": "[meaning 5] vote · count", "q": f"How many {short(g)} MEPs voted against the tobacco excise recast?", "ids": None,
                      "check": "vote count"})
        cases.append({"kind": "[meaning 5] vote · list", "q": f"Which {short(g)} MEPs voted against the tobacco excise recast?", "ids": None,
                      "check": "vote list"})
    # 6 who, against the conversation: the group as a whole, the others of a party, a new ranking, a correction
    for g in ("European Conservatives and Reformists (ECR)", "European People's Party (EPP)", "Patriots for Europe (PfE)"):
        m = rnd.choice([x for x in members if x["ep_group"] == g and x.get("analysis_id")])
        hist = [{"role": "user", "content": f"What tobacco evidence is there on {m['name_en']}?"}, {"role": "assistant", "content": "(answer)"}]
        cases.append({"kind": "[meaning 6] the group as a whole", "q": f"and the {short(g)} group as a whole?", "ids": by(ep_group=g),
                      "check": "any", "history": hist, "focus": [m["member_id"]]})
    for party, said in (("FRATELLI D' ITALIA", "Fratelli d'Italia"), ("Partido Popular", "Partido Popular"), ("Rassemblement national", "Rassemblement National")):
        m = rnd.choice([x for x in members if x["party"] == party and x.get("analysis_id")])
        hist = [{"role": "user", "content": f"What do commenters say about {m['name_en']}?"}, {"role": "assistant", "content": "(answer)"}]
        cases.append({"kind": "[meaning 6] the others of the party", "q": f"do the same for the other {said} MEPs",
                      "ids": sorted(set(by(party=party)) - {m["member_id"]}), "check": "commenters", "history": hist, "focus": [m["member_id"]]})
    for s_ in ("Italy", "Germany"):
        listed = by(member_state_name=s_, tobacco_seat=STRONG)
        hist = [{"role": "user", "content": f"Which {ADJ[s_]} MEPs have strong tobacco industry ties?"},
                {"role": "assistant", "content": f"(answer about {len(listed)} MEPs)\n\n[Listed under this answer, in order: "
                 + "; ".join(f"{k}. {store.by_id[i]['name_en']}" for k, i in enumerate(listed, 1)) + "]"}]
        cases.append({"kind": "[meaning 6] a new ranking after a list", "q": "and who has the most followers overall?",
                      "ids": sorted(m["member_id"] for m in members), "check": "ranking new", "history": hist})
    for s_ in ("Sweden", "Germany", "Italy"):
        a_list = [i for i in by(member_state_name=s_) if i in set(has_evidence)]
        gs = [g for g, n in collections.Counter(store.by_id[i]["ep_group"] for i in a_list).most_common() if n >= 1]
        if len(gs) < 2:
            continue
        g1, g2 = gs[0], gs[1]
        b_list = [i for i in a_list if store.by_id[i]["ep_group"] == g1]
        lst = lambda ids: "; ".join(f"{k}. {store.by_id[i]['name_en']}" for k, i in enumerate(ids, 1))   # noqa: E731
        hist = [{"role": "user", "content": f"Which {ADJ[s_]} MEPs have tobacco evidence on file?"},
                {"role": "assistant", "content": f"(answer)\n\n[Listed under this answer, in order: {lst(a_list)}]"},
                {"role": "user", "content": f"only the {short(g1)} ones"},
                {"role": "assistant", "content": f"(answer)\n\n[Listed under this answer, in order: {lst(b_list)}]"}]
        cases.append({"kind": "[meaning 6] a correction", "q": f"no, I meant the {short(g2)} ones", "history": hist, "check": "any",
                      "ids": sorted(i for i in a_list if store.by_id[i]["ep_group"] == g2)})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for k, v in by_kind.items() if A.kinds in k for c in (v[:A.n] if A.n else v)]


def asks(m1, m2, dependent):
    """Two asks with these kinds of material (the router's `asks`, phase 4). dependent: the second is about the MEPs the first one
    selects ("which … voted against, and what do THEIR commenters say"), so it must build on it; when both name the same group
    ("Italian MEPs … what those MEPs post") either reading covers the same MEPs (1 Dec 2026: requiring it marked right readings wrong)."""
    def ok(r):
        a = r.get("asks") or []
        # (an ask's material is one string, router.schema: iterating it gave its letters, and no case could pass; 1 Dec 2026)
        mats = {m for x in a for m in ([x["material"]] if isinstance(x.get("material"), str) else x.get("material") or [])}
        return len(a) >= 2 and {m1, m2} <= mats and (not dependent or any(x.get("uses_previous") for x in a[1:]))
    return ok


CHECKS = {"any": lambda r: True, **{f"asks {a}+{b}": asks(a, b, (a, b) in (("votes", "comments"), ("evidence", "comments"), ("evidence", "votes"))) for a, b in
                                    (("votes", "comments"), ("comments", "own_posts"), ("evidence", "comments"), ("votes", "own_posts"), ("evidence", "votes"))},
          "topic counts platform": topic_counts("platform"), "topic counts party": topic_counts("party"), **{k: v[1] for k, v in MATERIAL.items()}, **{k: v[1] for k, v in GROUP_KINDS.items()}, "two asks": two_asks,
          "topic counts ep_group": topic_counts("ep_group"), "topic counts member_state": topic_counts("member_state"),
          "average member_state": table_metric("avg", "member_state")}


# [meaning N] checks: what a right reading of each has (router plan, 1 Dec 2026)
def change(d, st):
    return lambda r: r.get("query_type") == "change_over_time" and (r.get("change") or {}).get("direction") == d \
        and (r.get("change") or {}).get("stance") == st


def favourable(side, new_list=False):
    def ok(r):
        t = r.get("table") or {}
        right = (t.get("order_by"), t.get("desc")) == (("tie_score", True) if side == "industry" else ("control_evidence", True))
        return r.get("query_type") == "count_rank" and right and (not new_list or not r.get("listed_ref"))
    return ok


def meaning_checks():
    t = lambda r: r.get("table") or {}   # noqa: E731
    return {
        "own words": lambda r: r.get("own_words") is True and {"evidence", "own_posts"} <= set(r.get("point_type") or []),
        "speeches": lambda r: set(r.get("point_type") or []) == {"plenary"},
        **{f"change {d} {st}": change(d, st) for d in ("up", "down") for st in ("supportive", "critical")},
        "favourable industry": favourable("industry"), "favourable control": favourable("control"),
        "favourable industry new": favourable("industry", True),
        "met evidence": lambda r: bool(r.get("evidence_types")) and not any(s.startswith("Met ") for s in r.get("tobacco_seat") or []),
        "with total": lambda r: t(r).get("group_by") == "tobacco_seat" and not r.get("tobacco_seat"),
        "with total searched": lambda r: t(r).get("group_by") == "tobacco_seat" and not r.get("tobacco_seat") and r.get("tobacco_searched") is True,
        "with evidence": lambda r: r.get("query_type") == "count_rank" and "evidence" in (r.get("point_type") or []) and not r.get("tobacco_seat"),
        "no comments": lambda r: (t(r).get("order_by"), t(r).get("desc")) == ("comments_total", False),
        "vote count": lambda r: t(r).get("target") == "votes" and t(r).get("metric") == "count" and t(r).get("vote_position") == "against",
        "vote list": lambda r: t(r).get("target") == "votes" and t(r).get("metric") == "list" and t(r).get("vote_position") == "against",
        "ranking new": lambda r: ranked(r) and not r.get("listed_ref"),
        "control category or ranking": lambda r: effective(r) == by(tobacco_seat="Tobacco-control · strong")
        or ((t(r).get("order_by"), t(r).get("desc")) == ("control_evidence", True) and ranked(r)),
    }


CHECKS.update(meaning_checks())


def judge(case):
    try:
        r = asyncio.run(router.route(case["q"], case.get("history") or [], store, focus_members=case.get("focus")))
    except Exception as e:   # noqa: BLE001
        return {**case, "ok": False, "why": f"{type(e).__name__}: {e}"[:200]}
    why = []
    if not CHECKS[case["check"]](r):
        why.append(f"material/kind: type {r.get('query_type')}, points {r.get('point_type')}, sources {r.get('suggested_sources')}, "
                   f"table {json.dumps(r.get('table'))[:160]}, own_words {r.get('own_words')}")
    if case["ids"] is not None:
        got = effective(r)
        if (not set(got) <= set(case["ids"]) or not got) if case.get("subset") else got != sorted(case["ids"]):
            why.append(f"who: {len(got)} MEPs, expected {len(case['ids'])}")
    return {**case, "ok": not why, "why": "; ".join(why)}


def main():
    cases = [c for c in build() for _ in range(A.repeat)]
    print(f"{len(cases)} questions · router from {CODE}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(A.workers) as pool:
        done = list(pool.map(judge, cases))
    kinds = collections.defaultdict(lambda: [0, 0])
    for d in done:
        kinds[d["kind"]][0] += d["ok"]
        kinds[d["kind"]][1] += 1
    known = [d for d in done if not d["kind"].startswith("[")]   # [new] and [meaning N] kinds are reported on their own
    ok_known = sum(d["ok"] for d in known)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports", f"router_bank_{A.label or os.path.basename(CODE)}_{stamp}")
    os.makedirs(os.path.dirname(base), exist_ok=True)
    lines = [f"# Router bank: {os.path.basename(CODE)} ({stamp})", "",
             f"Existing kinds: **{ok_known}/{len(known)} read right ({100 * ok_known / max(1, len(known)):.0f}%)**", "",
             "| kind | right | of | % |", "|---|---|---|---|"]
    lines += [f"| {k} | {a} | {b} | {100 * a / b:.0f}% |" for k, (a, b) in sorted(kinds.items())]
    lines += ["", "## Misses", ""] + [f"- **{d['kind']}** · {d['q']}  \n  {d['why']}" for d in done if not d["ok"]]
    open(base + ".md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    open(base + ".jsonl", "w", encoding="utf-8").write("\n".join(json.dumps(d, ensure_ascii=False) for d in done) + "\n")
    print(f"\nexisting kinds: {ok_known}/{len(known)} ({100 * ok_known / max(1, len(known)):.0f}%)")
    for k, (a, b) in sorted(kinds.items()):
        print(f"  {a:>3}/{b:<3} {k}")
    print(f"report: {base}.md")


if __name__ == "__main__":
    main()
