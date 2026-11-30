"""Cases generated from the data, through the REAL router and search (no answer step), as KAI's chat_tests --no-answer: one fix,
all its similar cases. Each case is a short chat; the turns carry the known names, the pending "which one?" names, the focus and
the history as the panel does (the assistant's turn is the fixed reply, or a stand-in with the list under the answer).

  ../.venv/bin/python -u router_cases.py names            # shared surnames, choices, corrections, families, plurals, accents
  ../.venv/bin/python -u router_cases.py names --n 10     # at most 10 cases per kind (a quick look)
  ../.venv/bin/python -u router_cases.py names --repeat 3 # each case 3 times: the router varies (a choice failed 2 runs in 8)
  ../.venv/bin/python -u router_cases.py lists            # a list, then narrowing it, a correction ("no, I meant …"), follow-ups
  ../.venv/bin/python -u router_cases.py topics           # the topics of the MEPs' own posts: one MEP's, a topic's posts, who posts about it
Cost: one router call per turn (gpt-6-luna, ~$0.0005) + a query embedding: a run of ~150 turns is ~$0.10 on OpenAI.
--answers: every turn with its real answer and source check (~$0.025 a turn), for follow-ups that lean on what the answer said
(a stand-in answer made "no, I meant the Lega ones" pass on code that fails it 5 runs in 10 with the real answer).
Writes reports/router_cases_<what>_<time>.md (every case, every turn) and .jsonl. Expected values come from the member list
(who has the surname, who is in which group), never from the code under test. Nothing in the app or the data changes.
"""
import argparse
import collections
import concurrent.futures
import datetime
import json
import os
import random
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ.setdefault("RATE_LIMIT_PER_MIN", "100000")

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402
from app.country import C  # noqa: E402
from app.names import NOT_BARE, name_key, surname_parts  # noqa: E402
from app.store import name_parts  # noqa: E402
from eval_questions import FIXED_PREFIXES, carry, panel_history  # noqa: E402  (what the panel sends: the two newest lists, the newest sources)

NO_MATCH = ("No MEPs match", "There are no", "None of the")
WHO_FILTERS = ("party", "ep_group", "member_state", "tobacco_seat")


def plain(s):
    """How people type a name: no accents, lower case."""
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)).replace("ł", "l").replace("Ł", "L").lower()


def title(w):
    return w[:1].upper() + w[1:].lower()


# ---------------------------------------------------------------- the names cases, from the member list
def names_cases(store, n):
    rnd = random.Random(27)
    members = store.members
    by_part = collections.defaultdict(list)     # a surname word as people write it -> the members who have it
    whole = collections.defaultdict(list)
    for m in members:
        sur = name_parts(m["name_en"])[1]
        whole[name_key(sur)].append(m)
        for w in {sur} | set(surname_parts(sur)):
            if w.lower() not in NOT_BARE and " " not in w and "-" not in w:
                by_part[name_key(w)].append(m)
    shown = {name_key(w): w for m in members for w in [name_parts(m["name_en"])[1]] + surname_parts(name_parts(m["name_en"])[1])}
    first = collections.defaultdict(list)   # a surname word that is also someone's first name: they can be meant too ("David")
    for m in members:   # the whole first name and, for a first name of two words, each word ("Bogdan" for Bogdan Andrzej)
        g = name_parts(m["name_en"])[0]
        for w in {g} | (set(g.split()) if len(g.split()) > 1 else set()):
            first[name_key(w)].append(m)
    for k in list(by_part):
        by_part[k] = list({c["member_id"]: c for c in by_part[k] + first.get(k, [])}.values())
    shared = {k: v for k, v in by_part.items() if len(v) > 1 and len(k) >= 3}
    alias = {g: next((a for a in al if len(a) <= 5), al[0]) for g, al in C["parties"]["aliases"].items()}
    adjective = {s: a for a, s in (C["institution"].get("member_state_adjectives") or {}).items()}
    ordinal = ["first", "second", "third"]

    def descriptors(cands):
        """For each candidate, a description only it fits among them (group, member state), else its place in the list."""
        out = {}
        for i, m in enumerate(cands):
            g = [c for c in cands if c["ep_group"] == m["ep_group"]]
            s = [c for c in cands if c["member_state_name"] == m["member_state_name"]]
            if len(g) == 1 and m["ep_group"] in alias:
                a = alias[m["ep_group"]]
                out[m["member_id"]] = f"the one from the {a.upper() if len(a) <= 4 else a}"
            elif len(s) == 1 and m["member_state_name"] in adjective:
                out[m["member_id"]] = f"the {adjective[m['member_state_name']]} one"
            elif i < 3:
                out[m["member_id"]] = f"the {ordinal[i]} one"
        return out

    cases = []

    def add(kind, turns, note):
        cases.append({"kind": kind, "turns": turns, "note": note})

    ask = lambda word: f"What is on file about {word} and tobacco?"   # noqa: E731  (a fast path: the tobacco record)
    for k, cands in list(shared.items()):
        word = title(shown.get(k, k))
        ids = sorted(c["member_id"] for c in cands)
        add("shared surname asks", [{"q": ask(word), "asks": ids}], f"{len(cands)} MEPs have '{word}'")
        if plain(word) != word.lower():
            add("shared surname asks (typed without accents)", [{"q": ask(plain(word)), "asks": ids}], f"'{plain(word)}'")
        add("shared surname asks (commenters)", [{"q": f"What do commenters say about {word}?", "asks": ids}], "the comment path")
    # a choice among the offered MEPs, then a correction to another one
    for k, cands in list(shared.items()):
        word, d = title(shown.get(k, k)), descriptors(cands)
        picks = [c for c in cands if c["member_id"] in d]
        for c in picks[:2]:
            add("a choice by description", [{"q": ask(word), "asks": sorted(x["member_id"] for x in cands)},
                                            {"q": d[c["member_id"]], "members": [c["member_id"]], "no_filters": True}],
                f"'{word}' -> {d[c['member_id']]}")
        if len(picks) >= 2:
            a, b = picks[0], picks[1]
            add("a correction after a choice", [{"q": ask(word), "asks": sorted(x["member_id"] for x in cands)},
                                                {"q": d[a["member_id"]], "members": [a["member_id"]], "no_filters": True},
                                                {"q": f"no, I meant {d[b['member_id']]}", "members": [b["member_id"]], "no_filters": True}],
                f"'{word}': {d[a['member_id']]}, then {d[b['member_id']]}")
            add("a correction, then back to the name later", [
                {"q": ask(word), "asks": sorted(x["member_id"] for x in cands)},
                {"q": d[a["member_id"]], "members": [a["member_id"]]},
                {"q": f"no, I meant {d[b['member_id']]}", "members": [b["member_id"]]},
                {"q": "what do commenters say about them on Facebook?", "members": [b["member_id"]]},
                {"q": f"and what does {word} post on Facebook?", "members": [b["member_id"]]}],
                f"'{word}' stays the corrected one two turns later")
    # "now <surname>" in the middle of a chat, then a first name as the answer (one that other MEPs have too), then a follow-up
    other = next(m for m in members if len(whole[name_key(name_parts(m["name_en"])[1])]) == 1)
    for k, cands in list(shared.items()):
        word = title(shown.get(k, k))
        for c in cands[:2]:
            g = name_parts(c["name_en"])[0].split()[0]
            if sum(1 for x in cands if name_parts(x["name_en"])[0].split()[0] == g) != 1:
                continue
            add("a first name answers 'which one?' mid-chat", [
                {"q": ask(name_parts(other["name_en"])[0] + " " + title(name_parts(other["name_en"])[1])), "members": [other["member_id"]]},
                {"q": f"now {word}", "asks": sorted(x["member_id"] for x in cands)},
                {"q": g, "members": [c["member_id"]]},
                {"q": "what does this MEP post on Facebook?", "members": [c["member_id"]]}],
                f"'now {word}', then '{g}'" + (f" ({len(first.get(name_key(g), []))} MEPs called {g})" if len(first.get(name_key(g), [])) > 1 else ""))
    # a family: one member by full name, then the other by first name only
    for k, cands in whole.items():
        if len(cands) < 2 or len({name_key(name_parts(c["name_en"])[0]) for c in cands}) < len(cands):
            continue
        a, b = cands[0], cands[1]
        ga, gb = name_parts(a["name_en"])[0], name_parts(b["name_en"])[0]
        sur = title(name_parts(a["name_en"])[1])
        add("a first name after its family", [{"q": ask(f"{ga} {sur}"), "members": [a["member_id"]]},
                                              {"q": f"and {gb.split()[0]}?", "members": [b["member_id"]]}],
            f"{ga} {sur}, then '{gb.split()[0]}'")
        if len(cands) == 2 and not first.get(k):   # "the two Davids" can be any two Davids
            add("a plural surname means all of them", [{"q": f"Compare the tobacco records of the two {sur}s", "members": sorted(c["member_id"] for c in cands)}],
                f"'the two {sur}s'")
    # unique names, typed without accents: must still go straight to the one member
    accented = [m for m in members if plain(m["name_en"]) != m["name_en"].lower()]
    for m in rnd.sample(accented, min(len(accented), 3 * n)):
        given, sur = name_parts(m["name_en"])
        if len(whole[name_key(sur)]) > 1:
            continue
        add("a full name without accents", [{"q": ask(plain(f"{given} {sur}")), "members": [m["member_id"]]}], plain(f"{given} {sur}"))
    uniq_parts = [(k, v[0]) for k, v in by_part.items() if len(v) == 1 and k not in whole and len(k) >= 4]
    for k, m in rnd.sample(uniq_parts, min(len(uniq_parts), n)):
        add("one part of a long surname", [{"q": ask(title(shown.get(k, k))), "members": [m["member_id"]]}], f"'{title(shown.get(k, k))}' -> {m['name_en']}")
    # a first name alone, with no family in the conversation, that several MEPs have: asks
    given = collections.defaultdict(list)
    for m in members:
        given[name_key(name_parts(m["name_en"])[0].split()[0])].append(m)
    many = [v for v in given.values() if len(v) >= 3]
    for v in rnd.sample(many, min(len(many), n)):
        g = name_parts(v[0]["name_en"])[0].split()[0]
        add("a first name alone asks", [{"q": ask(g), "asks_any": True}], f"'{g}': {len(v)} MEPs")
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


# ---------------------------------------------------------------- the lists cases: narrowing a list and correcting it
STRONG = "Industry ties · strong"


def lists_cases(store, n):
    members = store.members
    alias = {g: next((a for a in al if len(a) <= 5), al[0]) for g, al in C["parties"]["aliases"].items()}
    adj = {s: a for a, s in (C["institution"].get("member_state_adjectives") or {}).items()}
    ids = lambda ms: sorted(m["member_id"] for m in ms)   # noqa: E731
    say = lambda g: (re.search(r"\(([^()]+)\)\s*$", g) or [None, g.split()[0]])[1]   # noqa: E731  (the group's own short name: PfE, S&D, Renew)
    cases = []
    for state in sorted({m["member_state_name"] for m in members}):
        base = [m for m in members if m["member_state_name"] == state and m["tobacco_seat"] == STRONG]
        groups = [g for g in dict.fromkeys(m["ep_group"] for m in base) if g in alias]
        parties = [p for p in dict.fromkeys(m["party"] for m in base) if p]
        if len(base) < 3 or state not in adj:
            continue
        t1 = {"q": f"Which {adj[state]} MEPs have strong tobacco industry ties?", "effective": ids(base)}
        if len(groups) >= 2:
            g1, g2 = groups[0], groups[1]
            in1, in2 = [m for m in base if m["ep_group"] == g1], [m for m in base if m["ep_group"] == g2]
            cases.append({"kind": "a correction of a narrowed list (groups)", "note": f"{state}: {say(g1)} -> no, {say(g2)}", "turns": [
                t1, {"q": f"only the {say(g1)} ones", "effective": ids(in1)},
                {"q": f"no, I meant the {say(g2)} ones", "effective": ids(in2)},
                {"q": "what do commenters say about them?", "effective": ids(in2)}]})
            cases.append({"kind": "a correction with 'instead'", "note": f"{state}: {say(g1)}, then {say(g2)} instead", "turns": [
                t1, {"q": f"only the {say(g1)} ones", "effective": ids(in1)},
                {"q": f"the {say(g2)} ones instead", "effective": ids(in2)}]})
            cases.append({"kind": "narrowing without a correction keeps narrowing", "note": f"{state}: {say(g1)}, then a follow-up", "turns": [
                t1, {"q": f"only the {say(g1)} ones", "effective": ids(in1)},
                {"q": "what do commenters say about them on Facebook?", "effective": ids(in1)}]})
        if len(parties) >= 2:
            p1, p2 = parties[0], parties[1]
            in1, in2 = [m for m in base if m["party"] == p1], [m for m in base if m["party"] == p2]
            cases.append({"kind": "a correction of a narrowed list (parties)", "note": f"{state}: {p1} -> no, {p2}", "turns": [
                t1, {"q": f"only the {p1} ones", "effective": ids(in1)},
                {"q": f"no, I meant the {p2} ones", "effective": ids(in2)},
                {"q": "how many is that?", "effective": ids(in2)}]})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


# ---------------------------------------------------------------- the votes cases: which file, final or amendments, who
VOTE_ASKED = {   # how people name each file (one name per file, as the country file lists it), and both excise files together
    "smoke": ("the smoke-free recommendation", ["Council's recommendation on smoke- and aerosol-free environments"]),
    "ga": ("the general arrangements for tobacco excise", ["General arrangements for excise duty applied to tobacco and tobacco related products"]),
    "sr": ("the tobacco excise recast", ["Structure and rates of excise duty applied to tobacco and tobacco related products (recast)"]),
    "tax": ("tobacco taxes", ["General arrangements for excise duty applied to tobacco and tobacco related products",
                              "Structure and rates of excise duty applied to tobacco and tobacco related products (recast)"]),
}


def votes_cases(store, n):
    marks = (C.get("votes") or {}).get("final_vote_marks") or []
    adj = {s: a for a, s in (C["institution"].get("member_state_adjectives") or {}).items()}
    short = lambda g: (re.search(r"\(([^()]+)\)\s*$", g) or [None, g.split()[0]])[1]   # noqa: E731

    def expected(files, final=True, where="", params=()):
        cond = " OR ".join("v.file LIKE %s" for _ in marks)
        sql = (f"SELECT split_part(v.file, ' — ', 1) AS f, v.position, count(*) AS n FROM votes v JOIN members m USING (member_id) "
               f"WHERE split_part(v.file, ' — ', 1) = ANY(%s) AND {'' if final else 'NOT '}({cond}){where} GROUP BY 1, 2")
        rows = store.pool.rows(sql, [files] + [f"%{x}%" for x in marks] + list(params))
        # several files: per file and position ("file|position"), as the table splits them; one file: per position
        return {(f"{r['f']}|{r['position']}" if len(files) > 1 else r["position"]): r["n"] for r in rows}
    def members_on_all(pos, files):   # distinct MEPs (two files: one MEP can abstain on both)
        cond = " OR ".join("v.file LIKE %s" for _ in marks)
        return store.pool.rows(f"SELECT count(DISTINCT v.member_id) AS n FROM votes v WHERE split_part(v.file, ' — ', 1) = ANY(%s) AND ({cond}) "
                               f"AND v.position = %s", [files] + [f"%{x}%" for x in marks] + [pos])[0]["n"]
    cases = []
    for key, (said, files) in VOTE_ASKED.items():
        cases.append({"kind": "how MEPs voted on a file", "note": said, "turns": [{"q": f"How did MEPs vote on {said}?", "positions": expected(files)}]})
        cases.append({"kind": "the amendments, when asked", "note": said, "turns": [
            {"q": f"How did MEPs vote on the amendments to {said}?", "positions": expected(files, final=False)}]})
        cases.append({"kind": "how many abstained", "note": said, "turns": [   # one position asked: those MEPs counted
            {"q": f"How many MEPs abstained on {said}?", "table_members": members_on_all("abstention", files)}]})
        for state in ("Germany", "Italy", "Poland"):
            cases.append({"kind": "one member state's MEPs", "note": f"{state}, {said}", "turns": [
                {"q": f"How did {adj[state]} MEPs vote on {said}?", "positions": expected(files, where=" AND m.member_state_name = %s", params=[state])}]})
        for g in ("European People's Party (EPP)", "Patriots for Europe (PfE)", "Renew Europe"):
            cases.append({"kind": "one EP group's MEPs", "note": f"{short(g)}, {said}", "turns": [
                {"q": f"How did {short(g)} MEPs vote on {said}?", "positions": expected(files, where=" AND m.ep_group = %s", params=[g])}]})
        cases.append({"kind": "'why did … vote against' is the votes table", "note": said, "turns": [
            {"q": f"Why did the Renew MEPs vote against {said}?",
             "positions": expected(files, where=" AND m.ep_group = %s", params=["Renew Europe"])}]})
        def members_on(pos, where="", params=()):
            cond = " OR ".join("v.file LIKE %s" for _ in marks)
            return store.pool.rows(f"SELECT count(DISTINCT v.member_id) AS n FROM votes v JOIN members m USING (member_id) WHERE "
                                   f"split_part(v.file, ' — ', 1) = ANY(%s) AND ({cond}) AND v.position = %s{where}",
                                   [files] + [f"%{x}%" for x in marks] + [pos] + list(params))[0]["n"]
        if key != "tax":
            cases.append({"kind": "a vote combined with a tobacco category", "note": f"against {said}, strong ties", "turns": [
                {"q": f"Of the MEPs who voted against {said}, how many have strong tobacco industry ties?",
                 "table_members": members_on("against", " AND m.tobacco_seat = %s", ["Industry ties · strong"])}]})
            cases.append({"kind": "a vote combined with a tobacco category", "note": f"for {said}, strong ties", "turns": [
                {"q": f"How many MEPs with strong industry ties voted for {said}?",
                 "table_members": members_on("for", " AND m.tobacco_seat = %s", ["Industry ties · strong"])}]})
            cases.append({"kind": "the MEPs who voted one way, listed", "note": f"Italian, for {said}", "turns": [
                {"q": f"Which Italian MEPs voted for {said}?", "table_members": members_on("for", " AND m.member_state_name = %s", ["Italy"])}]})
            cases.append({"kind": "the MEPs who voted one way, listed", "note": f"abstained, {said}", "turns": [
                {"q": f"Which MEPs abstained on {said}?", "table_members": members_on("abstention")}]})
        many = ["vote_file"] if len(files) > 1 else []
        cases.append({"kind": "each group's votes, per position (and file)", "note": said, "turns": [
            {"q": f"How did each EP group vote on {said}?", "table_keys": ["ep_group", "position"] + many}]})
        cases.append({"kind": "each group's votes, per position (and file)", "note": f"member states, {said}", "turns": [
            {"q": f"How did MEPs from each member state vote on {said}?", "table_keys": ["member_state", "position"] + many}]})
        cases.append({"kind": "commenters on the votes stay a comment search", "note": said, "turns": [
            {"q": f"What do commenters say about how MEPs voted on {said}?", "not_votes_table": True}]})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


# ---------------------------------------------------------------- the dates cases: what a period phrase means
PERIODS = [   # the phrase -> (date_from, date_to) it means (the words' meaning, not data)
    ("since 2024", ("2024-01-01", None)), ("since March 2026", ("2026-03-01", None)), ("after 2025", ("2026-01-01", None)),
    ("since the start of 2026", ("2026-01-01", None)), ("before 2026", (None, "2025-12-31")), ("until June 2026", (None, "2026-06-30")),
    ("in 2025", ("2025-01-01", "2025-12-31")), ("in September 2026", ("2026-09-01", "2026-09-30")),
    ("between March and May 2026", ("2026-03-01", "2026-05-31")), ("from January to March 2026", ("2026-01-01", "2026-03-31")),
]


def dates_cases(store, n):
    cases = []
    for phrase, want in PERIODS:
        for kind, q in (("commenters, a period", f"What do commenters criticise MEPs for {phrase}?"),
                        ("one MEP's Facebook posts, a period", f"What did Silvia Sardone post about on Facebook {phrase}?"),
                        ("tobacco evidence, a period", f"Which MEPs met tobacco companies {phrase}?")):
            cases.append({"kind": kind, "note": phrase, "turns": [{"q": q, "period": list(want), "found": want[1] is None or want[1] >= "2025-11-01"}]})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


# ---------------------------------------------------------------- the shapes cases: counts, lists and follow-ups the router left half-done
def shapes_cases(store, n):
    members = store.members
    short = lambda g: (re.search(r"\(([^()]+)\)\s*$", g) or [None, g.split()[0]])[1]   # noqa: E731
    adj = {s: a for a, s in (C["institution"].get("member_state_adjectives") or {}).items()}
    holders = {r["member_id"] for r in store.q("SELECT DISTINCT member_id FROM evidence WHERE point_type IN ('evidence', 'plenary')")}
    met = {r["member_id"] for r in store.q("SELECT DISTINCT member_id FROM evidence WHERE evidence_type LIKE 'Meeting:%'")}
    cases = []
    for q in ("List every MEP with tobacco evidence and what their evidence is.", "Which MEPs have tobacco evidence?",
              "Name all the MEPs who have any tobacco evidence.", "How many MEPs have tobacco evidence?"):
        cases.append({"kind": "MEPs with tobacco evidence", "note": q, "turns": [{"q": q, "table_members": len(holders)}]})
    groups = [g for g in C["parties"]["aliases"] if any(m["ep_group"] == g for m in members)]
    for g in groups:
        size = sum(1 for m in members if m["ep_group"] == g)
        cases.append({"kind": "a count and its whole", "note": short(g), "turns": [
            {"q": f"How many {short(g)} MEPs have strong tobacco industry ties, and how many {short(g)} MEPs are there in all?", "table_members": size}]})
        one = next(m for m in members if m["ep_group"] == g)
        cases.append({"kind": "a whole group after one of its MEPs", "note": f"{one['name_en']}, then {short(g)}", "turns": [
            {"q": f"What do commenters criticise {one['name_en']} for?", "members": [one["member_id"]]},
            {"q": f"and the {short(g)} group as a whole?", "effective": sorted(m["member_id"] for m in members if m["ep_group"] == g)}]})
    for state in ("Germany", "Italy", "Poland", "France", "Spain", "Romania"):
        want = sorted(m["member_id"] for m in members if m["member_state_name"] == state and m["member_id"] in met)
        cases.append({"kind": "MEPs who met industry representatives", "note": state, "turns": [
            {"q": f"Which {adj[state]} MEPs met tobacco-industry representatives?", "no_met_only": True, "not_empty": bool(want)}]})
    for g in groups[:5]:   # exclusions: every value but the one left out (the filters have no "not")
        want = sorted(m["member_id"] for m in members if m["tobacco_seat"] == STRONG and m["ep_group"] != g)
        cases.append({"kind": "an exclusion leaves the rest", "note": f"excluding {short(g)}", "turns": [
            {"q": f"How many MEPs with strong tobacco industry ties are there per EP group, excluding the {short(g)}?", "effective": want}]})
    for state in ("Hungary", "Italy", "Germany"):
        cases.append({"kind": "an exclusion leaves the rest", "note": f"excluding {state}", "turns": [
            {"q": f"Which MEPs with strong industry ties have the most analysed comments, excluding anyone from {state}?",
             "effective": sorted(m["member_id"] for m in members if m["tobacco_seat"] == STRONG and m["member_state_name"] != state)}]})
    for party in ("Lega", "FRATELLI D' ITALIA", "Prawo i Sprawiedliwość"):
        ps = [m for m in members if m["party"] == party and m["tobacco_seat"] == STRONG]
        if len(ps) >= 2:
            cases.append({"kind": "'do the same for the other …' means the described MEPs", "note": party, "turns": [
                {"q": f"What do commenters criticise {ps[0]['name_en']} for?", "members": [ps[0]["member_id"]]},
                {"q": f"do the same for the other {party} MEPs with strong industry ties", "effective": sorted(m["member_id"] for m in ps[1:])}]})
    for topic in ("tobacco", "immigration", "energy prices"):
        for plat in ("Facebook", "X", "LinkedIn"):
            cases.append({"kind": "who posts most about a topic", "note": f"{topic} on {plat}", "turns": [
                {"q": f"Who posts most about {topic} on {plat}?", "not_refused": True, "own_posts": plat}]})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


# ---------------------------------------------------------------- the parts cases: a long question searched in parts (--answers)
def parts_cases(store, n):
    members = store.members
    short = lambda g: (re.search(r"\(([^()]+)\)\s*$", g) or [None, g.split()[0]])[1]   # noqa: E731
    adj = {s: a for a, s in (C["institution"].get("member_state_adjectives") or {}).items()}
    marks = (C.get("votes") or {}).get("final_vote_marks") or []
    final = " OR ".join("v.file LIKE %s" for _ in marks)
    sr = "Structure and rates of excise duty applied to tobacco and tobacco related products (recast)"

    def nums(where, params):
        strong = store.pool.rows(f"SELECT count(*) AS n FROM members m WHERE m.tobacco_seat = 'Industry ties · strong' AND {where}", params)[0]["n"]
        against = store.pool.rows(f"SELECT count(*) AS n FROM votes v JOIN members m USING (member_id) WHERE split_part(v.file, ' — ', 1) = %s "
                                  f"AND ({final}) AND v.position = 'against' AND {where}", [sr] + [f"%{x}%" for x in marks] + params)[0]["n"]
        return strong, against
    cases = []
    for g in ("European People's Party (EPP)", "Patriots for Europe (PfE)", "European Conservatives and Reformists (ECR)",
              "Progressive Alliance of Socialists and Democrats (S&D)", "Renew Europe", "Greens/European Free Alliance (Greens/EFA)"):
        s_, a_ = nums("m.ep_group = %s", [g])
        cases.append({"kind": "a long question in parts (EP group)", "note": short(g), "turns": [{
            "q": f"For a briefing on the {short(g)}: how many of its MEPs have strong tobacco industry ties, how did its MEPs vote on the "
                 f"final text of the tobacco excise recast, and what do commenters on their Facebook pages say about tobacco taxes?",
            "split_min": 3, "answer_has": [s_, a_], "max_s": 90}]})
    for st_ in ("Italy", "Germany", "Poland", "France", "Spain", "Czechia"):
        s_, a_ = nums("m.member_state_name = %s", [st_])
        cases.append({"kind": "a long question in parts (member state)", "note": st_, "turns": [{
            "q": f"We're preparing for the excise talks and need the {adj[st_]} delegation: how many {adj[st_]} MEPs have strong industry "
                 f"ties? How many {adj[st_]} MEPs voted against the final text of the tobacco excise recast? And what do commenters say "
                 f"to {adj[st_]} MEPs about tobacco taxes?", "split_min": 3, "answer_has": [s_, a_], "max_s": 90}]})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


# ---------------------------------------------------------------- dead ends: an empty narrowing, a count a table can't take
def deadends_cases(store, n):
    members = store.members
    adj = {s: a for a, s in (C["institution"].get("member_state_adjectives") or {}).items()}
    short = lambda g: (re.search(r"\(([^()]+)\)\s*$", g) or [None, g.split()[0]])[1]   # noqa: E731
    groups = list(C["parties"]["aliases"])
    cases = []
    for state in ("Italy", "Poland", "Sweden", "France", "Germany", "Czechia"):
        base = [m for m in members if m["member_state_name"] == state and m["tobacco_seat"] == STRONG]
        absent = [g for g in groups if not any(m["ep_group"] == g for m in base) and any(m["ep_group"] == g for m in members)]
        if len(base) >= 2 and absent:
            cases.append({"kind": "a list narrowed to nobody says what the list holds", "note": f"{state}, {short(absent[0])}", "turns": [
                {"q": f"Which {adj[state]} MEPs have strong tobacco industry ties?", "effective": sorted(m["member_id"] for m in base)},
                {"q": f"which of them are in the {short(absent[0])}?", "reply_starts": ("None of the",)}]})
    pairs = [("Italy", "Poland"), ("Germany", "France"), ("Spain", "Portugal"), ("Sweden", "Denmark"), ("Greece", "Cyprus"), ("Czechia", "Slovakia")]
    for a_, b_ in pairs:
        cases.append({"kind": "a contradiction is said, never half-answered", "note": f"{adj[a_]} from {b_}", "turns": [
            {"q": f"Which {adj[a_]} MEPs from {b_} have strong tobacco industry ties?", "reply_starts": ("No MEP is both",)}]})
        cases.append({"kind": "'from' about something else is no contradiction", "note": f"{adj[a_]} MEPs, people from {b_}", "turns": [
            {"q": f"Which {adj[a_]} MEPs met tobacco companies from {b_}?", "not_refused": True, "not_contradiction": True}]})
    for g in groups[:6]:
        for q in (f"How many {short(g)} MEPs are criticised on Facebook?", f"How many {short(g)} MEPs with tobacco evidence get mostly supportive comments?"):
            cases.append({"kind": "a count no table takes is answered from the material", "note": q, "turns": [{"q": q, "not_refused": True}]})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


# ---------------------------------------------------------------- post topics: the topics of the MEPs' own posts (maia-db 021, 30 Nov)
def topics_cases(store, n):
    """Expected topics from post_topics_search (the dashboard's topics), never from the code under test."""
    rows = store.pool.rows("SELECT topic_key, member_id, platform, platform_key, label, posts FROM api.post_topics_search "
                           "ORDER BY md5(topic_key)")   # a fixed, spread-out order
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["member_id"], r["platform"])].append(r)
    cases, used = [], set()
    for (mid, plat), ts in by.items():
        if len(ts) < 3 or mid not in store.by_id or (mid, plat) in used:
            continue
        used.add((mid, plat))
        name = store.by_id[mid]["name_en"]
        cases.append({"kind": "an MEP's post topics on a platform", "note": f"{name}, {plat}", "turns": [
            {"q": f"What does {name} post about on {plat}?", "members": [mid], "topics_all": sorted(t["topic_key"] for t in ts)}]})
        top = max(ts, key=lambda t: t["posts"] or 0)
        if top["platform_key"] != "linkedin" and (top["posts"] or 0) >= 5:
            cases.append({"kind": "a topic's posts, as a follow-up", "note": f"{name}, {plat}: {top['label']}", "turns": [
                {"q": f"What does {name} post about on {plat}?", "members": [mid]},
                {"q": f"show me some of those posts about {top['label'].lower()}", "members": [mid], "topic_posts": top["topic_key"]}]})
        cases.append({"kind": "who posts about a topic", "note": f"{top['label']} ({plat})", "turns": [
            {"q": f"Which MEPs post about {top['label'].lower()} on {plat}?", "not_refused": True, "any_topic": plat}]})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


# ---------------------------------------------------------------- tables: averages per group, more measures beside a list (30 Nov)
def tables_cases(store, n):
    """Expected numbers from SQL (each MEP once, members with a value only), never from the code under test."""
    short = lambda g: (re.search(r"\(([^()]+)\)\s*$", g) or [None, g.split()[0]])[1]   # noqa: E731
    adj = {s: a for a, s in (C["institution"].get("member_state_adjectives") or {}).items()}
    def avg(col, by, where="TRUE", params=()):
        return {r["g"]: float(r["a"]) for r in store.pool.rows(
            f"SELECT {by} AS g, ROUND(AVG({col})::numeric, 1) AS a FROM members WHERE {where} AND {col} IS NOT NULL AND {by} IS NOT NULL "
            f"GROUP BY {by}", list(params))}
    STRONG_ = "Industry ties · strong"
    cases = []
    for q in ("Do female MEPs get more criticism than male MEPs?", "Are women MEPs criticised more than men, on average?",
              "Compare the average share of critical comments for women and men MEPs."):
        cases.append({"kind": "an average per group", "note": q, "turns": [{"q": q, "avg_of": ["pct_critical", "gender", avg("pct_critical", "gender")]}]})
    pairs = [("European People's Party (EPP)", "Progressive Alliance of Socialists and Democrats (S&D)"),
             ("Patriots for Europe (PfE)", "Renew Europe"), ("European Conservatives and Reformists (ECR)", "Greens/European Free Alliance (Greens/EFA)")]
    for a_, b_ in pairs:
        want = {k: v for k, v in avg("age", "ep_group").items() if k in (a_, b_)}
        cases.append({"kind": "an average per group", "note": f"age, {short(a_)} vs {short(b_)}", "turns": [
            {"q": f"Are {short(a_)} MEPs older on average than {short(b_)} MEPs?", "avg_of": ["age", "ep_group", want]}]})
        want = {k: v for k, v in avg("pct_critical", "ep_group").items() if k in (a_, b_)}
        cases.append({"kind": "an average per group", "note": f"criticism, {short(a_)} vs {short(b_)}", "turns": [
            {"q": f"Do {short(a_)} MEPs get more criticism on average than {short(b_)} MEPs?", "avg_of": ["pct_critical", "ep_group", want]}]})
    for st_a, st_b in (("Italy", "Germany"), ("Poland", "France"), ("Spain", "Czechia")):
        want = {k: v for k, v in avg("pct_critical", "member_state_name").items() if k in (st_a, st_b)}
        cases.append({"kind": "an average per group", "note": f"criticism, {st_a} vs {st_b}", "turns": [
            {"q": f"Are {adj[st_a]} MEPs more criticised than {adj[st_b]} MEPs on average?", "avg_of": ["pct_critical", "member_state", want]}]})
    for q, keys in (("List the ten MEPs with strong industry ties who get the most analysed comments, with each one's share of critical comments and number of evidence items.", ["comments_total", "pct_critical", "evidence_items"]),
                    ("Rank the MEPs with strong tobacco industry ties by tie score, and for each give their share of critical comments.", ["tie_score", "pct_critical"]),
                    ("Which Italian MEPs have the most analysed comments? Show their age as well.", ["comments_total", "age"]),   # (followers: empty in the data)
                    ("Who are the youngest MEPs with strong industry ties, and how many analysed comments does each have?", ["age", "comments_total"])):
        cases.append({"kind": "a list with more measures", "note": q, "turns": [{"q": q, "table_keys": keys}]})
    for q, sql in (("How many female MEPs have strong tobacco industry ties?", "gender = 'Female' AND tobacco_seat = %s"),
                   ("How many women MEPs are there?", "gender = 'Female'"),
                   ("How many male MEPs have strong tobacco industry ties?", "gender = 'Male' AND tobacco_seat = %s")):
        n_ = store.pool.rows(f"SELECT count(*) AS n FROM members WHERE {sql}", [STRONG_] if "%s" in sql else [])[0]["n"]
        cases.append({"kind": "a count stays a count", "note": q, "turns": [{"q": q, "table_members": n_, "not_avg": True}]})
    by_kind = collections.defaultdict(list)
    for c in cases:
        by_kind[c["kind"]].append(c)
    return [c for v in by_kind.values() for c in v[:n]]


def effective(store, fu):
    """Who a turn covers: its members (a list carried from the conversation), narrowed by every who-filter (as scope.py does)."""
    out = set(fu.get("member_ids") or store.by_id)
    for k, attr in (("party", "party"), ("ep_group", "ep_group"), ("member_state", "member_state_name"), ("tobacco_seat", "tobacco_seat")):
        if fu.get(k):
            out = {i for i in out if store.by_id[i][attr] in fu[k]}
    return sorted(out)


# ---------------------------------------------------------------- running a case as a chat
def run_case(client, store, case, answers=False):
    st = {"history": [], "known": {}, "pending": {}, "focus": []}
    out = []
    for t in case["turns"]:
        body = main.ChatIn(question=t["q"], sources="auto", filters=t.get("filters", {}), history=panel_history(st["history"]),
                           known_names=st["known"], pending_names=st["pending"], focus_members=st["focus"],
                           cleared_filters=t.get("cleared", []))
        try:
            if answers:   # the whole chat turn, with its real answer: the next turn's history holds what MAIA really wrote
                r = client.post("/api/chat", json=body.model_dump())
                meta = r.json() if r.status_code == 200 else {}
                fixed = meta.get("answer") if (meta.get("answer") or "").startswith(FIXED_PREFIXES) else None
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            else:
                meta, fixed, _m, _t = client.portal.call(main.prepare, body)
        except Exception as e:   # noqa: BLE001
            out.append({**t, "ok": False, "got": f"{type(e).__name__}: {e}"[:300]})
            break
        fu = meta.get("filters_used") or {}
        conf = meta.get("confirm") or {}
        chosen = sorted(set(fu.get("member_ids") or []))
        offered = sorted(o["id"] for o in conf.get("options") or [] if o.get("id") in store.by_id)
        bad = []
        if "asks" in t and offered != t["asks"]:
            bad.append(f"should ask among {names(store, t['asks'])}; asked {names(store, offered) or 'nothing'}, chose {names(store, chosen)}")
        if t.get("asks_any") and not offered:
            bad.append(f"should ask which one; chose {names(store, chosen) or 'nobody'}")
        if "members" in t and (chosen != sorted(t["members"]) or offered):
            bad.append(f"should be {names(store, t['members'])}; chose {names(store, chosen) or 'nobody'}"
                       + (f", asked among {names(store, offered)}" if offered else ""))
        if "effective" in t and effective(store, fu) != sorted(t["effective"]):
            got = effective(store, fu)
            bad.append(f"should cover {len(t['effective'])} MEPs {names(store, t['effective'])[:6]}; covered {len(got)}"
                       + (f" {names(store, got)[:6]}" if len(got) < 40 else "") + (f" (fixed reply: {fixed[:80]})" if fixed else ""))
        if "period" in t:
            got = [(fu.get("date_from") or None) and str(fu["date_from"])[:10], (fu.get("date_to") or None) and str(fu["date_to"])[:10]]
            if got != t["period"]:
                bad.append(f"period should be {t['period']}; got {got}")
            if t.get("found") and (fixed or "").startswith("I found nothing"):
                bad.append(f"found nothing: {fixed[:80]}")
        if "split_min" in t and len(meta.get("parts") or []) < t["split_min"]:
            bad.append(f"should be searched in {t['split_min']}+ parts; got {len(meta.get('parts') or [])} ({meta.get('query_type')})")
        if meta.get("parts") and any(p.get("skipped") for p in meta["parts"]):
            bad.append("parts not searched in time: " + "; ".join(p["question"][:50] for p in meta["parts"] if p.get("skipped")))
        WORDS_N = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
        for v in t.get("answer_has") or []:
            ans = meta.get("answer") or ""
            word = WORDS_N[v] if v < len(WORDS_N) else None
            if not re.search(rf"(?<![\d,.]){v}(?![\d,])", ans) and f"{v:,}" not in ans and not (word and re.search(rf"\b{word}\b", ans, re.I)):
                bad.append(f"the answer lacks the data's {v}")
        if t.get("max_s") and (meta.get("timings_ms") or {}).get("total", 0) > t["max_s"] * 1000:
            bad.append(f"took {(meta.get('timings_ms') or {}).get('total') / 1000:.0f} s")
        tb = meta.get("table") or {}
        if "table_keys" in t:
            keys = set().union(*[set(r) for r in tb.get("rows") or [{}]])
            if not set(t["table_keys"]) <= keys:
                bad.append(f"the table should have {t['table_keys']}; it has {sorted(keys)} ({(tb.get('description') or 'no table')[:90]})")
        if "effective_in" in t:
            got = effective(store, fu)
            if not set(got) <= set(t["effective_in"]) or len(got) < t.get("min_members", 1):
                bad.append(f"should cover MEPs among {names(store, t['effective_in'])[:5]} (at least {t.get('min_members', 1)}); covered {len(got)} "
                           + str(names(store, got)[:5]))
        if "table_members" in t and (tb.get("totals") or {}).get("members") != t["table_members"]:
            bad.append(f"the table should cover {t['table_members']} MEPs; totals {tb.get('totals')} ({(tb.get('description') or 'no table')[:120]})")
        if t.get("no_met_only") and any(str(x).startswith("Met ") for x in fu.get("tobacco_seat") or []):
            bad.append(f"the 'met only' category was stacked on: tobacco_seat={fu.get('tobacco_seat')}, evidence_types={fu.get('evidence_types')}")
        if t.get("not_empty") and (fixed or "").startswith(NO_MATCH + ("I found nothing",)):
            bad.append(f"found nobody: {fixed[:100]}")
        if t.get("reply_starts") and not (fixed or "").startswith(t["reply_starts"]):
            bad.append(f"should reply {t['reply_starts'][0]} …; got {(fixed or meta.get('answer') or '(an answer)')[:110]}")
        if t.get("not_contradiction") and (fixed or "").startswith("No MEP is both"):
            bad.append(f"read as a contradiction: {fixed[:90]}")
        if t.get("not_refused") and (fixed or "").startswith(("I can't give this number", "I found nothing")):
            bad.append(f"refused: {fixed[:100]}")
        if t.get("own_posts"):
            own = [x for x in meta.get("sources") or [] if x.get("point_type") == "own_posts" and x.get("platform") == t["own_posts"]]
            if not own and not fixed:
                bad.append(f"no own posts or platform cards from {t['own_posts']} among the sources")
        if "avg_of" in t:   # [measure, group, {group value: the average}]: the table's averages equal SQL's
            col, gb, want = t["avg_of"]
            got = {r.get(gb): float(r[f"avg_{col}"]) for r in tb.get("rows") or [] if r.get(f"avg_{col}") is not None and r.get(gb) is not None}
            if {k: v for k, v in got.items() if k in want} != want:
                bad.append(f"averages of {col} per {gb} should be {want}; got {got or 'no averages'} ({(tb.get('description') or 'no table')[:100]})")
        if t.get("not_avg") and "average per MEP" in (tb.get("description") or ""):
            bad.append(f"a count became an average ({(tb.get('description') or '')[:100]})")
        srcs = meta.get("sources") or []
        if "topics_all" in t:
            got = {x["id"] for x in srcs if x.get("category") == "post_topic"}
            if not set(t["topics_all"]) <= got:
                bad.append(f"should bring all {len(t['topics_all'])} post topics; brought {len(got & set(t['topics_all']))}")
        if "topic_posts" in t and not [x for x in srcs if x.get("category") == "post" and x.get("topic_key") == t["topic_posts"]]:
            bad.append(f"no post of the topic {t['topic_posts']} among the sources ({sum(1 for x in srcs if x.get('category') == 'post')} posts)")
        if t.get("any_topic") and not [x for x in srcs if x.get("category") == "post_topic" and x.get("platform") == t["any_topic"]]:
            bad.append(f"no {t['any_topic']} post topic among the sources")
        if "positions" in t:
            got = {(f"{r['vote_file']}|{r['position']}" if r.get("vote_file") else r.get("position")): r.get("n")
                   for r in tb.get("rows") or [] if r.get("position")}
            if tb.get("target") != "votes" and "over votes" not in (tb.get("description") or ""):
                bad.append(f"no votes table ({tb.get('description') or 'no table'}; type {meta.get('query_type')})")
            elif got != t["positions"]:
                bad.append(f"votes should be {t['positions']}; table {got} ({(tb.get('description') or '')[:140]})")
        if t.get("not_votes_table") and "over votes" in (tb.get("description") or ""):
            bad.append(f"a commenters' question became a votes table ({tb.get('description')[:100]})")
        if t.get("no_filters") and any(fu.get(k) for k in WHO_FILTERS):
            bad.append("a choice became a filter: " + ", ".join(f"{k}={fu[k]}" for k in WHO_FILTERS if fu.get(k)))
        if (fixed or "").startswith(NO_MATCH) and not t.get("reply_starts"):
            bad.append(f"fixed reply: {fixed[:120]}")
        out.append({"q": t["q"], "ok": not bad, "got": "; ".join(bad), "chose": names(store, chosen), "asked": names(store, offered),
                    "answer": (meta.get("answer") or "")[:3000] if answers else None, "ms": (meta.get("timings_ms") or {}).get("total"),
                    "standalone": meta.get("standalone_question"), "type": meta.get("query_type")})
        if answers:
            carry(st, t["q"], meta)   # what the panel keeps, from the real answer (eval_questions.carry)
            continue
        # what the panel keeps for the next turn
        st["known"] = meta.get("known_names") or st["known"]
        st["pending"] = meta.get("pending_names") or {}
        listed = "; ".join(f"{i}. {s['member']}" for i, s in enumerate(meta.get("stakeholders") or [], 1))
        reply = fixed or ("(answer about " + (", ".join(names(store, chosen)) or "the question") + ")"
                          + (f"\n\n[Listed under this answer, in order: {listed}]" if listed else ""))
        if not fixed:
            st["focus"] = meta.get("focus_members") or []
        st["history"] += [{"role": "user", "content": t["q"]}, {"role": "assistant", "content": reply[:4000]}]
    return {**case, "results": out, "ok": all(r["ok"] for r in out) and len(out) == len(case["turns"])}


def names(store, ids):
    return [store.by_id[i]["name_en"] for i in ids if i in store.by_id]


def report(what, cases, path):
    kinds = collections.defaultdict(lambda: [0, 0])
    for c in cases:
        kinds[c["kind"]][0] += c["ok"]
        kinds[c["kind"]][1] += 1
    L = [f"# Router cases: {what} ({datetime.datetime.now():%d %b %Y %H:%M})", "",
         f"**{sum(c['ok'] for c in cases)} / {len(cases)} cases right** (every turn of a chat must be right)", "",
         "| kind | right |", "|---|---|"] + [f"| {k} | {a} / {b} |" for k, (a, b) in kinds.items()]
    for c in cases:
        L += ["", f"### {'✅' if c['ok'] else '❌'} {c['kind']}: {c['note']}"]
        for r in c["results"]:
            L.append(f"- {'✅' if r['ok'] else '❌'} **{r['q']}** → chose {r.get('chose') or '—'}"
                     + (f", asked among {r['asked']}" if r.get("asked") else "") + (f"  \n  ✗ {r['got']}" if r["got"] else ""))
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return kinds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["names", "lists", "votes", "dates", "shapes", "parts", "deadends", "topics", "tables"])
    ap.add_argument("--n", type=int, default=12, help="at most this many cases per kind")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--answers", action="store_true", help="each turn with its real answer (~$0.025 a turn): follow-ups read what MAIA wrote")
    ap.add_argument("--repeat", type=int, default=1, help="run each case this many times; right only if every run is right")
    a = ap.parse_args()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    with TestClient(main.app, raise_server_exceptions=False, headers={"X-Auth-Roles": "eu-admin"}) as client:   # as eval_questions: the admin view (filters_used)
        store = main.STATE["store"]
        make = {"names": names_cases, "lists": lists_cases, "votes": votes_cases, "dates": dates_cases, "shapes": shapes_cases,
                "parts": parts_cases, "deadends": deadends_cases, "topics": topics_cases, "tables": tables_cases}[a.what]
        cases = [dict(c, run=r + 1) for c in make(store, a.n) for r in range(a.repeat)]
        print(f"{len(cases)} cases, {sum(len(c['turns']) for c in cases)} turns", flush=True)
        done = []
        with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
            for c in pool.map(lambda c: run_case(client, store, c, a.answers), cases):
                done.append(c)
                print(f"{'ok  ' if c['ok'] else 'FAIL'} {c['kind']}: {c['note']}"
                      + "".join(f"\n       ✗ turn {i + 1} '{r['q']}': {r['got']}" for i, r in enumerate(c["results"]) if not r["ok"]), flush=True)
    if a.repeat > 1:   # one line per case: right only if every run was; the failing runs' turns kept
        merged = {}
        for c in done:
            k = (c["kind"], c["note"], c["turns"][0]["q"])
            m = merged.setdefault(k, {**c, "ok": True, "runs_failed": 0})
            if not c["ok"]:
                m.update(ok=False, results=c["results"], runs_failed=m["runs_failed"] + 1)
        done = [dict(m, note=m["note"] + (f" ({m['runs_failed']} of {a.repeat} runs failed)" if m["runs_failed"] else "")) for m in merged.values()]
    base = os.path.join(HERE, "reports", f"router_cases_{a.what}_{stamp}")
    kinds = report(a.what, done, base + ".md")
    open(base + ".jsonl", "w", encoding="utf-8").write("\n".join(json.dumps(c, ensure_ascii=False) for c in done) + "\n")
    print(f"\n{sum(c['ok'] for c in done)}/{len(done)} cases right")
    for k, (x, y) in kinds.items():
        print(f"  {x}/{y}  {k}")
    print(f"report: {base}.md\nDONE")
