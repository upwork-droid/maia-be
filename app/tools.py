"""Plan, check, run: a question with several asks (4 Dec 2026, plan: "MAIA Tool Loop Plan").

Why: cut into asks written as sentences and read again one by one, a question lost the group of MEPs it was about. "Commenters on
the pages of MEPs who voted against …" searched all 719 MEPs on every version (c-time-02), and "exclude anyone from Hungary",
reworded "non-Hungarian" in a part, searched the Hungarians (c-shape-02). Here every group travels as DATA.

How (the "plan with variables" design; ARIA's planner writes one plan and code checks it before it runs, this does that for several
steps): the router model writes the WHOLE plan in one call, a list of steps, each naming its tool and the group it works within: ALL,
a group the conversation gives (CHAT, NAMED), or an earlier step's result: "s1" (the MEPs a find_members step found), "s1.against"
(those who voted against in a votes step), "s2.listed" (the MEPs a table listed), "s2.top" (its first row's MEPs: "the member state
with the most …"). Code checks the plan (references, what each tool needs, ALL when the question names a group), sends it back once
with the reasons when something is wrong, then runs it in waves: every step whose groups are ready runs at the same time. A round
trip per step made the first version (a loop of tool calls, measured the same day) take 73 s at the median against 32 s; one plan
and parallel steps remove those rounds.

The tools:
  find_members  who, from the members' profile (member state, EP group, party, gender, tobacco category, committee, has tobacco
                evidence), with "except" lists: code only, inside a group
  votes         how a group voted on a file: one group per position, from the votes table; and the vote table for the answer
  table         a count, ranking, average or list of a group (or its votes / evidence / topic counts): one table
  search        what is written by or about a group: comments, own posts, tobacco evidence, profile facts
A table or search is a request in plain words read by the router and its checking steps (router.route) as any question is, then
bound to the group: the group's ids go into member_ids and the member filters are ANDed (scope.who_sql), so a request narrows its
group and never widens it; sharing nobody, nothing is searched (an empty member list would mean every MEP). Steps that mean the same
run once. No word rules: the model reads meaning, code resolves and checks the groups.
"""
import asyncio
import copy
import json
import logging
import re
import time

from . import config, llm, populations, router
from .answer import fixed_reply

log = logging.getLogger("chatbot")

# a search's kind of material, typed by the planner: code writes how the router is asked for it, and checks the reading carries its
# source (4 Dec 2026: "comments under MEPs' own posts since September" was read once as their own posts, and the comments of the
# 307 who voted against were never searched)
MATERIAL = {"comments": ("What commenters say in the comments under their posts", ["comments", "comment_cards"]),
            "own_posts": ("What they write in their own social-media posts", ["posts"]),
            "tobacco_evidence": ("Their tobacco evidence on record (meetings, parliamentary questions, plenary speeches, press)", ["tobacco"]),
            "facts": ("Their profile facts", ["facts"])}

PROFILE = {"member_state": "member_state_name", "ep_group": "ep_group", "party": "party", "gender": "gender", "tobacco_category": "tobacco_seat"}
WHO_FIELDS = ("member_state", "member_state_except", "ep_group", "ep_group_except", "party", "party_except", "gender",
              "tobacco_category", "tobacco_category_except", "committee")
POSITIONS = ("for", "against", "abstention", "did_not_vote")
TOOLS = ("find_members", "votes", "table", "search")
BY_WORDS = {"ep_group": "EP group", "member_state": "member state", "party": "national party"}
MAKES = {"find_members": {""}, "votes": {"." + p for p in POSITIONS}, "table": {".listed", ".top"}, "search": set()}

SYSTEM = (
    "You plan the searches for MAIA, which answers questions about the Members of the European Parliament (MEPs): their profile, "
    "tobacco evidence (meetings, parliamentary questions, plenary speeches, press), roll-call votes, their own social-media posts and "
    "the comments under them. Write the whole plan at once: the steps that gather what every ask of the question needs. You do not "
    "write the answer.\n"
    "Each step has an id (s1, s2 …), a tool and `within`: the group of MEPs it works on. ALL is every MEP; the groups listed below "
    "come from the conversation; a step can work on an EARLIER step's result: \"s1\" (the MEPs a find_members step found), "
    "\"s1.against\" / \"s1.for\" / \"s1.abstention\" / \"s1.did_not_vote\" (how they voted, from a votes step), \"s2.listed\" (the MEPs a "
    "table listed, e.g. a ranking's top ten), \"s2.top\" (the MEPs of a table's first row, e.g. the member state with the most), "
    "\"s2.top:5\" (the MEPs of its first five rows, e.g. \"those five member states\").\n"
    "Tools: find_members (any condition on WHO the MEPs are: member state, EP group, national party, gender, tobacco category, "
    "committee, has tobacco evidence, and what to leave out with the _except lists); votes (how a group voted on a file: file, part, and "
    "`by` to break the counts down by EP group, member state or party, e.g. \"did the Socialists split?\"); "
    "table (a count, ranking, average or list: `request` in plain words); search (`material` and what to look for in it as `request`). "
    "A request says WHAT to count, list or look for (topic, platform, stance, period, grouping), never who: who is the group. Use ALL "
    "only when the question is about all MEPs. A search or table covers every member of its group: one step per kind of material and "
    "group, never member by member. Most questions need two to five steps. Fields a tool does not use: empty or null.")


class ToolError(ValueError):
    pass


class Groups:
    """The groups of one question: handle -> {ids (None = every MEP), what, size}."""

    def __init__(self, store):
        self.store, self.g, self.n = store, {"ALL": {"ids": None, "what": "every MEP", "size": len(store.members)}}, 0

    def add(self, ids, what, handle=None):
        ids = list(dict.fromkeys(i for i in ids if i in self.store.by_id))
        if handle is None:
            self.n += 1
            handle = f"G{self.n}"
        self.g[handle] = {"ids": ids, "what": what, "size": len(ids)}
        return handle

    def ids(self, handle):
        if handle not in self.g:
            raise ToolError(f"unknown group {handle!r}")
        return self.g[handle]["ids"]

    def label(self, handle):
        return f"{self.g[handle]['what']} ({self.g[handle]['size']} MEPs)"


def _enum(values):
    # (names with quotes in them, two Latvian parties, are refused by strict schemas: sent as router.wire writes them, read back by
    # router.unwire, as the router's own schema does)
    return sorted({router.wire(v) for v in values or []})


def _arr(values=None):
    return {"type": "array", "items": {"type": "string", **({"enum": _enum(values)} if values else {})}}


def _one_of(values):
    return {"anyOf": [{"type": "string", "enum": list(values)}, {"type": "null"}]}


def plan_schema(store):
    e = store.enums
    files = sorted({r["f"] for r in store.q("SELECT DISTINCT split_part(file, ' — ', 1) AS f FROM votes")})
    props = {"id": {"type": "string"}, "tool": {"type": "string", "enum": list(TOOLS)}, "within": {"type": "string"}}
    for field, key in (("member_state", "member_state"), ("ep_group", "ep_group"), ("party", "party"), ("gender", "gender"),
                       ("tobacco_category", "tobacco_seat")):
        props[field] = _arr(e.get(key))
        if field != "gender":
            props[field + "_except"] = _arr(e.get(key))
    props["committee"] = _arr(sorted(store.committee_codes))
    props["tobacco_searched"] = {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
    props["with_tobacco_evidence"] = {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
    props["file"] = _one_of(_enum(files))
    props["part"] = _one_of(["final", "amendments"])
    props["by"] = _one_of(list(BY_WORDS))
    props["material"] = _one_of(sorted(MATERIAL))
    props["request"] = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    step = {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}
    return {"type": "object", "additionalProperties": False, "required": ["steps"],
            "properties": {"steps": {"type": "array", "items": step}}}


def find_members(groups, store, base_handle, a, what_prefix=""):
    base = groups.ids(base_handle)
    pool = store.members if base is None else [store.by_id[i] for i in base]
    out = []
    for m in pool:
        ok = True
        for field, col in PROFILE.items():
            if a.get(field) and m.get(col) not in a[field]:
                ok = False
            if a.get(field + "_except") and m.get(col) in a[field + "_except"]:
                ok = False
        if a.get("tobacco_searched") is not None and bool(m.get("tobacco_searched")) != a["tobacco_searched"]:
            ok = False
        if ok:
            out.append(m["member_id"])
    if a.get("with_tobacco_evidence") is not None:
        has = {r["member_id"] for r in store.q("SELECT member_id::text AS member_id FROM members WHERE tobacco_evidence_items > 0")}
        out = [i for i in out if (i in has) == a["with_tobacco_evidence"]]
    if a.get("committee"):
        on = {r["member_id"] for r in store.q("SELECT DISTINCT member_id FROM committees WHERE upper(code) IN ("
                                               + ",".join("?" * len(a["committee"])) + ")", [c.upper() for c in a["committee"]])}
        out = [i for i in out if i in on]
    said = {k: a[k] for k in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence") if a.get(k) not in (None, [], "")}
    what = "; ".join(f"{k.replace('_', ' ')}: {', '.join(v) if isinstance(v, list) else v}" for k, v in said.items()) or "no condition"
    if base_handle != "ALL":
        what = f"{groups.g[base_handle]['what']}; {what}"
    return groups.add(out, what_prefix + what)


def vote_groups(groups, store, base_handle, file, part):
    """{position: handle} of a group's votes on a file: the final vote (scope.FINAL_VOTE_MARKS) or the amendment votes."""
    from .scope import FINAL_VOTE_MARKS
    base = groups.ids(base_handle)
    marks = " OR ".join("file LIKE ?" for _ in FINAL_VOTE_MARKS) or "FALSE"
    where = f"({marks})" if part == "final" else f"NOT ({marks})"
    rows = store.q(f"SELECT DISTINCT member_id::text AS m, position FROM votes WHERE split_part(file, ' — ', 1) = ? AND {where}",
                   [file] + [f"%{x}%" for x in FINAL_VOTE_MARKS])
    by = {}
    for r in rows:
        if base is None or r["m"] in set(base):
            by.setdefault(r["position"], []).append(r["m"])
    return {p.replace(" ", "_"): groups.add(by.get(p, []), f"voted {p} on {file} ({part} vote)")
            for p in ("for", "against", "abstention", "did not vote")}


def meaning(tool, step, rt):
    """What a table or search means, as the router read it: (group, what is counted or searched, topic words). Two steps that mean
    the same run once (4 Dec 2026: the model re-ran one search seven times and one table four times in other words)."""
    t = rt.get("table") or {}
    if tool == "table" and t:
        what = json.dumps({**{k: t.get(k) for k in ("target", "metric", "group_by", "vote_files", "vote_part", "vote_position", "order_by")},
                           "by": step.get("by")}, sort_keys=True, default=str)
    else:
        what = json.dumps({"material": step.get("material"), "by": step.get("by"), "from": rt.get("date_from"), "to": rt.get("date_to"),
                           "platform": sorted(rt.get("platform") or []), "stance": sorted(rt.get("sentiment") or [])}, sort_keys=True, default=str)
    return (step["within"], tool + what, frozenset(w.lower() for w in rt.get("topic_keywords") or []))


def _same_topic(a, b):
    """Topic words mostly shared (or none on either side): the same search in other words."""
    if not a or not b:
        return not a and not b
    return len(a & b) / len(a | b) >= 0.3


def bind(rt, ids):
    """The route of a request, on exactly the group's members (None = every MEP): its own member filters stay and are ANDed with
    them (scope.who_sql), so it narrows the group, never widens it."""
    rt = copy.deepcopy(rt)
    if ids is not None:
        own = rt.get("member_ids") or []
        rt["member_ids"] = [i for i in ids if i in set(own)] if own else list(ids)
    rt.update(listed_ref=None, list_missing=False, focus_members=[])
    return rt


def serves(ask, plan):
    """Can some step of the plan give this ask its kind of material? (the first reading's ask: its capability and material)"""
    steps = [(s.get("tool"), s.get("material")) for s in plan]
    cap, mat = ask.get("capability"), ask.get("material")
    if cap in ("members_table", "topic_counts"):
        return any(t == "table" for t, _ in steps)
    if cap == "votes_table" or mat == "votes":
        return any(t in ("votes", "table") for t, _ in steps)
    if cap == "member_facts" or mat == "facts":
        return any(t in ("table", "find_members") or (t == "search" and m == "facts") for t, m in steps)
    need = {"comments": {"comments"}, "own_posts": {"own_posts"}, "evidence": {"tobacco_evidence"},
            "own_words": {"own_posts", "tobacco_evidence"}}.get(mat)
    return need is None or any(t == "search" and m in need for t, m in steps)


def check(plan, start, has_group, allow_all=False, left_out=None, categories=None, asks=None):
    """The plan's problems, in words for the planner (empty: it can run). References only to earlier steps, of a kind that step
    makes; what each tool needs; ALL when the question names a group (unless the planner kept it after being told)."""
    problems, seen = [], {}
    for k, s in enumerate(plan, 1):
        sid, tool, within = (s.get("id") or "").strip(), s.get("tool"), (s.get("within") or "").strip()
        where = f"step {k} ({sid or 'no id'})"
        if not re.fullmatch(r"s\d+", sid) or sid in seen:
            problems.append(f"{where}: its id must be new and like s1, s2 …")
        if tool not in TOOLS:
            problems.append(f"{where}: unknown tool {tool!r}")
            continue
        base, _, suffix = within.partition(".")
        if within != "ALL" and within not in start:
            if base not in seen:
                problems.append(f"{where}: works within {within!r}, which is neither ALL, {', '.join(start) or 'a conversation group'}, "
                                "nor an earlier step's result")
            elif ("." + suffix if suffix else "") not in MAKES[seen[base]] and not (
                    seen[base] == "table" and re.fullmatch(r"top:([1-9]\d?|100)", suffix)):
                made = ", ".join(base + m for m in sorted(MAKES[seen[base]])) or "no group"
                problems.append(f"{where}: {base} is a {seen[base]} step, which makes {made}, not {within!r}")
        if within == "ALL" and has_group and tool in ("votes", "table", "search") and not allow_all:
            problems.append(f"{where}: works on ALL, but the question is about a group of MEPs: build it with find_members and work "
                            "within it (keep ALL only if this step really is about every MEP)")
        for field, gone in (left_out or {}).items():
            kept = [v for v in s.get(field) or [] if v in gone] if tool == "find_members" else []
            if kept:
                # (the question's first reading leaves them out, this step keeps them in: two readings of one question that disagree,
                # 4 Dec 2026: "apart from the German delegation" planned as member_state Germany)
                problems.append(f"{where}: keeps {', '.join(kept)} in, but the question leaves {'them' if len(kept) > 1 else 'it'} out: "
                                f"put {', '.join(kept)} in {field}_except")
        if tool == "find_members" and not any(s.get(f) not in (None, [], "") for f in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence")):
            # (4 Dec 2026: "Isabella Tovaglieri is …" planned as find_members with no condition, every MEP, while NAMED held her)
            problems.append(f"{where}: a find_members step with no condition is just the group it works within"
                            + (f"; the question's named members are {', '.join(h for h in start if h == 'NAMED')}" if "NAMED" in start else "")
                            + ": work within that group directly")
        extra = sorted(set(s.get("tobacco_category") or []) - set(categories)) if categories and tool == "find_members" else []
        if extra and not allow_all:
            # (the first reading named its tobacco categories; this step adds others: "industry ties" planned with "met only" too)
            problems.append(f"{where}: adds the tobacco categories {', '.join(extra)}, which the question doesn't name (it reads as "
                            f"{', '.join(sorted(categories))}); keep them only if the question really means them")
        stray = [f for f in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence") if s.get(f) not in (None, [], "")]
        if tool != "find_members" and stray:
            # (4 Dec 2026: a plan kept Poland in its find_members step and wrote member_state_except: Poland on the table and search
            # steps, where who fields do nothing: the Poles were searched)
            problems.append(f"{where}: {', '.join(stray)} is a condition on who, which only a find_members step applies: put it there "
                            "(with what it leaves out) and work within that step's group")
        if tool == "votes" and not (s.get("file") and s.get("part")):
            problems.append(f"{where}: a votes step needs its file and part")
        if tool == "table" and not (s.get("request") or "").strip():
            problems.append(f"{where}: a table step needs its request")
        if tool == "search" and s.get("material") not in MATERIAL:
            problems.append(f"{where}: a search step needs its material")
        if sid:
            seen[sid] = tool
    if not allow_all:
        # (4 Dec 2026: "do MEPs who meet tobacco companies vote against taxes?" was planned with votes and no step for the meetings
        # evidence; nothing caught it before the search). Sent back once; after that the answer states what it lacks
        for i, a in enumerate(asks or [], 1):
            if not serves(a, plan):
                problems.append(f"ask {i} ({a['text'][:90]}) needs {a.get('material') or 'material'}"
                                + (f" ({a['capability']})" if a.get("capability") else "") + ", and no step gives it")
    return problems


async def run(question, rt, history, store, search_fn, t0, start_groups, body):
    """Plan, check, run. -> (results in parts' shape [{part, rt, res, fixed, skipped, ms}], trace). start_groups: [(handle, ids, what)]."""
    groups = Groups(store)
    for handle, ids, what in start_groups:
        groups.add(ids, what, handle)
    start = [h for h, _, _ in start_groups]
    has_group = any(rt.get(k) for k in ("member_state", "ep_group", "party", "gender", "tobacco_seat", "committees", "member_ids",
                                         "member_names")) or rt.get("tobacco_searched") is not None
    asks = [a for a in rt.get("asks") or [] if a.get("answerable")]
    intro = (f"Question: {question}\n\nIts asks, as first read (check them against the question itself):\n"
             + "\n".join(f"{k}. {a['text']}" for k, a in enumerate(asks, 1))
             + "\n\nGroups from the conversation: " + ("; ".join(f"{h} = {groups.label(h)}" for h in start) or "none"))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": intro}]
    schema = plan_schema(store)
    real = router.unwire(store.enums)
    unwire = lambda s: {k: ([real.get(x, x) for x in v] if isinstance(v, list) else real.get(v, v) if k == "file" and v else v)  # noqa: E731
                        for k, v in s.items()}
    trace = {"plans": [], "problems": [], "steps": [], "stopped": None}

    plan = [unwire(s) for s in (await llm.complete_json(msgs, schema, name="plan")).get("steps") or []]
    trace["plans"].append(copy.deepcopy(plan))
    left_out = {f: set(rt.get(f + "_except") or []) for f in ("member_state", "ep_group", "party") if rt.get(f + "_except")}
    categories = set(rt.get("tobacco_seat") or [])
    need = [a for a in asks if a.get("capability") != "write"]
    problems = check(plan, start, has_group, left_out=left_out, categories=categories, asks=need)
    if problems:
        # one correction: the plan back with the reasons; ALL kept after being told is taken as meant
        trace["problems"].append(problems)
        msgs += [{"role": "assistant", "content": json.dumps({"steps": plan}, ensure_ascii=False)},
                 {"role": "user", "content": "This plan can't run yet:\n- " + "\n- ".join(problems) + "\nWrite the whole plan again."}]
        plan = [unwire(s) for s in (await llm.complete_json(msgs, schema, name="plan")).get("steps") or []]
        trace["plans"].append(copy.deepcopy(plan))
        problems = check(plan, start, has_group, allow_all=True, left_out=left_out, categories=categories)
        if problems:
            trace["problems"].append(problems)
            bad = {p.split(" (")[0] for p in problems}
            plan = [s for k, s in enumerate(plan, 1) if f"step {k}" not in bad]   # the steps that can run; the rest the answer says it lacks

    made, results, meant = {}, [], {}   # step id -> {"" / ".against" / ".listed" …: group handle}

    def group_of(within):
        if within == "ALL" or within in start:
            return within
        base, _, suffix = within.partition(".")
        top = re.fullmatch(r"top:(\d+)", suffix)
        if top and "." + suffix not in (made.get(base) or {}) and (made.get(base) or {}).get(".rows"):
            n = int(top.group(1))
            ids = [i for row in made[base][".rows"][:n] for i in row]
            made[base]["." + suffix] = groups.add(ids, f"the first {n} rows of {base}")
        handle = (made.get(base) or {}).get("." + suffix if suffix else "")
        if handle is None:
            raise ToolError(f"{within} made no group")
        return handle

    async def table_or_search(k, s, handle):
        ids = groups.ids(handle)
        if ids is not None and not ids:
            return {"note": f"{s['within']} has no members, so there is nothing to search"}
        asked = s.get("request") or ""
        if s["tool"] == "search":
            lead, _ = MATERIAL[s["material"]]
            asked = f"{lead}: {asked}" if asked.strip() else lead
        t = time.perf_counter()
        read = await router.route(asked, [], store, body.known_names, {}, [], None, False, body.filters.member_id, [])
        if read.get("confirm") or read.get("contradiction") or read.get("query_type") == "out_of_scope":
            return {"note": "could not be searched as written"}
        if s["tool"] == "search" and read.get("query_type") == "count_rank":
            read = {**read, "query_type": "topic_search" if read.get("topic_keywords") else "overview", "table": None, "sql_mode": None}
        bound = bind(read, ids)
        if ids is not None and not bound.get("member_ids"):
            # (an empty member list means no member filter, every MEP: the request's own conditions and the group share nobody)
            return {"note": f"none of the members of {s['within']} match this request's own conditions: nothing searched"}
        same = meaning(s["tool"], {**s, "within": handle}, bound)
        for k2, prev in meant.items():
            if k2[0] == same[0] and k2[1] == same[1] and _same_topic(k2[2], same[2]):
                return {"note": f"the same as {prev}: run once"}
        meant[same] = s["id"]
        if s["tool"] == "search":
            need = MATERIAL[s["material"]][1]
            if not set(need) & set(bound.get("suggested_sources") or []):
                bound["suggested_sources"] = list(dict.fromkeys(need + list(bound.get("suggested_sources") or [])))
        res = await search_fn(bound)
        result = {"part": {"question": f"{asked} · {groups.label(handle)}", "asks": []}, "rt": bound, "res": res,
                  "fixed": fixed_reply(bound, res), "skipped": False, "ms": round((time.perf_counter() - t) * 1000), "step": k,
                  "tool": s["tool"]}
        results.append(result)
        out = {"part": len(results)}
        table = res.get("table") if not result["fixed"] else None
        if s["tool"] == "table" and table:
            rows = table.get("rows") or []
            by_name = {m["name_en"]: m["member_id"] for m in store.members}
            listed = [by_name.get(r.get("name_en") or r.get("member")) for r in rows]
            if listed and all(listed):
                made.setdefault(s["id"], {})[".listed"] = groups.add(listed, f"the {len(listed)} MEPs listed by: {s['request'][:100]}")
            # each row's MEPs in the table's order: ".top" is the first, ".top:K" the first K together ("those five member states":
            # 4 Dec 2026, only the first row could be handed on and the steps for the five were skipped)
            opts = {o["ref"]: o for o in populations.options(result, store, len(results))}
            row_ids = [opts[f"part:{len(results)}:row:{i}"]["ids"] for i in range(1, len(rows) + 1) if f"part:{len(results)}:row:{i}" in opts]
            if row_ids:
                made.setdefault(s["id"], {})[".rows"] = row_ids
                made[s["id"]][".top"] = groups.add(row_ids[0], f"the first row of: {s['request'][:100]} ({json.dumps(rows[0], ensure_ascii=False, default=str)[:80]})")
        return out

    async def one(k, s):
        t = time.perf_counter()
        try:
            handle = group_of(s["within"])
            if s["tool"] == "find_members":
                made[s["id"]] = {"": find_members(groups, store, handle, s)}
                out = {"group": made[s["id"]][""], "size": groups.g[made[s["id"]][""]]["size"]}
            elif s["tool"] == "votes":
                made[s["id"]] = {"." + p: h for p, h in vote_groups(groups, store, handle, s["file"], s["part"]).items()}
                out = {p: groups.g[h]["size"] for p, h in made[s["id"]].items()}
                await table_or_search(k, {**s, "tool": "table", "request": (
                    f"How they voted on {s['file']}, " + ("the final vote on the whole text" if s["part"] == "final" else "the amendment votes")
                    # (a vote table groups by one field, each position within it: "counted by position and by EP group" was read as
                    # by position only, and merged with the plain one, 4 Dec 2026)
                    + (f", counted by {BY_WORDS[s['by']]} (each position per {BY_WORDS[s['by']]})" if s.get("by") in BY_WORDS
                       else ", counted by position"))}, handle)
            else:
                out = await table_or_search(k, s, handle)
        except ToolError as e:
            out = {"note": str(e)}
        except router.RouterUnavailable:
            raise
        except Exception as e:   # noqa: BLE001 - one failed step is said; the others run
            log.exception("plan step %s failed", s.get("id"))
            out = {"note": f"{type(e).__name__}: this step failed"}
        trace["steps"].append({"id": s.get("id"), "tool": s.get("tool"), "within": s.get("within"), "request": s.get("request"),
                               "material": s.get("material"), "file": s.get("file"), "out": out, "ms": round((time.perf_counter() - t) * 1000)})

    # in waves: every step whose groups are made runs at once (references only point back, so each wave makes progress)
    todo = list(enumerate(plan, 1))
    while todo:
        if time.perf_counter() - t0 > config.PARTS_START_BY_S:
            trace["stopped"] = "time"
            trace["skipped"] = [s.get("id") for _, s in todo]
            break
        ready = [(k, s) for k, s in todo if (s["within"].partition(".")[0] in made or s["within"] == "ALL" or s["within"] in start)]
        if not ready:   # (check() refused forward references; a step behind a failed one has no group)
            trace["skipped"] = [s.get("id") for _, s in todo]
            break
        await asyncio.gather(*(one(k, s) for k, s in ready))
        todo = [(k, s) for k, s in todo if (k, s) not in ready]
    results.sort(key=lambda r: r["step"])
    trace["groups"] = {h: {k: v for k, v in g.items() if k != "ids"} for h, g in groups.g.items()}
    return results, trace
