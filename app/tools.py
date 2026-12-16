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
from .route.asks import conditions_for

log = logging.getLogger("chatbot")

# a search's kind of material, typed by the planner: code writes how the router is asked for it, and checks the reading carries its
# source (4 Dec 2026: "comments under MEPs' own posts since September" was read once as their own posts, and the comments of the
# 307 who voted against were never searched)
MATERIAL = {"comments": ("What commenters say in the comments under their posts", ["comments", "comment_cards"]),
            "own_posts": ("What they write in their own social-media posts", ["posts"]),
            "tobacco_evidence": ("Their tobacco evidence on record (meetings, parliamentary questions, plenary speeches, press)", ["tobacco"]),
            "facts": ("Their profile facts", ["facts"])}
# each search material as the asks' material (route/asks.py MATERIALS), for the conditions it can take (asks.conditions_for)
AS_ASK_MATERIAL = {"comments": "comments", "own_posts": "own_posts", "tobacco_evidence": "evidence", "facts": "facts"}

PROFILE = {"member_state": "member_state_name", "ep_group": "ep_group", "party": "party", "gender": "gender", "tobacco_category": "tobacco_seat"}
WHO_FIELDS = ("member_state", "member_state_except", "ep_group", "ep_group_except", "party", "party_except", "gender",
              "tobacco_category", "tobacco_category_except", "committee")
POSITIONS = ("for", "against", "abstention", "did_not_vote")
VOTE_TOP = re.compile(r"(for|against|abstention|did_not_vote)\.top:([1-9]\d?|100)")   # s1.against.top:5 (a votes step with `by`)
TOOLS = ("find_members", "votes", "table", "search")
# how a votes or table step's counts are broken down: an ordered list (7 Dec 2026), in the plan as data, set on the step's table when
# it is read (bind_by) and compared with the asks' groupings by check(); the table key where it differs (tobacco_category).
# The breakdowns are the reading's own (router.GROUP_BY), never a second list: kept by hand, the planner's list twice lacked one the
# reading used (tobacco_category, 7 Dec; member, 9 Dec 2026: "how each voted" was read as votes per member, the planner could only
# count by position, and check() skipped the grouping its list didn't hold: the answer said the positions were "unavailable")
TABLE_KEY = {"tobacco_category": "tobacco_seat"}
PLAN_KEY = {v: k for k, v in TABLE_KEY.items()}
_BY_LABEL = {"ep_group": "EP group", "member_state": "member state", "party": "national party", "tobacco_seat": "tobacco category",
             "sentiment": "comment stance", "member": "MEP", "evidence_type": "kind of evidence", "file": "vote file"}
BY_WORDS = {PLAN_KEY.get(g, g): _BY_LABEL.get(g, g.replace("_", " ")) for g in router.GROUP_BY}
# a members table's rows are its MEPs: an ask counted "per member" is served by any table step (a list is one row per MEP)
ROWS_ARE = {"members_table": "member"}
COUNTING = ("members_table", "votes_table", "topic_counts")   # the asks a table or votes step serves


def by_of(s):
    """A step's groupings, in order (an old single value reads as one)."""
    b = s.get("by")
    return [x for x in dict.fromkeys(b if isinstance(b, list) else [b]) if x in BY_WORDS]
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
    "\"s2.top:5\" (the MEPs of its first five rows, e.g. \"those five member states\"), \"s1.against.top:5\" (from a votes "
    "step with `by`: those who voted against in the five groups of its first `by` with the most votes against, e.g. \"the five member "
    "states that cast the most votes against\").\n"
    "Tools: find_members (any condition on WHO the MEPs are: member state, EP group, national party, gender, tobacco category, "
    "committee, has tobacco evidence, and what to leave out with the _except lists); votes (how a group voted on a file: file, part, and "
    "`by` to break the counts down, e.g. \"did the Socialists split?\" = [ep_group], \"how did each of them vote?\" = [member], one "
    "row per MEP with their position); "
    "table (a count, ranking, average or list: `request` in plain words, and `by` for how it is broken down); search (`material` and what to look for in it as `request`). "
    "Each votes, table or search step serves ONE ask: `ask` is its number in the list of asks (an ask can have several steps; "
    "find_members steps: null). The ask's period, platforms and stance are put on its steps from the ask itself, so a request "
    "says only what to count, list or look for. "
    "A request says WHAT to count, list or look for (topic, platform, stance, period, grouping), never who: who is the group. Use ALL "
    "only when the question is about all MEPs. A search or table covers every member of its group: one step per kind of material and "
    "group, never member by member. `by` (votes and table) is a list in order, one entry per separate breakdown: \"per EP group, how many "
    "with industry ties, how many tobacco-control\" = [ep_group, tobacco_category] in one table, or one group and table per category; "
    "a separate number for each value is a breakdown, one number for several values together is a group. Most questions need two to "
    "five steps. Fields a tool does not use: empty or null.")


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
    props["by"] = {"type": "array", "items": {"type": "string", "enum": list(BY_WORDS)}}
    props["ask"] = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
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
        if ok:
            out.append(m["member_id"])
    if a.get("tobacco_searched") is not None:
        # from the members table: the in-memory member records don't carry it, so "searched for tobacco ties" matched nobody
        # (8 Dec 2026: c-long-01's "how many were searched" found 0 of the 373)
        searched = {r["member_id"] for r in store.q("SELECT member_id::text AS member_id FROM members WHERE tobacco_searched")}
        out = [i for i in out if (i in searched) == a["tobacco_searched"]]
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


def vote_groups(groups, store, base_handle, file, part, period=None):
    """{position: handle} of a group's votes on a file: the final vote (scope.FINAL_VOTE_MARKS) or the amendment votes; only votes
    in the ask's period when it has one (9 Dec 2026: the vote table kept to "this year" and found none, while the groups took the
    2024 votes and the comment search ran on them)."""
    from .scope import FINAL_VOTE_MARKS
    base = groups.ids(base_handle)
    marks = " OR ".join("file LIKE ?" for _ in FINAL_VOTE_MARKS) or "FALSE"
    where = f"({marks})" if part == "final" else f"NOT ({marks})"
    lo, hi = period or (None, None)
    dated = "".join(f" AND date {op} ?" for op, v in ((">=", lo), ("<=", hi)) if v)
    rows = store.q(f"SELECT DISTINCT member_id::text AS m, position FROM votes WHERE split_part(file, ' — ', 1) = ? AND {where}{dated}",
                   [file] + [f"%{x}%" for x in FINAL_VOTE_MARKS] + [v for v in (lo, hi) if v])
    by = {}
    for r in rows:
        if base is None or r["m"] in set(base):
            by.setdefault(r["position"], []).append(r["m"])
    when = f", {lo or 'the start'} to {hi or 'the end'}" if lo or hi else ""
    return {p.replace(" ", "_"): groups.add(by.get(p, []), f"voted {p} on {file} ({part} vote{when})")
            for p in ("for", "against", "abstention", "did not vote")}


def meaning(tool, step, rt):
    """What a table or search means, as the router read it: (group, what is counted or searched, topic words). Two steps that mean
    the same run once (4 Dec 2026: the model re-ran one search seven times and one table four times in other words)."""
    t = rt.get("table") or {}
    if tool == "table" and t:
        what = json.dumps({**{k: t.get(k) for k in ("target", "metric", "group_by", "then_by", "vote_files", "vote_part", "vote_position", "order_by")},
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


def bind_by(rt, by):
    """The step's groupings (the checked plan's, as data) on the table its request was read into: the first is group_by, the
    rest then_by. Read from the words before ("counted by EP group"), a second grouping had no way in (7 Dec 2026)."""
    t = rt.get("table")
    if by and isinstance(t, dict):
        keys = [TABLE_KEY.get(b, b) for b in by]
        rt["table"] = {**t, "group_by": keys[0], "then_by": keys[1:]}
    return rt


COND_SYSTEM = (
    "A question was read as a whole, and some conditions were found in it: a period, platforms, a comment stance, kinds of "
    "material. It has several asks. For each ask, say which of those conditions the question means for THAT ask: the period (true "
    "or false), and which of the platforms, stances and kinds of material. A condition the question gives for one part belongs "
    "only to the asks of that part; one it gives for the whole question belongs to every ask it can apply to. Only the "
    "conditions listed can be chosen.")


async def ask_conditions(question, asks, rt):
    """{ask number: its period, platforms and stance}, as data (9 Dec 2026: written into each step's request by the planner, "this
    year" of the votes ask went onto the comment search and the ranking too, and the undated comment counts were refused).
    The first reading finds the conditions for the whole question (unchanged: read per ask inside it, "How many Independent MEPs?"
    became the NI group 7 times in 20, against 0 in 20); this small call only says which asks each one belongs to, choosing from
    the question's own (it can't invent one). A kind of condition the question doesn't have is left to each step's own reading,
    as before (but not a table's kind of material: apply_ask). One ask takes them all; if the call fails, every ask takes them all (the question's reading, as before the loop)."""
    period = (rt.get("date_from"), rt.get("date_to")) if (rt.get("date_from") or rt.get("date_to")) else None
    plats, stances, kinds = list(rt.get("platform") or []), list(rt.get("sentiment") or []), list(rt.get("point_type") or [])
    whole = {**({"date_from": period[0], "date_to": period[1]} if period else {}), **({"platform": plats} if plats else {}),
             **({"sentiment": stances} if stances else {}), **({"point_type": kinds} if kinds else {})}
    out = {k: dict(whole) for k in range(1, len(asks or []) + 1)}
    # (every way out: what an ask's material can't take is removed, asks.conditions_for; 16 Dec 2026)
    fitted = lambda: {k: conditions_for(asks[k - 1], c) for k, c in out.items()}   # noqa: E731
    if len(asks or []) < 2 or not whole:
        return fitted()
    item = {"ask": {"type": "integer"},
            **({"period": {"type": "boolean"}} if period else {}),
            **({"platform": {"type": "array", "items": {"type": "string", "enum": plats}}} if plats else {}),
            **({"sentiment": {"type": "array", "items": {"type": "string", "enum": stances}}} if stances else {}),
            **({"point_type": {"type": "array", "items": {"type": "string", "enum": kinds}}} if kinds else {})}
    schema = {"type": "object", "additionalProperties": False, "required": ["asks"], "properties": {"asks": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": list(item), "properties": item}}}}
    found = "; ".join(x for x in ((f"period {period[0] or 'the start'} to {period[1] or 'the end'}" if period else ""),
                                  (f"platforms {', '.join(plats)}" if plats else ""), (f"stance {', '.join(stances)}" if stances else ""),
                                  (f"kinds of material {', '.join(kinds)}" if kinds else "")) if x)
    user = (f"Question: {question}\n\nConditions found in it: {found}\n\nIts asks:\n"
            + "\n".join(f"{k}. {a['text']}" for k, a in enumerate(asks, 1)))
    try:
        got = await llm.complete_json([{"role": "system", "content": COND_SYSTEM}, {"role": "user", "content": user}], schema,
                                      name="ask_conditions")
    except router.RouterUnavailable:
        raise
    except Exception:   # noqa: BLE001 - every ask takes the question's conditions, as before
        log.warning("assigning the conditions to the asks failed: each ask takes them all", exc_info=True)
        return fitted()
    for x in got.get("asks") or []:
        k = x.get("ask")
        if k not in out:
            continue
        if period and not x.get("period"):
            out[k].update(date_from=None, date_to=None)
        if plats:
            out[k]["platform"] = [v for v in x.get("platform") or [] if v in plats]
        if stances:
            out[k]["sentiment"] = [v for v in x.get("sentiment") or [] if v in stances]
        if kinds:
            out[k]["point_type"] = [v for v in x.get("point_type") or [] if v in kinds]
    return fitted()


def apply_ask(rt, cond, tool=None):
    """A step's reading with its ask's conditions put on, as data: they win over whatever the step's own words were read as.
    A table's kind of material is its ask's alone, [] when the question names none (9 Dec 2026: "rank MEPs by comments on their
    own X posts", the planner's words, was read as own posts only, which a comment-count table can't apply, and the ranking was
    refused). A search's kind of material is its step's `material` (data), narrowed by its words as before."""
    if tool == "table":
        rt = {**rt, "point_type": []}
    if cond:
        rt = {**rt, **copy.deepcopy(cond)}
    return rt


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


def steps_of(plan, n):
    """The steps that serve ask n (`ask` on the step, as data). A plan with no ask numbers at all (planned before them) counts
    every step for every ask, as before."""
    if not any(isinstance(s.get("ask"), int) for s in plan):
        return plan
    return [s for s in plan if s.get("ask") == n]


def missing_by(ask, plan):
    """The grouping a counting ask needs (the first reading's, in the plan's words) that no votes or table step of the plan has in
    `by`; None when it's there, or the ask counts nothing by group."""
    if ask.get("capability") not in COUNTING:
        return None
    counting = [s for s in plan if s.get("tool") in ("votes", "table")]
    # every grouping the ask names (9 Dec 2026: "for each country, how each MEP voted" is two; with one value checked, a plan
    # without the per-MEP breakdown passed)
    for g in [ask.get("group_by")] + list(ask.get("then_by") or []):
        if not g or (ROWS_ARE.get(ask["capability"]) == g and any(s.get("tool") == "table" for s in counting)):
            continue
        key = PLAN_KEY.get(g, g)
        if not any(key in by_of(s) for s in counting):
            return key
    return None


def add_groupings(plan, asks):
    """After the one correction, a breakdown an ask needs and the plan still lacks goes onto the steps that count its kind, never
    dropped (9 Dec 2026: the second check didn't look at the asks, so a breakdown missing after the correction was lost without a
    word): a votes ask onto every votes step (a vote table broken down further stays exact, and each breakdown keeps its own
    totals, retriever by_each), any other onto the one table step. Several table steps: which one the ask means is the planner's
    to say, so the ask is returned as not covered and the answer says so. -> (plan, repairs in words, asks not covered)."""
    said, left = [], []
    for i, a in enumerate(asks or [], 1):
        if a.get("capability") == "write":
            continue
        while key := missing_by(a, steps_of(plan, i)):   # each grouping the ask lacks, one at a time
            own = steps_of(plan, i)
            votes = [s for s in own if s.get("tool") == "votes"] if a["capability"] == "votes_table" else []
            tables = [s for s in own if s.get("tool") == "table"]
            onto = votes or (tables if len(tables) == 1 else [])
            if not onto:
                left.append(f"{a['text'][:90]} (needs its counts by {BY_WORDS[key]})")
                break
            ids = {s.get("id") for s in onto}
            plan = [{**s, "by": by_of(s) + [key]} if s.get("id") in ids else s for s in plan]
            said.append(f"{', '.join(sorted(i for i in ids if i))}: {key} added to `by` (an ask needs its counts by {BY_WORDS[key]})")
    return plan, said, left


def check(plan, start, has_group, allow_all=False, left_out=None, categories=None, asks=None, vote_dates=None, conds=None):
    """The plan's problems, in words for the planner (empty: it can run). References only to earlier steps, of a kind that step
    makes; what each tool needs; ALL when the question names a group (unless the planner kept it after being told)."""
    problems, seen, seen_by = [], {}, {}
    for k, s in enumerate(plan, 1):
        sid, tool, within = (s.get("id") or "").strip(), s.get("tool"), (s.get("within") or "").strip()
        where = f"step {k} ({sid or 'no id'})"
        # (any unique name without a dot: the dot marks a step's result, "s1.against". 4 Dec 2026: a correction named its steps
        # s3a / s4a, the check wanted s1, s2 …, dropped them, and the vote and comment steps behind them never ran)
        if not re.fullmatch(r"[A-Za-z][\w-]{0,31}", sid) or sid in seen:
            problems.append(f"{where}: its id must be a new short name without a dot (s1, s2 …)")
        if tool not in TOOLS:
            problems.append(f"{where}: unknown tool {tool!r}")
            continue
        base, _, suffix = within.partition(".")
        if within != "ALL" and within not in start:
            if base not in seen:
                problems.append(f"{where}: works within {within!r}, which is neither ALL, {', '.join(start) or 'a conversation group'}, "
                                "nor an earlier step's result")
            elif ("." + suffix if suffix else "") not in MAKES[seen[base]] and not (
                    seen[base] == "table" and re.fullmatch(r"top:([1-9]\d?|100)", suffix)) and not (
                    seen[base] == "votes" and VOTE_TOP.fullmatch(suffix) and seen_by.get(base)):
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
        # (only when the question is about a group or named members: for a question about everyone, "find everyone" is harmless,
        # and refusing it dropped the vote steps behind it, c-p01, 4 Dec 2026)
        if tool == "find_members" and (has_group or start) and not any(
                s.get(f) not in (None, [], "") for f in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence")):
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
        n = s.get("ask")
        if tool == "votes" and asks and isinstance(n, int) and 1 <= n <= len(asks) and (vote_dates or {}).get(s.get("file")):
            # (a fact from the data: the file's vote dates against the ask's own period. 9 Dec 2026: "voted for tobacco this year"
            # planned on the smoke-free vote of 28 Nov 2024, and the 2026 votes were never asked)
            lo, hi = ((conds or {}).get(n) or {}).get("date_from"), ((conds or {}).get(n) or {}).get("date_to")
            outside = lambda d: (hi and d[0] > hi) or (lo and d[1] < lo)   # noqa: E731
            first, last = vote_dates[s["file"]]
            if (lo or hi) and outside((first, last)):
                inside = [f for f, d in sorted(vote_dates.items()) if not outside(d)]
                problems.append(f"{where}: {s['file']} was voted {first}{'' if first == last else ' to ' + last}, outside ask {n}'s "
                                f"period ({lo or 'the start'} to {hi or 'the end'}): "
                                + (f"the files voted in it are {'; '.join(inside)}" if inside else "no file was voted in it"))
        if tool == "table" and not (s.get("request") or "").strip():
            problems.append(f"{where}: a table step needs its request")
        if tool == "search" and s.get("material") not in MATERIAL:
            problems.append(f"{where}: a search step needs its material")
        if asks and tool in ("votes", "table", "search") and not allow_all:
            n = s.get("ask")
            if not (isinstance(n, int) and 1 <= n <= len(asks)):
                problems.append(f"{where}: name the ask it serves (`ask`: 1 to {len(asks)})")
            elif asks[n - 1].get("capability") == "write":
                problems.append(f"{where}: ask {n} is written from what the other asks find: no step serves it")
        if sid:
            seen[sid] = tool
            seen_by[sid] = by_of(s)
    if not allow_all:
        # (4 Dec 2026: "do MEPs who meet tobacco companies vote against taxes?" was planned with votes and no step for the meetings
        # evidence; nothing caught it before the search). Sent back once; after that the answer states what it lacks
        for i, a in enumerate(asks or [], 1):
            if a.get("capability") == "write":
                continue
            own = steps_of(plan, i)
            if not serves(a, own):
                problems.append(f"ask {i} ({a['text'][:90]}) needs {a.get('material') or 'material'}"
                                + (f" ({a['capability']})" if a.get("capability") else "") + f", and no step with `ask`: {i} gives it")
            elif missing_by(a, own):
                # (the ask's grouping, as the first reading has it, against its steps' `by`: c-p01, 4 Dec 2026, "which EP groups
                # and member states voted against most" ran one votes step counted by position, and both breakdowns were missing)
                key = missing_by(a, own)
                problems.append(f"ask {i} ({a['text'][:90]}) needs its counts by {BY_WORDS[key]}, and no votes or table step "
                                f"has {key} in `by`")
        # asks that count different tobacco categories (each its own number) can't share one table that doesn't break them down:
        # it gives one merged count (c-long-02, 4 Dec 2026: industry ties, tobacco-control and met-only per EP group, one number)
        sets = {frozenset(a["categories"]) for a in asks or [] if a.get("capability") == "members_table" and a.get("categories")}
        tables = [s for s in plan if s.get("tool") == "table"]
        if len(sets) > 1 and not any("tobacco_category" in by_of(s) for s in tables) and len(tables) < len(sets):
            listed = "; ".join(", ".join(sorted(x)) for x in sorted(sets, key=sorted))
            problems.append(f"{len(sets)} asks count different tobacco categories ({listed}), each its own number, but the plan has "
                            f"{len(tables)} table step{'s' if len(tables) != 1 else ''} without tobacco_category in `by`: one table would "
                            "merge them. Add tobacco_category to the table's `by`, or give each its own group (find_members) and table")
    return problems


def _no_condition(s):
    return s.get("tool") == "find_members" and not any(s.get(f) not in (None, [], "") for f in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence"))


def repair(plan, alias_empty=True):
    """Mechanical fixes, never a step dropped for them (8 Dec 2026):
    - a who-condition on a table, search or votes step goes into a find_members step of its own, and the step works within it (the
      check sent such a step back, the corrected plan did the same, and the step was dropped: c-paste-03's "which of those states
      have MEPs with strong ties" got nothing);
    - a find_members step with no condition is the group it works within: references to it point there (told "keep ALL only if
      ...", a plan added "find everyone" in front of its votes step; that step was dropped as empty, and every step after it went
      with it: c-paste-03 and c-brief-01 answered by the old path, 99 s). alias_empty=False keeps it, for the check to send back
      once when the question names a group or the conversation gives one (work within it, not ALL); after that correction it is
      an alias too.
    -> (the plan, the repairs in words)."""
    out, said = [], []
    alias = {}
    if alias_empty:
        for s in plan:
            if _no_condition(s) and s.get("id"):
                target = s.get("within") or "ALL"
                alias[s["id"]] = alias.get(target.partition(".")[0], target) if "." not in target else target
                said.append(f"{s['id']}: a find_members step with no condition, so {s['id']} means {alias[s['id']]}")
        if alias:
            def point(w):
                base, dot, suffix = (w or "").partition(".")
                return (alias[base] + (dot + suffix if suffix else "")) if base in alias and not suffix else w
            plan = [{**s, "within": point(s.get("within"))} for s in plan if s.get("id") not in alias]
    taken = {s.get("id") for s in plan}
    for s in plan:
        stray = {f: s[f] for f in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence") if s.get(f) not in (None, [], "")}
        if s.get("tool") in ("table", "search", "votes") and stray and s.get("id"):
            sid = f"{s['id']}_who"
            while sid in taken:
                sid += "_"
            taken.add(sid)
            out.append({**{k: None for k in s}, **{f: [] for f in WHO_FIELDS if isinstance(s.get(f), list)}, "id": sid,
                        "tool": "find_members", "within": s.get("within"), **stray, "by": []})
            out.append({**s, **{f: ([] if isinstance(v, list) else None) for f, v in stray.items()}, "within": sid})
            said.append(f"{s['id']}: {', '.join(stray)} moved into {sid} (find_members)")
        else:
            out.append(s)
    return out, said


def step_text(s, label):
    """A step in plain words for the user, from code (the step's tool, its group's label, the plan's own request words)."""
    tool, req = s.get("tool"), (s.get("request") or "").strip().rstrip(".")
    if tool == "find_members":
        said = {k: s[k] for k in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence") if s.get(k) not in (None, [], "")}
        return "Finding the MEPs: " + "; ".join(f"{k.replace('_', ' ')}: {', '.join(v) if isinstance(v, list) else v}" for k, v in said.items()) \
            + f" (within {label})"
    if tool == "votes":
        by = by_of(s)
        return f"How {label} voted on {s.get('file')} ({s.get('part')} vote)" + (f", by {' and '.join(BY_WORDS[b] for b in by)}" if by else "")
    if tool == "table":
        by = by_of(s)
        return f"{req}" + (f", by {' and '.join(BY_WORDS[b] for b in by)}" if by else "") + f" · {label}"
    lead = MATERIAL.get(s.get("material"), ("Searching", []))[0]
    return f"{lead}{': ' + req if req else ''} · {label}"


VOTED = {"for": "for", "against": "against", "abstention": "abstained", "did_not_vote": "did not vote"}


def plan_label(within, plan, labels):
    """A group the plan refers to, in words, before it is made (the plan as it starts, a step never run): from the step that makes
    it, never its handle (9 Dec 2026: users read "the MEPs of s1.for" in the steps; once made, a group's own label is used)."""
    if within in labels:
        return labels[within]
    base, _, suffix = within.partition(".")
    k, s = next(((k, x) for k, x in enumerate(plan, 1) if x.get("id") == base), (None, None))
    if s is None:
        return "the MEPs of an earlier step"
    req = (s.get("request") or "").strip().rstrip(".")[:100]
    pos, _, top = suffix.partition(".")
    if s.get("tool") == "votes" and pos in VOTED:
        n = re.fullmatch(r"top:(\d+)", top)
        many = f" in the {n.group(1)} {BY_WORDS.get((by_of(s) or ['group'])[0], 'group')}s with the most" if n else ""
        return f"the MEPs who voted {VOTED[pos]} on {s.get('file')} ({s.get('part')} vote){many}"
    if s.get("tool") == "find_members":
        said = {f: s[f] for f in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence") if s.get(f) not in (None, [], "")}
        return "the MEPs found with " + ("; ".join(f"{f.replace('_', ' ')}: {', '.join(v) if isinstance(v, list) else v}"
                                                   for f, v in said.items()) or "no condition")
    n = re.fullmatch(r"top:(\d+)", suffix)
    if n:
        return f"the first {n.group(1)} rows of: {req}"
    if suffix == "top":
        return f"the first row of: {req}"
    return f"the MEPs listed by: {req}" if req else f"the MEPs found in step {k}"


def result_text(s, out, groups):
    """What a step found, in words."""
    if "note" in out:
        return out["note"]
    if s.get("tool") == "find_members":
        return f"{out.get('size', 0):,} MEPs"
    if s.get("tool") == "votes":
        words = {".against": "against", ".for": "for", ".abstention": "abstained", ".did_not_vote": "did not vote"}
        return " · ".join(f"{n:,} {words[k]}" for k, n in out.items() if k in words)
    return "done"


async def run(question, rt, history, store, search_fn, t0, start_groups, body, progress=None):
    """Plan, check, run. -> (results in parts' shape [{part, rt, res, fixed, skipped, ms}], trace). start_groups: [(handle, ids, what)].
    progress: called with each moment the user sees (the plan ready; a step started, done or skipped), as the stream's progress
    events (4 Dec 2026: no length cap, so a long question is watched being searched, step by step)."""
    say = progress or (lambda ev: None)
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
    # the vote files with when they were voted (facts from the data): "this year" can only be planned on the votes of this year
    vote_dates = {r["f"]: (r["lo"], r["hi"]) for r in store.q(
        "SELECT split_part(file, ' — ', 1) AS f, MIN(date) AS lo, MAX(date) AS hi FROM votes WHERE COALESCE(date, '') <> '' GROUP BY 1")}
    if vote_dates:
        intro += "\n\nVote files, with when they were voted: " + "; ".join(
            f"{f} ({lo}{'' if lo == hi else ' to ' + hi})" for f, (lo, hi) in sorted(vote_dates.items()))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": intro}]
    schema = plan_schema(store)
    real = router.unwire(store.enums)
    unwire = lambda s: {k: ([real.get(x, x) for x in v] if isinstance(v, list) else real.get(v, v) if k == "file" and v else v)  # noqa: E731
                        for k, v in s.items()}
    trace = {"plans": [], "problems": [], "steps": [], "stopped": None}

    tp = time.perf_counter()
    # the plan and the asks' conditions at once (neither needs the other until the check)
    first, conds = await asyncio.gather(llm.complete_json(msgs, schema, name="plan"), ask_conditions(question, asks, rt))
    plan = [unwire(s) for s in first.get("steps") or []]
    trace["plan_ms"] = [round((time.perf_counter() - tp) * 1000)]   # the plan call's own time (a limit for it, once measured)
    trace["conditions"] = conds
    plan, trace["repaired"] = repair(plan, alias_empty=not (has_group or start))   # (the check's own rule: see check())
    trace["plans"].append(copy.deepcopy(plan))
    left_out = {f: set(rt.get(f + "_except") or []) for f in ("member_state", "ep_group", "party") if rt.get(f + "_except")}
    categories = set(rt.get("tobacco_seat") or [])
    problems = check(plan, start, has_group, left_out=left_out, categories=categories, asks=asks, vote_dates=vote_dates, conds=conds)
    if problems:
        # one correction: the plan back with the reasons; ALL kept after being told is taken as meant
        trace["problems"].append(problems)
        msgs += [{"role": "assistant", "content": json.dumps({"steps": plan}, ensure_ascii=False)},
                 {"role": "user", "content": "This plan can't run yet:\n- " + "\n- ".join(problems) + "\nWrite the whole plan again."}]
        tp = time.perf_counter()
        plan = [unwire(s) for s in (await llm.complete_json(msgs, schema, name="plan")).get("steps") or []]
        trace["plan_ms"].append(round((time.perf_counter() - tp) * 1000))
        plan, fixed = repair(plan)   # (after the one correction, an empty find_members step is an alias, never a reason to drop)
        trace["repaired"] += fixed
        plan, fixed, trace["not_covered"] = add_groupings(plan, asks)   # (a breakdown still missing: added, or said, never lost)
        trace["repaired"] += fixed
        trace["plans"].append(copy.deepcopy(plan))
        problems = check(plan, start, has_group, allow_all=True, left_out=left_out, categories=categories)
        if problems:
            trace["problems"].append(problems)
            bad = {p.split(" (")[0] for p in problems}
            plan = [s for k, s in enumerate(plan, 1) if f"step {k}" not in bad]   # the steps that can run; the rest the answer says it lacks

    made, results, meant = {}, [], {}   # step id -> {"" / ".against" / ".listed" …: group handle}
    votes_by = {s.get("id"): by_of(s) for s in plan if s.get("tool") == "votes"}
    by_id = {s.get("id"): s for s in plan}
    labels = {"ALL": "every MEP", **{h: groups.g[h]["what"] for h in start}}
    say({"kind": "plan", "steps": [{"id": s.get("id"), "text": step_text(s, plan_label(s.get("within"), plan, labels))}
                                   for s in plan]})

    def group_of(within):
        if within == "ALL" or within in start:
            return within
        base, _, suffix = within.partition(".")
        vt = VOTE_TOP.fullmatch(suffix)
        if vt and "." + suffix not in (made.get(base) or {}) and (made.get(base) or {}).get("." + vt.group(1)) and votes_by.get(base):
            # those who voted <position>, in the K groups of the step's first `by` with the most such votes (8 Dec 2026: c-brief-01's
            # "the five member states that cast the most votes against" had no way to be handed on from the votes step)
            col = PROFILE.get(votes_by[base][0], votes_by[base][0])
            ids = groups.ids(made[base]["." + vt.group(1)]) or []
            counts = {}
            for i in ids:
                counts.setdefault(store.by_id[i].get(col), []).append(i)
            top = sorted(counts.items(), key=lambda kv: (-len(kv[1]), str(kv[0])))[:int(vt.group(2))]
            made[base]["." + suffix] = groups.add([i for _, v in top for i in v], f"voted {vt.group(1)} in the {len(top)} "
                                                  f"{BY_WORDS.get(votes_by[base][0], col)}s with the most: {', '.join(str(k) for k, _ in top)}")
        top = re.fullmatch(r"top:(\d+)", suffix)
        if top and "." + suffix not in (made.get(base) or {}) and (made.get(base) or {}).get(".rows"):
            n = int(top.group(1))
            ids = [i for row in made[base][".rows"][:n] for i in row]
            made[base]["." + suffix] = groups.add(ids, f"the first {n} rows of: {(by_id.get(base) or {}).get('request', '')[:100]}")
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
        # the ask's conditions, without those this step's own material can't take (16 Dec 2026: "what they say" takes tobacco
        # evidence, so its own-posts search was run as "evidence only" and found the evidence again, no post): a vote table, a
        # search by its material, as data (asks.conditions_for)
        cond = conds.get(s.get("ask"))
        mine = "votes" if s.get("code_request") else AS_ASK_MATERIAL.get(s.get("material")) if s["tool"] == "search" else None
        if cond and mine:
            cond = conditions_for({"material": mine}, cond)
        bound = bind_by(bind(apply_ask(read, cond, s["tool"]), ids), by_of(s))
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
        # what the answer is told this part is: the ask's own words from the reading, never the planner's request (9 Dec 2026: the
        # ranking ran on all dates, as its ask said, and was headed "during 2026" from the planner's words); a votes step's
        # request is written by code and says its file and breakdown
        n = s.get("ask")
        own = asks[n - 1]["text"] if isinstance(n, int) and 1 <= n <= len(asks) and not s.get("code_request") else None
        heading = (f"{MATERIAL[s['material']][0]}: {own}" if s["tool"] == "search" else own) if own else asked
        result = {"part": {"question": f"{heading} · {groups.label(handle)}", "asks": []}, "rt": bound, "res": res,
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
        text = None
        try:
            handle = group_of(s["within"])
            text = step_text(s, groups.label(handle))
            say({"kind": "step", "id": s.get("id"), "state": "running", "text": text})
            if s["tool"] == "find_members":
                made[s["id"]] = {"": find_members(groups, store, handle, s)}
                out = {"group": made[s["id"]][""], "size": groups.g[made[s["id"]][""]]["size"]}
            elif s["tool"] == "votes":
                c = conds.get(s.get("ask")) or {}
                made[s["id"]] = {"." + p: h for p, h in vote_groups(groups, store, handle, s["file"], s["part"],
                                                                    (c.get("date_from"), c.get("date_to"))).items()}
                out = {p: groups.g[h]["size"] for p, h in made[s["id"]].items()}
                await table_or_search(k, {**s, "tool": "table", "code_request": True, "request": (
                    f"How they voted on {s['file']}, " + ("the final vote on the whole text" if s["part"] == "final" else "the amendment votes")
                    # (a vote table groups by one field, each position within it: "counted by position and by EP group" was read as
                    # by position only, and merged with the plain one, 4 Dec 2026)
                    + (f", counted by {' and '.join(BY_WORDS[b] for b in by_of(s))} (each position per "
                       f"{' and '.join(BY_WORDS[b] for b in by_of(s))})" if by_of(s) else ", counted by position"))}, handle)
            else:
                out = await table_or_search(k, s, handle)
        except ToolError as e:
            out = {"note": str(e)}
        except router.RouterUnavailable:
            raise
        except Exception as e:   # noqa: BLE001 - one failed step is said; the others run
            log.exception("plan step %s failed", s.get("id"))
            out = {"note": f"{type(e).__name__}: this step failed"}
        if s["tool"] == "search" and "note" not in out:
            r = results[out["part"] - 1]["res"] if out.get("part") else {}
            # (a passage keeps its member in its metadata: x["md"]["member_id"])
            found = {x.get("member_id") or (x.get("md") or {}).get("member_id") for key in ("passages", "comments", "members")
                     for x in (r or {}).get(key) or [] if isinstance(x, dict)} - {None, ""}
            out["shown"] = f"{sum(len((r or {}).get(key) or []) for key in ('passages', 'comments')):,} found, for {len(found):,} MEPs"
        elif s["tool"] == "table" and "note" not in out:
            tb = (results[out["part"] - 1]["res"] or {}).get("table") if out.get("part") else None
            out["shown"] = f"a table of {len(tb.get('rows') or []):,} rows" if tb else "no table"
        say({"kind": "step", "id": s.get("id"), "state": "skipped" if "note" in out else "done",
             "text": text or step_text(s, plan_label(s.get("within"), plan, labels)), "result": out.get("shown") or result_text(s, out, groups)})
        trace["steps"].append({"id": s.get("id"), "ask": s.get("ask"), "text": text or step_text(s, plan_label(s.get("within"), plan, labels)), "tool": s.get("tool"),
                               "within": s.get("within"), "request": s.get("request"),
                               "material": s.get("material"), "file": s.get("file"), "out": out, "ms": round((time.perf_counter() - t) * 1000)})

    # in waves: every step whose groups are made runs at once (references only point back, so each wave makes progress)
    todo = list(enumerate(plan, 1))
    while todo:
        if time.perf_counter() - t0 > config.PARTS_START_BY_S:
            trace["stopped"] = "time"
            trace["skipped"] = [s.get("id") for _, s in todo]
            for _, s in todo:
                say({"kind": "step", "id": s.get("id"), "state": "skipped", "text": step_text(s, plan_label(s.get("within"), plan, labels)),
                     "result": "not searched: the time for this question ran out"})
            break
        ready = [(k, s) for k, s in todo if (s["within"].partition(".")[0] in made or s["within"] == "ALL" or s["within"] in start)]
        if not ready:   # (check() refused forward references; a step behind a failed one has no group)
            trace["skipped"] = [s.get("id") for _, s in todo]
            for _, s in todo:
                say({"kind": "step", "id": s.get("id"), "state": "skipped", "text": step_text(s, plan_label(s.get("within"), plan, labels)),
                     "result": f"not searched: {s.get('within')} made no group"})
            break
        await asyncio.gather(*(one(k, s) for k, s in ready))
        todo = [(k, s) for k, s in todo if (k, s) not in ready]
    results.sort(key=lambda r: r["step"])
    trace["groups"] = {h: {k: v for k, v in g.items() if k != "ids"} for h, g in groups.g.items()}
    return results, trace
