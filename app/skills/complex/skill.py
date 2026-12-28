"""Complex mode: a question with several asks (or a long one) as a plan of steps, checked before it runs (plan, check, run; 4 Dec
2026, plan: "MAIA Tool Loop Plan"). This file is the skill itself: when it takes a question, its opening instructions to the planner,
its checks on a whole plan, and running the plan. Each tool is whole in its own file (find_members.py, votes.py, table.py,
search.py; 17 Dec 2026, moved from app/tools.py unchanged, the planner's instructions and schema byte for byte the same).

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
and parallel steps remove those rounds. No word rules: the model reads meaning, code resolves and checks the groups.
"""
import asyncio
import copy
import json
import logging
import re
import time
from types import SimpleNamespace

from ... import config, llm, parts, router, scope
from ...route.asks import GROUP_WORDS, conditions_for, searched
from .. import planner, sql_rows
from ..base import Skill, Turn, reading_record
from . import find_members as _find_members, search as _search, sql as _sql, table as _table, votes as _votes
from .find_members import no_condition
from .groups import BY_WORDS, PLAN_KEY, PROFILE, TABLE_KEY, VOTE_TOP, WHO_FIELDS, Groups, ToolError, by_of  # noqa: F401
from .run_request import run_request
from .search import MATERIAL  # noqa: F401

log = logging.getLogger("maia")

# the tools, in the order the planner reads them (sql: 18 Dec 2026, the posts and comments themselves, skills/sql_rows.py)
TOOL_LIST = (_find_members.TOOL, _votes.TOOL, _table.TOOL, _search.TOOL, _sql.TOOL)
TOOL = {t.name: t for t in TOOL_LIST}
TOOLS = tuple(TOOL)
SERVES_ASK = ("votes", "table", "search", "sql")   # the steps that serve an ask (find_members builds a group)
# a members table's rows are its MEPs: an ask counted "per member" is served by any table step (a list is one row per MEP)
ROWS_ARE = {"members_table": "member"}
COUNTING = ("members_table", "votes_table", "topic_counts")   # the asks a table or votes step serves

_OPENING = (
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
    "states that cast the most votes against\").\n")

_RULES = (
    "Each votes, table, search or sql step serves ONE ask: `ask` is its number in the list of asks (an ask can have several steps; "
    "find_members steps: null). The ask's period, platforms and stance are put on its steps from the ask itself, so a request "
    "says only what to count, list or look for. "
    "A request says WHAT to count, list or look for (topic, platform, stance, period, grouping), never who: who is the group. Use ALL "
    "only when the question is about all MEPs. A search or table covers every member of its group: one step per kind of material and "
    "group, never member by member. `by` (votes and table) is a list in order, one entry per separate breakdown: \"per EP group, how many "
    "with industry ties, how many tobacco-control\" = [ep_group, tobacco_category] in one table, or one group and table per category; "
    "a separate number for each value is a breakdown, one number for several values together is a group. Most questions need two to "
    "five steps. What people say or think (views, themes, examples) is a search step: it reads the closest posts or comments and "
    "their themes. An ask for the posts or comments themselves (every one that meets its conditions, listed, or counted or ranked "
    "post by post or comment by comment) is a sql step over all the data. Each ask in the list says which steps give it. "
    "Fields a tool does not use: empty or null.")

# the planner's instructions: the opening, the tools as their files describe them, the rules
SYSTEM = _OPENING + planner.tools_text(TOOL_LIST) + _RULES

# the settings of a step, in the order the planner's schema has had them since v1.0.8 (the schema is sent byte for byte the same)
ORDER = ("id", "tool", "within", "member_state", "member_state_except", "ep_group", "ep_group_except", "party", "party_except",
         "gender", "tobacco_category", "tobacco_category_except", "committee", "tobacco_searched", "with_tobacco_evidence",
         "file", "part", "by", "ask", "material", "request", "query", "meaning")
OWN_FIELDS = {"id": lambda store: {"type": "string"}, "tool": lambda store: {"type": "string", "enum": list(TOOLS)},
              "within": lambda store: {"type": "string"}, "ask": lambda store: {"anyOf": [{"type": "integer"}, {"type": "null"}]}}


def plan_schema(store):
    return planner.plan_schema(planner.object_schema(planner.step_props(TOOL_LIST, store, ORDER, OWN_FIELDS)))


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


def serving(ask):
    """The steps that give an ask its kind of material (the first reading's ask: its capability and material), as [(tool, the
    search's materials or None)], or None for any. One table for the check (serves) and the planner (each ask says it, 21 Dec
    2026: c-time-02 planned sql for "what commenters said", twice, as the planner never saw what the check wanted)."""
    cap, mat = ask.get("capability"), ask.get("material")
    if cap == "rows":   # the posts or comments themselves: only a query over all of them gives every one (18 Dec 2026)
        return [("sql", None)]
    if cap in ("members_table", "topic_counts"):
        return [("table", None)]
    if cap == "votes_table" or mat == "votes":
        return [("votes", None), ("table", None)]
    if cap == "member_facts" or mat == "facts":
        return [("table", None), ("find_members", None), ("search", {"facts"})]
    need = {"comments": {"comments"}, "own_posts": {"own_posts"}, "evidence": {"tobacco_evidence"},
            "own_words": {"own_posts", "tobacco_evidence"}}.get(mat)
    return None if need is None else [("search", need)]


def serving_text(ask):
    ways = serving(ask)
    if not ways:
        return ""
    return " (given by: " + " or ".join(f"a {t} step" + (f" on {' or '.join(sorted(m))}" if m else "") for t, m in ways) + ")"


def serves(ask, plan):
    """Can some step of the plan give this ask its kind of material?"""
    ways = serving(ask)
    return ways is None or any(s.get("tool") == t and (m is None or s.get("material") in m) for s in plan for t, m in ways)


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
    makes; what each tool needs (the tool's own check, in its file); ALL when the question names a group (unless the planner kept
    it after being told)."""
    problems, seen, seen_by = [], {}, {}
    c = SimpleNamespace(start=start, has_group=has_group, allow_all=allow_all, left_out=left_out, categories=categories, asks=asks,
                        vote_dates=vote_dates, conds=conds, where=None)
    for k, s in enumerate(plan, 1):
        sid, tool, within = (s.get("id") or "").strip(), s.get("tool"), (s.get("within") or "").strip()
        where = c.where = f"step {k} ({sid or 'no id'})"
        # (any unique name without a dot: the dot marks a step's result, "s1.against". 4 Dec 2026: a correction named its steps
        # s3a / s4a, the check wanted s1, s2 …, dropped them, and the vote and comment steps behind them never ran)
        if not re.fullmatch(r"[A-Za-z][\w-]{0,31}", sid) or sid in seen:
            problems.append(f"{where}: its id must be a new short name without a dot (s1, s2 …)")
        if tool not in TOOL:
            problems.append(f"{where}: unknown tool {tool!r}")
            continue
        base, _, suffix = within.partition(".")
        if within != "ALL" and within not in start:
            if base not in seen:
                problems.append(f"{where}: works within {within!r}, which is neither ALL, {', '.join(start) or 'a conversation group'}, "
                                "nor an earlier step's result")
            else:
                maker = TOOL[seen[base]]
                if ("." + suffix if suffix else "") not in maker.makes and not (maker.accepts and maker.accepts(suffix, seen_by.get(base))):
                    made = ", ".join(base + m for m in sorted(maker.makes)) or "no group"
                    problems.append(f"{where}: {base} is a {seen[base]} step, which makes {made}, not {within!r}")
        if within == "ALL" and has_group and tool in SERVES_ASK and not allow_all:
            problems.append(f"{where}: works on ALL, but the question is about a group of MEPs: build it with find_members and work "
                            "within it (keep ALL only if this step really is about every MEP)")
        stray = [f for f in WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence") if s.get(f) not in (None, [], "")]
        if tool != "find_members" and stray:
            # (4 Dec 2026: a plan kept Poland in its find_members step and wrote member_state_except: Poland on the table and search
            # steps, where who fields do nothing: the Poles were searched)
            problems.append(f"{where}: {', '.join(stray)} is a condition on who, which only a find_members step applies: put it there "
                            "(with what it leaves out) and work within that step's group")
        problems += TOOL[tool].check(s, c) if TOOL[tool].check else []
        if asks and tool in SERVES_ASK and not allow_all:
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
            if no_condition(s) and s.get("id"):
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
    """A step in plain words for the user, from code (the step's tool, its group's label, the plan's own request words): the
    tool's own words, in its file (an unknown tool reads as a search)."""
    return TOOL.get(s.get("tool"), _search.TOOL).step_text(s, label)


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
    t = TOOL.get(s.get("tool"))
    own = t.group_label(s, suffix) if t and t.group_label else None
    if own:
        return own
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
    t = TOOL.get(s.get("tool"))
    return t.result_text(s, out) if t and t.result_text else "done"


async def run_plan(question, rt, history, store, search_fn, t0, start_groups, body, progress=None, user_filters=None):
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
             + "\n".join(f"{k}. {a['text']}{serving_text(a)}" for k, a in enumerate(asks, 1))
             + "\n\nGroups from the conversation: " + ("; ".join(
                 f"{h} = {groups.label(h)}" + (f": {named}" if (named := sql_rows.members_text(store, groups.ids(h))) else "")
                 for h in start) or "none"))
    # the panel's filters (21 Dec 2026): "this MEP" is the panel's; without them the planner wrote `name = 'this MEP'` in sql (post-14)
    panel = sql_rows.panel_text(store, scope.merge_filters(user_filters or {}, {}))
    if panel:
        intro += f"\n\nThe panel's filters (every step and the sql tool's views already hold only these): {panel}"
    # the vote files with when they were voted (facts from the data): "this year" can only be planned on the votes of this year
    vote_dates = {r["f"]: (r["lo"], r["hi"]) for r in store.q(
        "SELECT split_part(file, ' — ', 1) AS f, MIN(date) AS lo, MAX(date) AS hi FROM votes WHERE COALESCE(date, '') <> '' GROUP BY 1")}
    if vote_dates:
        intro += "\n\nVote files, with when they were voted: " + "; ".join(
            f"{f} ({lo}{'' if lo == hi else ' to ' + hi})" for f, (lo, hi) in sorted(vote_dates.items()))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": intro}]
    schema = plan_schema(store)
    real = router.unwire(store.enums)
    # (a list's strings only: sql's `meaning` is a list of objects, 21 Dec)
    unwire = lambda s: {k: ([real.get(x, x) if isinstance(x, str) else x for x in v] if isinstance(v, list)  # noqa: E731
                            else real.get(v, v) if k == "file" and v else v) for k, v in s.items()}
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
        msgs = planner.send_back(msgs, plan, problems)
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

    ctx = SimpleNamespace(groups=groups, store=store, made=made, results=results, meant=meant, conds=conds, asks=asks, body=body,
                          search_fn=search_fn, user_filters=user_filters or {})

    async def one(k, s):
        t = time.perf_counter()
        text = None
        try:
            handle = group_of(s["within"])
            text = step_text(s, groups.label(handle))
            say({"kind": "step", "id": s.get("id"), "state": "running", "text": text})
            if s["tool"] in TOOL:
                out = await TOOL[s["tool"]].run(ctx, k, s, handle)
            else:
                out = await run_request(ctx, k, s, handle)
        except ToolError as e:
            out = {"note": str(e)}
        except router.RouterUnavailable:
            raise
        except Exception as e:   # noqa: BLE001 - one failed step is said; the others run
            log.exception("plan step %s failed", s.get("id"))
            out = {"note": f"{type(e).__name__}: this step failed"}
        tool = TOOL.get(s["tool"])
        if tool and tool.shown and "note" not in out:
            out["shown"] = tool.shown(ctx, out)
        say({"kind": "step", "id": s.get("id"), "state": "skipped" if "note" in out else "done",
             "text": text or step_text(s, plan_label(s.get("within"), plan, labels)), "result": out.get("shown") or result_text(s, out, groups)})
        trace["steps"].append({"id": s.get("id"), "ask": s.get("ask"), "text": text or step_text(s, plan_label(s.get("within"), plan, labels)), "tool": s.get("tool"),
                               "within": s.get("within"), "request": s.get("request"),
                               "material": s.get("material"), "file": s.get("file"), "out": out, "ms": round((time.perf_counter() - t) * 1000)})

    def stop(why, todo):
        trace["skipped"] = [s.get("id") for _, s in todo]
        if why == "time":
            trace["stopped"] = "time"
        for _, s in todo:
            say({"kind": "step", "id": s.get("id"), "state": "skipped", "text": step_text(s, plan_label(s.get("within"), plan, labels)),
                 "result": "not searched: the time for this question ran out" if why == "time" else f"not searched: {s.get('within')} made no group"})

    # in waves: every step whose groups are made runs at once (references only point back, so each wave makes progress)
    await planner.run_waves(list(enumerate(plan, 1)),
                            lambda s: s["within"].partition(".")[0] in made or s["within"] == "ALL" or s["within"] in start,
                            one, lambda: time.perf_counter() - t0 > config.PARTS_START_BY_S, stop)
    results.sort(key=lambda r: r["step"])
    trace["groups"] = {h: {k: v for k, v in g.items() if k != "ids"} for h, g in groups.g.items()}
    return results, trace


class Complex(Skill):
    name = "complex"

    def applies(self, turn: Turn) -> bool:
        # several asks, or a long or strategic question: the tool loop, every group handed on as data (4 Dec 2026)
        # or an ask for the posts or comments themselves (capability rows, 18 Dec 2026): only the plan's sql tool reads every one
        rows = any(a.get("answerable") and a.get("capability") == "rows" for a in turn.rt.get("asks") or [])
        return config.TOOL_LOOP and turn.may_split and bool(turn.pieces or rows or parts.should_split(turn.question))

    def rescues(self, turn: Turn, missing=(), nothing_found=False) -> bool:
        # an ask the one search left without material: the question through the loop, not the ask's sentence read again alone (that
        # re-reading lost the question's group, the same way parts did; decision 3, 4 Dec 2026). Nothing found at all: asks that need
        # different filters, read as one search, can exclude each other (c-q03, 30 Nov)
        return config.TOOL_LOOP and turn.may_split and (nothing_found or any(searched(a) for a in missing))

    async def run(self, turn: Turn):
        """The tool loop, then the shared answer step. The groups the loop starts with are the ones only the conversation can give
        (the list on screen, the member discussed, the rest of a group: carried_who) or the members the question names; every
        other group it builds itself. Each ask of the whole reading that no result covers gets a LIMIT line (CLAUDE.md 4).
        None: the loop gave nothing (the caller goes on as before)."""
        kit, rt = turn.kit, turn.rt
        start = []
        carried = kit.carried_who(rt)
        if carried:
            start.append(("CHAT", carried, "the MEPs this conversation is about"))
        elif rt.get("member_names") and rt.get("member_ids"):
            start.append(("NAMED", list(rt["member_ids"]), "the members the question names: " + ", ".join(rt["member_names"])[:150]))

        async def search(bound):
            res = await kit.search(turn.store, bound, turn.user_filters, turn.ticked, turn.body)
            if res.get("scope_drops"):
                log.warning("scope gate dropped %d items (tool loop): %s", len(res["scope_drops"]), res["scope_drops"][:5])
            return res
        t1 = time.perf_counter()
        try:
            results, loop_trace = await run_plan(turn.question, rt, turn.history, turn.store, search, turn.t0, start, turn.body,
                                                  turn.progress, turn.user_filters)
        except router.RouterUnavailable:
            raise
        except Exception:   # noqa: BLE001 - the question still gets today's path
            log.exception("the tool loop failed; parts instead")
            return None
        turn.timings["loop"] = round((time.perf_counter() - t1) * 1000)
        if turn.trace is not None:
            turn.trace.setdefault("population", {})["tool_loop"] = loop_trace
        if not results:
            log.warning("the tool loop made no table or search: %r", turn.question[:120])
            return None
        asks = [a for a in rt.get("asks") or [] if a["answerable"] and searched(a)]
        missing = [a for a in asks if not any(r["res"] is not None and not r["fixed"] and kit.covered(a, r["res"]) for r in results)]
        turn.timings["search"] = round((time.perf_counter() - turn.t0) * 1000)
        # (an ask whose breakdown the plan lacked and code couldn't place, add_groupings: said, never answered without it)
        gaps = [f"MAIA couldn't break this part down as asked: \"{t}\". Say so in its place; don't present another breakdown as this one."
                for t in loop_trace.get("not_covered") or []] + \
            [f"MAIA can't break this part down by {', '.join(GROUP_WORDS.get(g, g) for g in a['cannot_by'])}: \"{a['text']}\". Say so "
             "in its place; give the other breakdowns asked for." for a in asks if a.get("cannot_by")]
        out = kit.write(turn.body, turn.question, [r["part"] for r in results], results, turn.history, turn.store, turn.timings,
                        turn.t0, turn.trace, rt.get("asks"), extra_limits=[kit.limit_line(a) for a in missing] + gaps)
        # the steps as the user watched them (the stream's progress events), kept with the answer: the panel shows them under it
        # as "How MAIA searched", also when the chat is opened again
        out[0]["search_steps"] = [{"id": st["id"], "text": st.get("text"), "state": "skipped" if "note" in st["out"] else "done",
                                   "result": st["out"].get("shown") or result_text(st, st["out"], None)}
                                  for st in loop_trace.get("steps") or []]
        # how the plan was made: each plan call's time and what the check sent back (8 Dec 2026: the loop took 57% longer after the
        # grouping checks; the test runs couldn't show whether corrections were the cause). Read by the tests, not shown by the panel
        out[0]["plan_checks"] = {"plan_ms": loop_trace.get("plan_ms") or [], "sent_back": loop_trace.get("problems") or [],
                                 "repaired": loop_trace.get("repaired") or [], "not_covered": loop_trace.get("not_covered") or [],
                                 "steps_planned": [len(p) for p in loop_trace.get("plans") or []],
                                 "plans": loop_trace.get("plans") or []}   # (each plan as written: the log, as the post dive's)
        out[0]["reading"] = reading_record(rt)
        return out


COMPLEX = Complex()
