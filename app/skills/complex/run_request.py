"""The request runner complex mode's table, search and votes share (moved from app/tools.py's table_or_search unchanged, 17 Dec
2026). A table or search is a request in plain words: the router reads it as it reads any question (one AI call), then it is bound
to the step's group (the group's ids go into member_ids and the member filters are ANDed, scope.who_sql, so a request narrows its
group and never widens it; sharing nobody, nothing is searched) and run through the ordinary search (app/retriever.py). Steps that
mean the same run once. A table hands its rows on to later steps (.listed, .top, .top:K)."""
import copy
import json
import time

from ... import populations, router
from ...answer import fixed_reply
from ...route.asks import conditions_for, vote_step_conditions
from .groups import TABLE_KEY, by_of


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


async def run_request(ctx, k, s, handle, material=None):
    """One table or search step. material: a search's (what the material is, in words; the sources it needs; its kind as the
    asks name it), from the search tool; None for a table."""
    groups, store, body, conds, meant, results, made, asks = (ctx.groups, ctx.store, ctx.body, ctx.conds, ctx.meant, ctx.results,
                                                              ctx.made, ctx.asks)
    lead, need, kind = material or (None, None, None)
    ids = groups.ids(handle)
    if ids is not None and not ids:
        return {"note": f"{s['within']} has no members, so there is nothing to search"}
    asked = s.get("request") or ""
    if s["tool"] == "search":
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
    n = s.get("ask")
    cond = conds.get(n)
    mine = "votes" if s.get("code_request") else kind if s["tool"] == "search" else None
    if s.get("code_request"):   # a votes step: dated only when its ask is about the votes (asks.vote_step_conditions, 23 Dec 2026)
        cond = vote_step_conditions(asks[n - 1] if isinstance(n, int) and 1 <= n <= len(asks) else None, cond)
    elif cond and mine:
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
        if not set(need) & set(bound.get("suggested_sources") or []):
            bound["suggested_sources"] = list(dict.fromkeys(need + list(bound.get("suggested_sources") or [])))
    res = await ctx.search_fn(bound)
    # what the answer is told this part is: the ask's own words from the reading, never the planner's request (9 Dec 2026: the
    # ranking ran on all dates, as its ask said, and was headed "during 2026" from the planner's words); a votes step's
    # request is written by code and says its file and breakdown
    n = s.get("ask")
    own = asks[n - 1]["text"] if isinstance(n, int) and 1 <= n <= len(asks) and not s.get("code_request") else None
    heading = (f"{lead}: {own}" if s["tool"] == "search" else own) if own else asked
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
