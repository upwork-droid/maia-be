"""The post deep dive's plan (17 Dec 2026): a specific question about one post, planned over the post's own tools (comments, count,
sql: one file each) with the planner complex mode uses (skills/planner.py): one AI call writes the whole plan, code checks it and
sends it back once with the reasons, then the steps run in waves (a step that uses "s1.top" waits for s1). Each step's result is
one part of the answer, in the answer step's own shape."""
import copy
import logging
import time
from types import SimpleNamespace

from ... import config, llm, router
from ...shared import COMMENTS
from .. import planner
from . import comments as _comments, count as _count, rows, sql as _sql, summary

log = logging.getLogger("maia.post")

TOOL_LIST = (_comments.TOOL, _count.TOOL, _sql.TOOL)
TOOL = {t.name: t for t in TOOL_LIST}

_OPENING = ("You plan how to answer a question about ONE social-media post by a Member of the European Parliament and the comments "
            "under it. MAIA holds {stored} of the {listed} comments posted under it; you plan over those. Write the whole plan at "
            "once; you do not write the answer. Each step has an id (s1, s2 …) and a tool. A step can use an earlier step's result: "
            "\"s1.top\" (the first row of a count by theme), \"s1.top:3\" (its first three rows). Most questions need one to three "
            "steps. ")
_RULES = ("Plan only for the asks about this post; any other ask is answered elsewhere. Unused settings are null.")


def system(p):
    listed = f"{p.listed:,}" if p.listed is not None else "an unknown number of"
    return _OPENING.format(stored=f"{p.stored:,}", listed=listed) + planner.tools_text(TOOL_LIST) + _RULES


def plan_schema(store):
    """One step schema per tool (anyOf): a step has only its own tool's settings."""
    steps = []
    for t in TOOL_LIST:
        props = {"id": {"type": "string"}, "tool": {"type": "string", "enum": [t.name]}}
        props.update({f: make(store) for f, make in t.fields.items()})
        steps.append(planner.object_schema(props))
    return planner.plan_schema(steps)


def intro(question, rt, p, themes):
    asks = [a for a in rt.get("asks") or [] if a.get("about_post")] or rt.get("asks") or []
    words = f'"{" ".join((p.text or "").split())[:600]}"' if p.text else "(MAIA doesn't hold its words)"
    return (f"Question: {question}\n\nIts asks about the post:\n" + "\n".join(f"{k}. {a['text']}" for k, a in enumerate(asks, 1))
            + f"\n\nThe post: {p.label()}: {words}\nIn sql this post is platform = '{p.platform}' AND post_id = '{p.post_id}' "
            f"(member_id {p.member_id}); a search by meaning in its comments: member_ids [{p.member_id}], platform "
            f"'{p.platform}', post_id '{p.post_id}'.\nIts themes (the values `theme` can take, each with its reception), most "
            "comments first: " + ("; ".join(f"{label} ({rec})" for label, (_, rec) in themes.items()) or "none"))


def check(plan):
    """What makes the plan unable to run, in words for the planner: ids, tools, references (only back, to a count by theme), and each
    tool's own checks."""
    out, seen = [], {}
    for k, s in enumerate(plan, 1):
        where = f"step {k} ({s.get('id')})"
        sid, tool = s.get("id"), TOOL.get(s.get("tool"))
        if not sid or sid in seen:
            out.append(f"{where}: each step needs its own id")
        if tool is None:
            out.append(f"{where}: unknown tool {s.get('tool')}")
            continue
        m = rows.REF.fullmatch((s.get("theme") or "").strip())
        if m:
            ref = seen.get(m.group(1))
            if ref is None:
                out.append(f"{where}: {s['theme']} names no earlier step")
            elif not (TOOL[ref["tool"]].accepts and TOOL[ref["tool"]].accepts("top", ref.get("by"))):
                out.append(f"{where}: {s['theme']}: only a count by theme makes .top")
        if tool.check:
            out += tool.check(s, SimpleNamespace(where=where))
        if sid:
            seen[sid] = s
    if not plan:
        out.append("the plan has no step")
    return out


def _ready(s, done):
    m = rows.REF.fullmatch((s.get("theme") or "").strip())
    return not m or m.group(1) in done


async def run_dive(turn, p, first=True):
    """-> (results in the answer step's shape, the steps as the user saw them, how the plan was made). first: these parts open the answer (no summary
    before them), so the first carries the reading."""
    store, rt, say = turn.store, turn.rt, turn.progress or (lambda ev: None)
    themes = rows.themes_of(store, p)
    msgs = [{"role": "system", "content": system(p)}, {"role": "user", "content": intro(turn.question, rt, p, themes)}]
    schema = plan_schema(store)
    trace = {"plans": [], "problems": [], "steps": [], "plan_ms": []}
    tp = time.perf_counter()
    plan = (await llm.complete_json(msgs, schema, name="plan")).get("steps") or []
    trace["plan_ms"].append(round((time.perf_counter() - tp) * 1000))
    trace["plans"].append(copy.deepcopy(plan))
    problems = check(plan)
    if problems:   # one correction, then the steps that can run
        trace["problems"].append(problems)
        msgs = planner.send_back(msgs, plan, problems)
        tp = time.perf_counter()
        plan = (await llm.complete_json(msgs, schema, name="plan")).get("steps") or []
        trace["plan_ms"].append(round((time.perf_counter() - tp) * 1000))
        trace["plans"].append(copy.deepcopy(plan))
        problems = check(plan)
        if problems:
            trace["problems"].append(problems)
            bad = {x.split(" (")[0] for x in problems}
            plan = [s for k, s in enumerate(plan, 1) if f"step {k}" not in bad]

    parts, done, embedded = {}, set(), {}

    async def embed(text):
        if text not in embedded:
            embedded[text] = await store.embed_query(text)
        return embedded[text]

    def fetch(ids):
        if not ids:
            return []
        got = store.cols[COMMENTS].get(ids=ids, include=["documents", "metadatas"])
        return [{"kind": "comment", "id": i, "text": d, "md": m, "distance": None, "via": "post deep dive"}
                for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]

    def add(k, s, heading, **res):
        parts[k] = summary.result(heading, summary.blank(**res))

    ctx = SimpleNamespace(store=store, post=p, themes=themes, made={}, embed=embed, fetch=fetch, add=add, user_filters=turn.user_filters)
    texts = {s.get("id"): TOOL[s["tool"]].step_text(s) for s in plan if s.get("tool") in TOOL}
    say({"kind": "plan", "steps": [{"id": s.get("id"), "text": texts.get(s.get("id"))} for s in plan]})

    async def one(k, s):
        t = time.perf_counter()
        say({"kind": "step", "id": s.get("id"), "state": "running", "text": texts.get(s.get("id"))})
        try:
            out = await TOOL[s["tool"]].run(ctx, k, s)
        except rows.StepError as e:
            out = {"note": str(e)}
        except router.RouterUnavailable:
            raise
        except Exception as e:   # noqa: BLE001 - one failed step is said; the others run
            log.exception("post step %s failed", s.get("id"))
            out = {"note": f"{type(e).__name__}: this step failed"}
        done.add(s.get("id"))
        texts[s.get("id")] = out.get("text") or texts.get(s.get("id"))   # (a reference named: "theme s1.top" -> the theme itself)
        shown = out.get("shown") or (f"not run: {out['note']}" if "note" in out else None)
        say({"kind": "step", "id": s.get("id"), "state": "skipped" if "note" in out else "done", "text": texts.get(s.get("id")),
             "result": shown})
        trace["steps"].append({"id": s.get("id"), "tool": s.get("tool"), "text": texts.get(s.get("id")), "step": s, "out": out,
                               "ms": round((time.perf_counter() - t) * 1000)})

    def stop(why, todo):
        trace["skipped"] = [s.get("id") for _, s in todo]
        for _, s in todo:
            done.add(s.get("id"))
            trace["steps"].append({"id": s.get("id"), "tool": s.get("tool"), "text": texts.get(s.get("id")), "step": s,
                                   "out": {"note": "the time for this question ran out" if why == "time" else "the step it uses didn't run"}})

    await planner.run_waves(list(enumerate(plan, 1)), lambda s: _ready(s, done), one,
                            lambda: time.perf_counter() - turn.t0 > config.PARTS_START_BY_S, stop)
    trace["steps"].sort(key=lambda x: [s.get("id") for s in plan].index(x["id"]) if x["id"] in [s.get("id") for s in plan] else 0)
    results = [parts[k] for k in sorted(parts)]
    if results and first:
        results[0]["rt"] = rt
    if turn.trace is not None:
        turn.trace.setdefault("population", {}).setdefault("post_dive", {})["plan"] = trace
    steps = [{"id": x["id"], "text": x["text"], "state": "skipped" if "note" in x["out"] else "done",
              "result": x["out"].get("shown") or x["out"].get("note")} for x in trace["steps"]]
    # a step that didn't run is said in the answer, never left out silently
    notes = [f"This step didn't run: {x['text']} ({x['out']['note']}). Say what it would have answered is missing."
             for x in trace["steps"] if "note" in x["out"]]
    if notes:
        if results:
            results[0]["res"]["limits"] = list(results[0]["res"].get("limits") or []) + notes
        else:
            results = [summary.result("The steps planned for this question", summary.blank(limits=notes), rt if first else None)]
    checks = {"plan_ms": trace["plan_ms"], "sent_back": trace["problems"], "steps_planned": [len(x) for x in trace["plans"]],
              "plans": trace["plans"]}
    return results, steps, checks


__all__ = ["run_dive", "TOOL_LIST", "system", "plan_schema", "check"]
