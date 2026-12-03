"""Record how the router reads questions, then replay any router version on exactly those readings: no AI call, free, the same
input every time, so a refactor can be checked route by route (router refactor plan, phase 1; 1 Dec 2026).

  record: runs an existing test tool in this process with two wrappers on: `router.route` (its 10 inputs and its final route)
          and the AI call it makes (`llm.complete_json` named "route", 1-3 per question, raw replies in order). Every route the
          tool makes is appended to the corpus. The tool runs as it normally would (and costs what it normally costs).
    ../.venv/bin/python -u route_replay.py record reports/route_corpus.jsonl -- router_cases.py names
    ../.venv/bin/python -u route_replay.py record reports/route_corpus.jsonl -- eval_questions.py --file eval_hard.jsonl --no-answer
  replay: re-runs today's router code on every recorded case, the AI replies served from the corpus, and compares the routes.
    ../.venv/bin/python route_replay.py replay reports/route_corpus.jsonl [--ignore who,by] [--out reports/route_replay.md]

Readings are kept at the AI call itself, before the router cleans them, so a changed schema or cleaning can still be replayed;
a case whose replay asks the AI something new (a call the recording doesn't have) is reported, never sent to the AI. The
database must be the one the corpus was recorded on (names, members and committees are looked up there).
"""
import argparse
import asyncio
import collections
import contextvars
import copy
import json
import os
import runpy
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ.setdefault("RATE_LIMIT_PER_MIN", "100000")

INPUTS = ("question", "history", "known_names", "pending_names", "focus_members", "focus_choice", "has_filter", "ticked_members", "cleared")
CALLS = contextvars.ContextVar("route_calls", default=None)


def plain(x):
    """JSON-safe and order-stable: tuples and sets to lists (sets sorted), everything else as JSON has it."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((plain(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)


def bind_inputs(args, kwargs):
    named = dict(zip(("question", "history", "store") + INPUTS[2:], args))
    named.update(kwargs)
    return {k: plain(named.get(k)) for k in INPUTS}


def record(corpus, tool, tool_args):
    from app import llm, router
    real_llm, real_route, lock, n = llm.complete_json, router.route, threading.Lock(), [0]

    async def llm_spy(messages, schema, name="route", **kw):
        out = await real_llm(messages, schema, name=name, **kw)
        calls = CALLS.get()
        if name == "route" and calls is not None:
            calls.append(copy.deepcopy(out))
        return out

    async def route_spy(*args, **kwargs):
        token = CALLS.set([])
        error = None
        try:
            result = await real_route(*args, **kwargs)
            return result
        except Exception as e:   # noqa: BLE001 - recorded, then raised as before
            result, error = None, f"{type(e).__name__}: {e}"[:300]
            raise
        finally:
            case = {"source": f"{os.path.basename(tool)} {' '.join(tool_args)}".strip(), "inputs": bind_inputs(args, kwargs),
                    "llm": CALLS.get(), "route": plain(copy.deepcopy(result)) if result is not None else None, "error": error}
            CALLS.reset(token)
            with lock:
                with open(corpus, "a", encoding="utf-8") as f:
                    f.write(json.dumps(case, ensure_ascii=False) + "\n")
                n[0] += 1

    llm.complete_json, router.route = llm_spy, route_spy
    sys.argv = [tool] + tool_args
    try:
        runpy.run_path(tool, run_name="__main__")
    except SystemExit:
        pass
    print(f"\nroute_replay: {n[0]} routes recorded -> {corpus}", flush=True)


class NotRecorded(Exception):
    pass


def replay(corpus, ignore, out, trace_out=None):
    from app import llm, router, store as ST
    store = ST.Store()
    queue = contextvars.ContextVar("replies", default=None)

    async def served(messages, schema, name="route", **kw):
        q = queue.get()
        if name != "route" or q is None:
            raise NotRecorded(f"an AI call ({name}) outside a recorded route")
        if not q:
            raise NotRecorded("the router asked the AI once more than the recording has")
        return copy.deepcopy(q.pop(0))
    llm.complete_json = served

    cases = [json.loads(line) for line in open(corpus, encoding="utf-8") if line.strip()]
    same, diffs, failed, field_count = 0, [], [], collections.Counter()
    traces = []

    async def one(case):
        queue.set(list(case["llm"] or []))
        i = case["inputs"]
        trace = {} if trace_out else None
        result = await router.route(i["question"], i["history"] or [], store, i["known_names"], i["pending_names"], i["focus_members"],
                                    i["focus_choice"], i["has_filter"] or False, i["ticked_members"], i["cleared"], trace=trace)
        if trace_out:
            traces.append({"source": case.get("source"), "inputs": i, "raw_readings": case["llm"], "population": trace})
        return result

    for k, case in enumerate(cases):
        if case.get("error") or case.get("route") is None:
            continue
        try:
            now = plain(asyncio.run(one(case)))
        except Exception as e:   # noqa: BLE001
            failed.append((k, case, f"{type(e).__name__}: {e}"[:200]))
            continue
        before = case["route"]
        changed = sorted(f for f in set(before) | set(now) if f not in ignore and before.get(f) != now.get(f))
        if changed:
            diffs.append((k, case, changed, before, now))
            field_count.update(changed)
        else:
            same += 1
    total = same + len(diffs) + len(failed)
    lines = [f"# Route replay: {corpus}", "", f"{total} routes replayed: **{same} identical**, {len(diffs)} different, {len(failed)} failed"
             + (f" (ignored fields: {', '.join(sorted(ignore))})" if ignore else ""), ""]
    if field_count:
        lines += ["## Fields that differ", ""] + [f"- {f}: {n}" for f, n in field_count.most_common()] + [""]
    if diffs:
        lines += ["## Differences", ""]
        for k, case, changed, before, now in diffs:
            lines.append(f"### #{k} {case['inputs']['question'][:120]}  ({case['source']})")
            for f in changed:
                lines.append(f"- **{f}**: `{json.dumps(before.get(f), ensure_ascii=False)[:300]}` → `{json.dumps(now.get(f), ensure_ascii=False)[:300]}`")
            lines.append("")
    if failed:
        lines += ["## Failed to replay", ""] + [f"- #{k} {c['inputs']['question'][:100]}: {why}" for k, c, why in failed]
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    if trace_out:
        with open(trace_out, "w", encoding="utf-8") as f:
            for trace in traces:
                f.write(json.dumps(plain(trace), ensure_ascii=False) + "\n")
    print(f"{total} routes replayed: {same} identical, {len(diffs)} different, {len(failed)} failed -> {out}")
    for f, n in field_count.most_common(12):
        print(f"  {f:24} {n}")
    return 0 if not diffs and not failed else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("corpus")
    r.add_argument("tool", nargs=argparse.REMAINDER, help="-- <tool.py> <its arguments>")
    p = sub.add_parser("replay")
    p.add_argument("corpus")
    p.add_argument("--ignore", default="", help="comma-separated route fields not compared")
    p.add_argument("--out", default=None)
    p.add_argument("--trace-out", help="JSONL with the recorded AI reading and each population-selection change; no new AI calls")
    a = ap.parse_args()
    if a.cmd == "record":
        tool = [x for x in a.tool if x != "--"]
        if not tool:
            sys.exit("record <corpus> -- <tool.py> <its arguments>")
        record(a.corpus, tool[0], tool[1:])
    else:
        out = a.out or os.path.splitext(a.corpus)[0] + "_replay.md"
        sys.exit(replay(a.corpus, {f for f in a.ignore.split(",") if f}, out, a.trace_out))


if __name__ == "__main__":
    main()
