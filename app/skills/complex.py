"""Complex mode: a question with several asks (or a long one) as a plan of steps, checked before it runs (plan-check-run). Its
instructions, tools and checks are app/tools.py; this module is its entrance and its hand-over to the shared answer step.
Moved here from main.py unchanged (15 Dec 2026): the same conditions, the same run, the same answer pieces."""
import logging
import time

from .. import config, parts, router, tools
from ..route.asks import GROUP_WORDS, searched
from .base import Skill, Turn

log = logging.getLogger("maia")


class Complex(Skill):
    name = "complex"

    def applies(self, turn: Turn) -> bool:
        # several asks, or a long or strategic question: the tool loop, every group handed on as data (4 Dec 2026)
        return config.TOOL_LOOP and turn.may_split and bool(turn.pieces or parts.should_split(turn.question))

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
            results, loop_trace = await tools.run(turn.question, rt, turn.history, turn.store, search, turn.t0, start, turn.body,
                                                  turn.progress)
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
        # (an ask whose breakdown the plan lacked and code couldn't place, tools.add_groupings: said, never answered without it)
        gaps = [f"MAIA couldn't break this part down as asked: \"{t}\". Say so in its place; don't present another breakdown as this one."
                for t in loop_trace.get("not_covered") or []] + \
            [f"MAIA can't break this part down by {', '.join(GROUP_WORDS.get(g, g) for g in a['cannot_by'])}: \"{a['text']}\". Say so "
             "in its place; give the other breakdowns asked for." for a in asks if a.get("cannot_by")]
        out = kit.write(turn.body, turn.question, [r["part"] for r in results], results, turn.history, turn.store, turn.timings,
                        turn.t0, turn.trace, rt.get("asks"), extra_limits=[kit.limit_line(a) for a in missing] + gaps)
        # the steps as the user watched them (the stream's progress events), kept with the answer: the panel shows them under it
        # as "How MAIA searched", also when the chat is opened again
        out[0]["search_steps"] = [{"id": st["id"], "text": st.get("text"), "state": "skipped" if "note" in st["out"] else "done",
                                   "result": st["out"].get("shown") or tools.result_text(st, st["out"], None)}
                                  for st in loop_trace.get("steps") or []]
        # how the plan was made: each plan call's time and what the check sent back (8 Dec 2026: the loop took 57% longer after the
        # grouping checks; the test runs couldn't show whether corrections were the cause). Read by the tests, not shown by the panel
        out[0]["plan_checks"] = {"plan_ms": loop_trace.get("plan_ms") or [], "sent_back": loop_trace.get("problems") or [],
                                 "repaired": loop_trace.get("repaired") or [], "not_covered": loop_trace.get("not_covered") or [],
                                 "steps_planned": [len(p) for p in loop_trace.get("plans") or []]}
        return out


COMPLEX = Complex()
