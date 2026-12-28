"""The post deep dive (17 Dec 2026): a question about ONE post and its comments. The router reads whether it is (about_one_post:
overview / specific / both; skills/../router.py), code finds which post (find.py), and the answer comes from:
  - overview: the summary (summary.py), fixed queries, nothing planned by the AI;
  - specific / both: the post's own tools (dive.py: search its comments, count them, or a free query on them), planned as complex
    mode plans (skills/planner.py); both also gets the summary first.
Asks in the same question that aren't about the post are not answered here: a LIMIT line says they need their own question
(decision 6, 17 Dec). When which post can't be told, the user picks it from cards (meta.post_choices), never a guess."""
import logging
import time

from ..base import Skill, Turn, reading_record
from ...retriever import stakeholders
from . import find, summary
from ...shared import earlier_posts, find_earlier_post
from .dive import run_dive

log = logging.getLogger("maia.post")

ASK_POST = ("Which post do you mean? Paste its link (from the browser's address bar, or a post's \"Copy link\"), or name the MEP "
            "and describe the post (platform, roughly when, what it was about).")
HOW = {"id": "read from the link", "link": "the link matched a stored post", "chat": "the post this chat is on",
       "chosen": "the post picked", "earlier": "a post an earlier answer linked"}
PICK = "Which of these posts do you mean? Pick it below, and the question runs on that post."


async def find_post(turn):
    """-> (post, None) | (None, (message, [candidate posts]))."""
    rt, store, body = turn.rt, turn.store, turn.body
    why = None
    for link in find.links(turn.question, rt):
        found, why = find.lookup(store, link)
        posts = [p for p in (find.load(store, pl, pid, how) for pl, pid, how in found) if p]
        if len(posts) == 1:
            return posts[0], None
        if posts:   # one link, several stored posts (a Facebook link stored twice): the user picks
            return None, (PICK, posts)
        why = why or "not_found"
    picked = find_earlier_post(turn.history, rt.get("earlier_post")) if not why else None
    if picked:   # one an earlier answer linked, as the reading says (route/material: a label of the conversation's list), by its id
        p = find.load(store, picked["platform"], picked["post_id"], "earlier")
        if p:
            return p, None
    chat = getattr(body, "post", None)
    if chat and not why:   # the post the chat is on, or the one a "Dig into this post" button named
        p = find.load(store, chat.platform, chat.post_id, "chat")
        if p:
            return p, None
    cands = earlier_choices(turn) + await find.candidates(store, rt, (turn.user_filters or {}).get("member_id") or [])
    cands = [c for i, c in enumerate(cands) if c.ref() not in [x.ref() for x in cands[:i]]]
    head = (find.WHY[why] + " ") if why else ""
    if cands:
        return None, (head + PICK, cands)
    return None, (head + ASK_POST, [])


def earlier_choices(turn):
    """When the reading names no post: the posts the conversation's answers linked come first in the "which one?" pop-up, the newest
    answer's first (all of them: one of them is the likeliest meaning of "that one"), within the MEP(s) the reading has, if any."""
    ids = {str(i) for i in turn.rt.get("member_ids") or (turn.user_filters or {}).get("member_id") or []}
    out = []
    for e in earlier_posts(turn.history):
        p = find.load(turn.store, e["platform"], e["post_id"], "chosen")
        if p and (not ids or str(p.member_id) in ids):
            out.append(p)
    return out


def not_about_post(rt):
    """The asks of the question that aren't about the post (each ask's reading says so: about_post, route/asks.checked): said, not
    answered."""
    asks = rt.get("asks") or []
    # (a reading with no ask on the post contradicts its own about_one_post: then nothing is set aside)
    return [a for a in asks if not a.get("about_post")] if any(a.get("about_post") for a in asks) else []


class Post(Skill):
    name = "post"

    def applies(self, turn: Turn) -> bool:
        return bool(turn.rt.get("about_one_post"))

    async def run(self, turn: Turn):
        kit, rt, store = turn.kit, turn.rt, turn.store
        t1 = time.perf_counter()
        p, choice = await find_post(turn)
        turn.timings["find_post"] = round((time.perf_counter() - t1) * 1000)
        if turn.trace is not None:
            turn.trace.setdefault("population", {})["post_dive"] = {
                "post": p.ref() if p else None, "how": p.how if p else None, "ask": rt.get("about_one_post"),
                "candidates": [c.ref() for c in (choice or (None, []))[1]], "links": find.links(turn.question, rt)}
        if p is None:
            message, cands = choice
            res = summary.blank(sources_used=[])
            out = list(kit.write(turn.body, turn.question, [{"question": turn.question, "asks": []}],
                                 [summary.result(turn.question, res, rt)], turn.history, store, turn.timings, turn.t0, turn.trace))
            out[0].update(result_shape="post_choice", post_choices=[find.card(c) for c in cands], post=None)
            out[1], out[2] = message, None
            return tuple(out)
        results = []
        summary_ran = rt["about_one_post"] in ("overview", "both") or not p.stored
        if summary_ran:
            results = summary.pack(store, p, rt)
        steps, checks = [], None
        if rt["about_one_post"] in ("specific", "both") and p.stored:
            if not results:   # the post itself first (its words, what MAIA holds of it): a "nothing matched" still has its source
                results = [summary.section_post(p)]
                results[0]["rt"] = rt
            dive_results, steps, checks = await run_dive(turn, p, first=False)
            results += dive_results
        if not results:   # (the plan made nothing: the summary, rather than no answer)
            results, summary_ran = summary.pack(store, p, rt), True
        if not summary_ran:   # the sources table under the answer, over everything the steps found (the summary builds its own)
            table = stakeholders(store, [c for r in results for c in r["res"]["comments"]],
                                 [x for r in results for x in r["res"]["passages"]])
            # (and any MEP a step's own table names without a source of theirs: a sql count per MEP, 21 Dec 2026)
            seen = {s["member_id"] for s in table}
            table += [s for r in results for s in r["res"].get("stakeholders") or []
                      if s["member_id"] not in seen and not seen.add(s["member_id"])]
            results[0]["res"]["stakeholders"] = table
        turn.timings["search"] = round((time.perf_counter() - turn.t0) * 1000)
        others = [f"This part of the question isn't about the post: \"{a['text']}\". This answer is only about the post: say so in its "
                  "place, and suggest asking it as its own question." for a in not_about_post(rt)]
        out = kit.write(turn.body, turn.question, [r["part"] for r in results], results, turn.history, store, turn.timings, turn.t0,
                        turn.trace, [], extra_limits=others)
        out[0].update(result_shape="post", post=find.card(p), post_choices=[])
        # the steps as the user watched them ("How MAIA searched", kept with the answer), and how the plan was made (the log, tests)
        out[0]["search_steps"] = ([{"id": "find", "text": f"Finding the post ({HOW.get(p.how, p.how)})", "state": "done",
                                    "result": p.label()}]
                                  + ([{"id": "summary", "text": "The summary: the post, its reception against the usual, its themes, "
                                       "the most-liked comments, when they came", "state": "done",
                                       "result": f"{p.stored:,} comments read"}] if summary_ran else []) + steps)
        if checks:
            out[0]["plan_checks"] = checks
        out[0]["reading"] = reading_record(rt)
        return out


POST = Post()
