"""A long question in parts, searched in sequence (the user's design, 28 Nov 2026): "We're preparing for the excise talks: which
groups voted against, how many of them have industry ties, and what do commenters on their pages say about taxes?" got ONE
question type, one search, and "What was found does not show …" for the other parts (s-long-01, -02, -06).

  1. should_split: long (WORDS_MIN+ words), several questions, a numbered list, or an advice / strategy question. Short questions
     are never split, so they behave exactly as before.
  2. split: one router-model call (strict JSON) -> one standalone part per thing asked (no cap: 3 Dec 2026). A strategy question ("which MEPs should we
     approach?") becomes the background questions the data can answer: how they voted, their evidence, roles, what they post,
     what commenters say. MAIA still doesn't choose (the advice limit).
  3. each part goes through the normal router and search. A part that builds on an earlier one ("of those …") gets the earlier
     parts as conversation history, with their scope, tables and "[Listed under this answer …]" lists, so the router resolves it; a part that
     doesn't is searched at the same time as the others. The user's ticked filters apply to every part.
  4. no part starts after START_BY_S seconds (config.PARTS_START_BY_S: the part and the answer must still fit the request limit). A part that wasn't searched, or
     found nothing, or needs a name made clear, says so in its block, and the answer says so in its section.
  5. merge: one context with a PART block each (numbered k.n so the parts never collide), the sources and the sources table of
     all parts together (each part's material passed the gate under that part's own scope).
"""
import asyncio
import re
import time

from . import config, llm, memory, populations, prompts
from .answer import fixed_reply
from .router import ADVICE

WORDS_MIN = int(getattr(config, "PARTS_WORDS_MIN", 35))
START_BY_S = float(getattr(config, "PARTS_START_BY_S", 60))
LISTED = "[Listed under this answer, in order:"
LIST_GROUP_MAX = 100   # a part's group handed on whole up to this size; larger (everyone, a big group): only who it found material for
SEVERAL = re.compile(r"\?[^?]{8,}\?|\(\s*[1-9a-d]\s*\)|(?:^|\s)[1-4][.)]\s|;\s|\b(?:firstly|secondly|thirdly)\b|\bas well as\b.*\?", re.S | re.I)

SPLIT_SYSTEM = """You split a user's question to a research chatbot about Members of the European Parliament into the separate
questions the chatbot must search for. The chatbot's data: each MEP's profile (party, EP group, member state, committees), their
tobacco evidence (meetings, parliamentary questions, plenary speeches, press; industry-aligned or tobacco-control, with strength),
their roll-call votes on tobacco files (the excise recast, the general arrangements for excise, the smoke-free recommendation),
their own posts on LinkedIn, X and Facebook, and what commenters write on their social media (themes, stances, examples).

Rules:
- One part per distinct thing asked. A question that asks one thing is ONE part: then set split false.
- Every part is a standalone question in the user's language: no "it", "they", "those" without saying who or what, EXCEPT when a
  part works on the result of an earlier part ("of those MEPs, …"): then write it as a follow-up ("Of those MEPs, which …") and set
  uses_previous true.
- Keep every condition the user gave (country, group, party, platform, period, tobacco side) in each part it applies to.
- A question asking MAIA to choose, recommend, target or advise ("who should we approach", "who is persuadable", "what message
  works", "who would a campaign hurt"): MAIA doesn't choose. Write instead the 2-4 BACKGROUND questions the data can answer that
  the user needs to decide themselves (for example how the MEPs concerned voted, their tobacco evidence, their roles or committees,
  what they say or post on the topic, how commenters react). Never write a part that asks MAIA to pick or rank people for a purpose.
- Every part the user asked, in the order asked: never leave one out, however many there are. Asks that need the same data for the same MEPs go into ONE part ("their party,
  group and committees"; "how they voted on the two files"). Never add topics the user didn't ask about (strategy background
  excepted). An instruction about the answer's form (a table, a word limit, a memo) is not a part, nor is a request to write
  something from the findings ("one sentence for a newsletter summarising this"): the answer writes it.
Reply with JSON only."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["split", "parts"],
          "properties": {"split": {"type": "boolean"},
                         "parts": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                                              "required": ["question", "uses_previous"],
                                                              "properties": {"question": {"type": "string"},
                                                                             "uses_previous": {"type": "boolean"}}}}}}


def should_split(question):
    q = question or ""
    return len(q.split()) >= WORDS_MIN or bool(SEVERAL.search(q)) or bool(ADVICE.search(q))


async def split(question, history):
    """-> the parts ([{question, uses_previous}], 2 or more) or [] (ask it as one question). A failed call = one question."""
    recent = [h for h in history[-4:] if h.get("role") in ("user", "assistant")]
    conv = "\n".join(f"{h['role']}: {(h.get('content') or '')[:600]}" for h in recent)
    msgs = [{"role": "system", "content": SPLIT_SYSTEM},
            {"role": "user", "content": (f"Conversation so far:\n{conv}\n\n" if conv else "") + f"Question: {question}"}]
    try:
        out = await llm.complete_json(msgs, SCHEMA, name="parts")
    except Exception:   # noqa: BLE001 - the question is then answered as one
        return []
    parts = [p for p in out.get("parts") or [] if (p.get("question") or "").strip()]
    if not out.get("split") or len(parts) < 2:
        return []
    parts[0]["uses_previous"] = False
    return parts


def _members_about(res, store):
    """The members a part is about, as the list a later part's "those" points to: a table of members is its own list (a top 5 stays
    those 5); otherwise the members its search found material for, then the rest of the group it searched. "Those MEPs" in the
    committee part of a five-part brief on 14 MEPs got the 9 with Facebook posts found by the part before (c-brief-02, 3 Dec 2026)."""
    out = [s["member"] for s in res.get("stakeholders") or []]
    scope = res.get("scope_obj")
    member_rows = any(r.get("name_en") or r.get("member") for r in (res.get("table") or {}).get("rows") or [])
    if member_rows or scope is None or scope.ids is None or len(scope.ids) > LIST_GROUP_MAX:
        return out
    rest = [m["name_en"] for m in store.members if m["member_id"] in scope.ids and m["name_en"] not in out]
    return out + rest


def _listed(res, store):
    names = "; ".join(f"{i}. {n}" for i, n in enumerate(_members_about(res, store), 1))
    return f"\n\n{LISTED} {names}]" if names else ""


def _previous_answer(result, store, number=None):
    """The facts a later part can refer to: its scope, member list and table, without choosing a row for the router."""
    res, rt = result["res"], result["rt"] or {}
    mem = memory.build(result["part"]["question"], {**res, "standalone_question": rt.get("standalone_question")}, "")
    mem.pop("listed_ids", None)
    mem["listed"] = _members_about(res, store)
    if number is not None:
        if "population_options" not in result:
            result["population_options"] = populations.options(result, store, number)
        mem["population_options"] = result["population_options"]
    if res.get("table") is not None:
        mem["table"] = {k: v for k, v in res["table"].items()
                        if k in ("target", "metric", "description", "columns", "rows", "totals", "shown", "total_rows", "partial")}
    if result["fixed"]:
        mem["summary"] = result["fixed"]
    return memory.text(mem) + _listed(res, store)


async def run(parts, history, store, search, t0, question=None):
    """Search each part: search(question, history, known, pending, focus) -> (rt, res). A part that uses the previous ones waits
    for them and gets their facts and the original question's plan as history; the others run at once.
    -> [{part, rt, res, fixed, skipped, ms}] in the parts' order."""
    done, tasks, state = [None] * len(parts), {}, {"known": None, "pending": None, "focus": None}
    question_context = []
    if question:
        plan = {"question": question, "parts": [p["question"] for p in parts],
                "summary": "The following turns are intermediate searches for this one question. "
                           "Resolve each part's references in the original question's context."}
        question_context = [{"role": "user", "content": question}, {"role": "assistant", "content": memory.text(plan)}]

    async def one(i, hist, known, pending, focus):
        if time.perf_counter() - t0 > START_BY_S:
            return {"part": parts[i], "rt": None, "res": None, "fixed": None, "skipped": True, "ms": 0}
        t = time.perf_counter()
        rt, res = await search(parts[i]["question"], hist, known, pending, focus)
        return {"part": parts[i], "rt": rt, "res": res, "fixed": fixed_reply(rt, res), "skipped": False,
                "ms": round((time.perf_counter() - t) * 1000)}

    for i, p in enumerate(parts):
        if p.get("uses_previous") and i:
            for j in range(i):   # everything before it first, then it sees their results
                if done[j] is None:
                    done[j] = await tasks[j]
            hist = list(history) + question_context
            hist.append({"role": "assistant", "content": memory.text({"part_request": {
                "number": i + 1, "question": p["question"], "original_question": question,
                "ask": (p.get("asks") or [None])[0], "uses_previous": True}})})
            for number, d in enumerate(done[:i], 1):
                if d["res"] is not None:
                    hist += [{"role": "user", "content": d["part"]["question"]},
                             {"role": "assistant", "content": _previous_answer(d, store, number)}]
            last = next((d for d in reversed(done[:i]) if d["rt"]), None)
            known = (last["rt"].get("known_names") if last else None) or {}
            pending = (last["rt"].get("pending_names") if last else None) or {}
            focus = (last["rt"].get("focus_members") if last else None) or []
            done[i] = await one(i, hist, known, pending, focus)
        else:
            tasks[i] = asyncio.create_task(one(i, history, None, None, None))
    for i in range(len(parts)):
        if done[i] is None:
            done[i] = await tasks[i]
    return done


_MARK = re.compile(r"\[(M?\d+|T)\]")


def merge(results, people_index):
    """-> (context, sources, res-like dict for the answer step). Each part's block is numbered k.n; a part that found nothing, needs
    a name made clear or wasn't searched says so in its block."""
    blocks, sources = [], []
    for k, r in enumerate(results, 1):
        head = f"=== PART {k}: {r['part']['question']}"
        if r["skipped"]:
            blocks.append(f"{head}\n(Not searched: the time for this question ran out. Say so in this part's section and suggest "
                          "asking it on its own.)")
            continue
        if r["fixed"]:
            blocks.append(f"{head}\n(No material for this part: {r['fixed']} Say so in this part's section.)")
            continue
        ctx, srcs = prompts.build_context(r["res"], people_index)
        ctx = _MARK.sub(lambda m: f"[{k}.{m.group(1)}]", ctx)
        for s in srcs:
            s["n"] = f"{k}.{s['n']}"
            s["part"] = k
        sources += srcs
        blocks.append(f"{head}\n{ctx}" if ctx.strip() else f"{head}\n(Nothing was found for this part. Say so in this part's section.)")
    used = [r["res"] for r in results if r["res"] is not None and not r["fixed"]]
    res = {"shape": "parts", "query_type": "parts", "overview": False, "missing_sources": [],
           "sources_used": list(dict.fromkeys(s for x in used for s in x.get("sources_used") or [])),
           "suggested_sources": list(dict.fromkeys(s for x in used for s in x.get("suggested_sources") or []))}
    return "\n\n".join(blocks), sources, res


def stakeholders(results):
    """The sources table of all parts: each member once, in the order the parts found them."""
    out, seen = [], set()
    for r in results:
        for s in ((r["res"] or {}).get("stakeholders") or []) if not r["fixed"] else []:
            if s.get("member_id") not in seen:
                seen.add(s.get("member_id"))
                out.append(s)
    return out
