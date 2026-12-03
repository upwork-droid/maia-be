"""A compact memory of each answered turn (2 Dec 2026): what was asked, how it was read, whom it was about, its numbers, its summary
and the MEPs listed under it, as one small JSON. Built by code from the answer's own details (no model call), sent to the panel with
the answer (the "done" event; /api/chat's reply), and sent back by the panel for turns older than the last FULL_TURNS, in place of
their full text. No limit on the turns (3 Dec 2026: the 12-turn limit forgot the start of a long investigation), and a follow-up
can go back to any turn ("go back to the Italy brief: which of those voted against?").

Size: each model fits the turns to its budget measured on what it reads (router.router_turns, answer.messages; 3 Dec 2026:
measured on the whole texts, four long answers alone passed the budget and every older memory was dropped). Past the budget the
oldest memories are shortened to question, reading and list; only past that (a conversation of very many turns with long lists)
do the oldest turns go, and the model is told how many (fit).

The list under an answer travels as member ids ("listed_ids", 3 Dec 2026: names made every memory with a long list ~2.7x larger,
and the panel sends every memory with every question); maia-be names them again before any model reads them (expand). The two
newest "[Listed under this answer …]" lists stay what "those" / "the second one" mean (who.listed_names); the panel then sends
that turn's memory without its own copy of the list. An older list lives on in its memory, for the reading to name its members
when the question goes back to that turn.
"""
import json
import re

PREFIX = "[Turn memory: "
FULL_TURNS = 4      # the newest turns are sent whole; older ones as their memory
MAX_CHARS = 1600    # one memory, as built, besides its list (kept whole: "go back to that list" needs every member)
ROUTER_CHARS = 120_000   # the earlier turns as the router reads them (its model is cheap: ~30k tokens, about $0.003 a question at most)
ANSWER_CHARS = 30_000    # the earlier turns as the answer model reads them (~8k tokens)
_DECODER = json.JSONDecoder()
WHO_FILTERS = ("member_state", "ep_group", "party", "gender", "tobacco_seat", "tobacco_side", "strength", "evidence_types", "platform",
               "sentiment", "point_type", "date_from", "date_to", "committee", "tobacco_searched")


def _summary(text, limit=420):
    """The answer's summary: its first paragraph of prose (headings and bold labels dropped), cut at a sentence."""
    for block in re.split(r"\n\s*\n", text or ""):
        b = re.sub(r"^\s*#+\s*\**[^\n]*\n?", "", block.strip())          # a "## Summary" heading line
        b = re.sub(r"^\s*\*\*(?:Summary|Main points)\*\*:?\s*", "", b, flags=re.I)
        b = re.sub(r"\*\*(.+?)\*\*", r"\1", b).strip()
        if len(b) > 40 and not b.startswith(("|", "-", "•")):
            if len(b) <= limit:
                return b
            cut = b[:limit]
            return cut[:cut.rfind(". ") + 1] if ". " in cut else cut.rstrip() + "…"
    return ""


def _numbers(meta):
    """The numbers the answer stood on: its table's totals, and its rows when there are few (a vote's positions, two groups)."""
    t = meta.get("table") or meta.get("topic_stats") or {}
    out = [{"what": k, "value": v} for k, v in list((t.get("totals") or {}).items())[:4] if isinstance(v, (int, float, str))]
    rows = t.get("rows") or []
    if 0 < len(rows) <= 8:
        for r in rows:
            label = " · ".join(str(v) for k, v in r.items() if isinstance(v, str))[:90]
            val = next((v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)), None)
            if label and val is not None:
                out.append({"what": label, "value": val})
    return out[:10]


def build(question, meta, answer_text):
    """The memory of one answered turn, from its meta (main.prepare) and the answer as delivered."""
    meta = meta or {}
    scope = meta.get("scope") or {}
    filters = {k: v for k, v in (meta.get("filters_used") or {}).items() if k in WHO_FILTERS and v not in (None, [], "")}
    people = [s for s in meta.get("stakeholders") or [] if s.get("member")]
    names = [s["member"] for s in people]
    mem = {"question": (question or "")[:300], "understood": (scope.get("understood") or meta.get("standalone_question") or "")[:300],
           "kind": meta.get("query_type"), "about": {"members": names[:10], "filters": filters},
           "numbers": _numbers(meta), "summary": _summary(answer_text)}
    if people and all(s.get("member_id") for s in people):
        mem["listed_ids"] = ",".join(str(s["member_id"]) for s in people)   # (expand names them again)
    else:
        mem["listed"] = names
    # within MAX_CHARS besides the list: the numbers, the summary and the members named shortened in that order
    for shrink in (lambda m: m.update(numbers=m["numbers"][:4]),
                   lambda m: m.update(summary=_summary(answer_text, 220)), lambda m: m["about"].update(members=m["about"]["members"][:5])):
        if len(text({k: v for k, v in mem.items() if k not in ("listed", "listed_ids")})) <= MAX_CHARS:
            break
        shrink(mem)
    return mem


def text(mem):
    """The memory as the panel sends it in place of an older answer."""
    return PREFIX + json.dumps(mem, ensure_ascii=False, separators=(",", ":")) + "]"


def is_memory(content):
    return (content or "").startswith(PREFIX)


def _split(content):
    """A memory as the panel sent it -> (its dict, what follows it: one of the two newest lists, kept as its line), or (None, "").
    (Read up to the memory's own end: with the list line after it, reading to the last "]" failed, so such a memory was never
    shortened, 3 Dec 2026.)"""
    if not is_memory(content):
        return None, ""
    try:
        mem, end = _DECODER.raw_decode(content, len(PREFIX))
    except ValueError:
        return None, ""
    if not isinstance(mem, dict) or content[end:end + 1] != "]":
        return None, ""
    return mem, content[end + 1:]


def parse(content):
    """A memory as the panel sent it -> its dict (None when it isn't one)."""
    return _split(content)[0]


def short(content):
    """An older memory shortened to what a later turn can go back to: the question, how it was read, its list (and the list line
    after it, when the panel kept one)."""
    mem, rest = _split(content)
    if mem is None:
        return content
    return text({k: mem.get(k) for k in ("question", "understood", "listed", "listed_ids") if mem.get(k)}) + rest


def bare(content):
    """An older memory at its smallest: the question and how it was read (its list gone), before the turn itself would go."""
    mem, _ = _split(content)
    if mem is None:
        return content
    return text({k: mem.get(k) for k in ("question", "understood") if mem.get(k)})


def without_list(content):
    """A memory as the answer model reads it: everything but the MEPs listed under that answer (whom a question is about is the
    reading's decision, made from the lists; the answer model never read an older answer's list: cut at 1,500 characters)."""
    mem, _ = _split(content)
    if mem is None:
        return content
    return text({k: v for k, v in mem.items() if k not in ("listed", "listed_ids")})


def expand(history, store):
    """The history with each memory's list named again ("listed_ids" -> "listed": the names the models read), before anything
    reads it. An id the data no longer has is left out. Memories sent with names (before 3 Dec 2026) stay as they are."""
    out = []
    for h in history or []:
        mem, rest = _split(h.get("content")) if h.get("role") == "assistant" else (None, "")
        if mem is not None and mem.get("listed_ids"):
            ids = [i for i in str(mem.pop("listed_ids")).split(",") if i in store.by_id]
            mem["listed"] = [store.by_id[i]["name_en"] for i in ids]
            h = {**h, "content": text(mem) + rest}
        out.append(h)
    return out


def fit(history, budget):
    """The history within `budget` characters, the smallest step first and the oldest turns first (never the newest full turns):
    each older memory shortened to its question, reading and list (short); then to its question and reading (bare); only past
    that, for a conversation of very many turns, the oldest turns go, and the first message says how many."""
    out = [dict(h) for h in history or []]
    size = lambda: sum(len(h.get("content") or "") for h in out)   # noqa: E731
    for step in (short, bare):
        for h in out[:-2 * FULL_TURNS]:
            if size() <= budget:
                return out
            if h.get("role") == "assistant" and is_memory(h.get("content")):
                h["content"] = step(h["content"])
    dropped = 0
    while size() > budget and len(out) > 2 * FULL_TURNS:
        out, dropped = out[2:], dropped + 1
    if dropped:
        out[0] = {**out[0], "content": f"(the {dropped} earliest turns of this conversation are not shown here) " + (out[0].get("content") or "")}
    return out
