"""The answer step: one chat call over the numbered context, streamed token by token."""
import re
import unicodedata

from . import memory, config, llm, prompts, roles
from .shared import OWN_POST_WORDS, POST_MARK as POST_LINK, without_sources_line
from .scope import describe_filters  # noqa: F401
from .country import INST
from .route.who import NO_COMMITTEES
from .store import name_parts


def STORE_BY_ID():
    """The members by id (the running store), for the replies that name a list's members."""
    from .main import STATE   # imported here: main imports this module
    store = STATE.get("commissioners") if roles.ROLE.get() == roles.COMMISSIONER else STATE.get("store")
    return store.by_id if store else {}


def fixed_reply(route, res):
    """Answers that need no LLM call (out of scope, no matching members, unclear name). None = call the LLM."""
    if route.get("population_error"):
        return route["population_error"]
    if route.get("contradiction"):
        a, b = route["contradiction"]
        adj = {v: k for k, v in (INST.get("member_state_adjectives") or {}).items()}
        return (f"No MEP is both {adj.get(a, a)} and from {b}: each MEP sits for one member state. Did you mean the {adj.get(a, a)} MEPs, "
                f"the MEPs from {b}, or both groups side by side?")
    conf = route.get("confirm")
    if conf and (conf["kind"] == "focus" or route.get("member_ids")):
        return conf["question"]
    if res.get("bad_date"):
        return f"I couldn't read the period \"{res['bad_date']}\", so I haven't answered for all dates instead. Please give it as a year, a month or a date, such as 2024 or 2024-03."
    if res.get("table_refused"):
        words = {"sentiment": "a stance", "platform": "a platform", "date": "a period", "tobacco_side": "a tobacco side", "strength": "an evidence strength",
                 "evidence_types": "an evidence type", "point_type": "a kind of card point"}
        names = [words.get(k, k) for k in res["table_refused"]]
        return (f"I can't give this number limited to {' and '.join(names)}: the data behind it isn't recorded that way, and a total ignoring your "
                "filter would look filtered. Ask again without that limit to get the number for everyone, or ask about the comments or evidence themselves.")
    if res.get("scope_error"):
        return ("I couldn't safely apply every selected filter to the result table, so I have not returned an answer. "
                "Please retry; if it happens again, report the question with ‘Missed something?’.")
    if res.get("not_checked"):
        return ("The check of which comments really are about this topic didn't finish in time, so I can't say what the data holds on it. "
                "This does not mean there is nothing: please ask again in a moment.")
    if res.get("list_missing"):
        return "I can't tell which members you mean: there is no list above to refer to. Name them, or choose them with a filter."
    if route.get("ambiguous") and not route.get("member_ids"):
        parts = []
        for name, cands in route["ambiguous"].items():
            if cands:
                parts.append(f"\"{name}\" could be: " + "; ".join(cands) + ".")
            elif name == f"[{NO_COMMITTEES}]":
                parts.append("The data holds no committee memberships for any MEP, so I can't say who sits on a committee.")
            elif name.startswith("["):
                parts.append(f"No member in the data matches {name[1:-1]}.")
            else:
                parts.append(f"I couldn't find a member called \"{name}\" among the {INST['members']} members of the {INST['chamber']}.")
        if any(route["ambiguous"].values()):
            return "Which member do you mean? " + " ".join(parts) + " If it's none of these, that person isn't among the members in the data."
        return " ".join(parts)
    if res["query_type"] == "out_of_scope":
        return prompts.OUT_OF_SCOPE
    if res["no_members"]:
        start = res.get("no_members_from") or {}
        ids = [i for i in start.get("members") or [] if i in STORE_BY_ID()]
        attr_of = lambda f: {"member_state": "member_state_name"}.get(f, f)   # noqa: E731
        wanted_of = lambda f: (res.get("filters_used") or {}).get(f) or []   # noqa: E731
        # the condition that empties the list: the first that NONE of its members meets ("None of the 7 is from France / Italy"
        # was said of 7 French and Italian MEPs; the tobacco category had emptied it, 30 Nov)
        emptier = [f for f in start.get("fields") or [] if not any(STORE_BY_ID()[i].get(attr_of(f)) in wanted_of(f) for i in ids)]
        if len(ids) > 1 and emptier:
            field = emptier[0]
            attr = attr_of(field)
            counts = {}
            for i in ids:
                v = STORE_BY_ID()[i].get(attr) or "unknown"
                counts[v] = counts.get(v, 0) + 1
            breakdown = ", ".join(f"{k} ({v})" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
            wanted = (res.get("filters_used") or {}).get(field) or []
            words = {"party": "is in", "ep_group": "is in the", "member_state": "is from", "tobacco_seat": "is in the tobacco group"}[field]
            return prompts.NO_MEMBERS_IN_LIST.format(n=len(ids), listed="on that list" if len(ids) > 10 else "(" + ", ".join(STORE_BY_ID()[i]["name_en"] for i in ids) + ")",
                                                     field_words=f"{words} {' / '.join(wanted)}", breakdown=breakdown)
        return prompts.NO_MEMBERS.format(who=describe_filters(res["filters_used"]))
    if not (res["passages"] or res["comments"] or res["members"] or res["table"]):
        if route.get("own_words"):   # what members themselves say: their tobacco records hold nothing on it (19 Nov)
            return ("Members' own words in this data are their tobacco records (plenary speeches, meetings, news, statements) and their "
                    f"own posts on {OWN_POST_WORDS}, and none of them is about this. You can ask what commenters say about it instead.")
        matched = res.get("matched") or []
        if matched:
            names = ", ".join(m["name_en"] for m in matched[:10]) + (" …" if len(matched) > 10 else "")
            parties = (res.get("filters_used") or {}).get("party") or []
            if parties and not route.get("member_ids"):   # a party, not named members: say so, names only when few
                names = f"the {len(matched)} {' / '.join(parties)} members" + (f" ({names})" if len(matched) <= 5 else "")
            no_comments = [m for m in matched if not m["has_comments"]]
            if len(no_comments) == len(matched) and {"comment_cards", "comments"} & set(res["sources_used"]):
                other = ["Member cards"] if not {"tobacco", "facts"} & set(res["sources_used"]) else []
                return (f"This covers {names}. Their social-media comments were not analysed (the comment analysis covers {INST['analysed_members']} of "
                        f"the {INST['members']} members), so there is nothing on what commenters say about this. "
                        + (f"Choose \"Member cards\" or \"All\" under \"Search in\" for what the data does hold "
                           f"on them." if other else "You can still ask about their tobacco evidence, plenary speeches or profile."))
            if res.get("overview"):
                return f"Nothing in the comments or comment cards on the posts of {names} is about this topic."
            return f"This is about {names}, but nothing in the selected sources matches the question. Try more sources or fewer filters."
        return ("I found nothing in the selected sources for this question. Try \"All\" under \"Search in\", "
                "or removing a filter.")
    return None


def messages(question, history, route, res, context):
    system = prompts.SYSTEM
    ti = prompts.TYPE_INSTRUCTIONS.get(res.get("shape") or ("topic_overview" if res.get("overview") else res["query_type"]))
    if ti:
        system += "\n\nAnswer shape: " + ti
    if res["missing_sources"]:
        miss = res["missing_sources"][0]
        system += "\n\n" + prompts.LIMITED.format(used=", ".join(prompts.SOURCE_LABELS.get(s, s) for s in res["sources_used"]),
                                                  missing=miss, missing_label=prompts.SOURCE_LABELS.get(miss, miss))
    if route.get("ambiguous"):
        system += "\n\nSome names were ambiguous: " + "; ".join(f"{k} -> {v}" for k, v in route["ambiguous"].items())
    msgs = [{"role": "system", "content": system}]
    last = max((i for i, h in enumerate(history) if h["role"] == "assistant"), default=-1)

    recent = len(history) - 2 * memory.FULL_TURNS

    def read(i, h):
        # the latest answer whole (the panel sends up to 8,000 characters: at 4,000 a long brief's last sections were lost to a
        # follow-up, 3 Dec 2026; cut at 1,500 the model lost the second half, 18 Nov), older ones shorter; a recent question whole
        # (up to 4,000 characters), an older one's start (its memory repeats it); the ids line under an answer is for the code
        # (shared.py). An older turn the panel sent as its compact memory (app/memory.py) goes in without its list
        c = POST_LINK.sub("", without_sources_line(h["content"]))   # an earlier answer's [post n] marks point at its own sources
        if memory.is_memory(c):
            return memory.without_list(c)
        if h["role"] == "user":
            return c if i >= recent else c[:300]
        return c[:8000 if i == last else 1500]

    # every turn, fitted to the budget as read here (measured on the whole texts before the cut, four long answers alone passed
    # it and every older memory was dropped, 3 Dec 2026)
    msgs += memory.fit([{"role": h["role"], "content": read(i, h)} for i, h in enumerate(history)], memory.ANSWER_CHARS)
    q = route.get("standalone_question") or question
    msgs.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}" + (f"\n(Standalone: {q})" if q != question else "")})
    return msgs


async def stream(store, msgs, info=None):
    """Yields text deltas (OpenAI, see llm.py); info gets the model's finish_reason."""
    async for d in llm.stream_text(msgs, info):
        yield d


def cut_reason(info, text):
    """Why an answer stopped before its end, in words for the reader. None = it finished."""
    if not (text or "").strip():
        return "The AI model returned no text for this question (the answer's length limit was probably used up). Please retry, or ask for less at once."
    if (info or {}).get("finish_reason") == "length":
        return "This answer is cut off: it reached the length limit for one answer. Retry, or ask for a part of it at a time."
    return None


def named_first(text, rows):
    """The sources table, the MEPs the answer names first (30 Nov): each row gets named true / false, and the named ones lead, each
    group in its own order. The panel shows the named ones as the table and the rest under "Also read, not cited"; the "[Listed
    under this answer …]" line of the next turn follows the same order, so "the first two" are the first two shown. The answers
    cite no source numbers, so naming is the measure: the full name, or the surname when no other row has it. Unchanged: a
    ranking (its order is the answer), and a table whose rows are all or none named (nothing to split)."""
    if not rows or not text or any(r.get("rank") for r in rows):
        return rows
    # accents and apostrophes left out on both sides: the data writes "<NAME>A'" where an answer writes "<Name>à"
    fold = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c) and c not in "'’`")  # noqa: E731
    # (a possessive is cut off first: folded with it, "Erika MUSTERFRAU’s posts" read "musterfraus" and six MEPs the answer named were
    # listed as "not cited", 2 Dec 2026; apostrophes inside a name, "PEDULLA'", "D'AMATO", are still dropped by fold)
    low = fold(re.sub(r"['’`]s\b", " ", text))
    surname = {r["member_id"]: fold(name_parts(r["member"])[1]) for r in rows}
    shared = {s for s in surname.values() if list(surname.values()).count(s) > 1}
    said = lambda w: bool(w) and re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) is not None   # noqa: E731
    out = [{**r, "named": said(fold(r["member"])) or (surname[r["member_id"]] not in shared and said(surname[r["member_id"]]))} for r in rows]
    if all(r["named"] for r in out) or not any(r["named"] for r in out):
        return rows
    return [r for r in out if r["named"]] + [r for r in out if not r["named"]]


_MD_LINK = re.compile(r"\[([^\[\]\n]*)\]\(\s*((?:https?://|www\.)[^)\s]*)\s*\)")
_URL = re.compile(r"<?(?:https?://|www\.)[^\s<>()\[\]]*[^\s<>()\[\].,;:!?\"'’”]>?")


def post_url(s):
    """The link to a source's post, from the data (a source may hold 'a | b': the first)."""
    u = str(s.get("post_url") or "").split(" | ")[0].strip()
    return u if u.startswith(("https://", "http://")) else ""


def check_links(text, sources):
    """Links in an answer come from the data, never from the model (18 Dec 2026: it copied the t.co short links inside post texts
    as "[Open post](https://t.co/…)": they lead elsewhere, and the panel showed them as text). The model marks a post it names with
    [post n]; the mark stays only when source n has a post link (the panel shows it as "Open post ↗" to that link). A Markdown link
    to a source's own post link becomes that source's mark; any other web address is removed, with a Markdown link's words."""
    linked = {str(s["n"]): post_url(s) for s in sources if post_url(s)}
    by_url = {}
    for n, u in linked.items():
        by_url.setdefault(u.rstrip("/"), n)

    def md(m):
        n = by_url.get(m.group(2).rstrip("/"))
        return f"[post {n}]" if n else ""

    out = _MD_LINK.sub(md, text or "")
    out = _URL.sub("", out)
    out = POST_LINK.sub(lambda m: f"[post {m.group(1)}]" if m.group(1) in linked else "", out)
    out = re.sub(r"(\[post [\d.]+\])(\s*\1)+", r"\1", out)   # the same post twice in a row: once
    if out != (text or ""):
        out = re.sub(r"[ \t]+([.,;:!?)])", r"\1", re.sub(r"(?<=\S)[ \t]{2,}", " ", out))
        out = re.sub(r"[ \t]+\n", "\n", out)
    return out


def check_citations(text, sources):
    """Remove citations that don't exist; return (text, the ones used, in order)."""
    valid = {str(s["n"]) for s in sources}
    used = []

    def fix(m):
        keep = [x.strip() for x in m.group(1).split(",") if x.strip() in valid]
        used.extend(k for k in keep if k not in used)
        return f"[{', '.join(keep)}]" if keep else ""

    return re.sub(r"\[((?:M?\d+|T)(?:\s*,\s*(?:M?\d+|T))*)\]", fix, text), used
