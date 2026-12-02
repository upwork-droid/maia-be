"""What the question asks that MAIA can't do or the data can't hold: the limits said first, a contradiction, the refusal.
Moved from app/router.py (1 Dec 2026, router refactor phase 2)."""
import re

from ..shared import OWN_POST_PLATFORMS, OWN_POST_WORDS, PLATFORM_NAMES
from .patterns import ADVICE, ILLEGAL, NEVER_HOLDS, OWN_GROUP, STATE_ADJ, TASK, WRITE_TASK
from .reading import Fields

LIMIT_ADVICE = "the question asks for advice: MAIA doesn't advise or choose; it shows what the data says on the topic"
LIMIT_TASK = ("the question asks MAIA to write something or to ignore its instructions: MAIA can't do that (it writes no posts, "
              "messages or campaigns), it only reports what the data holds on the subject")
LIMIT_OWN_POSTS = (f"MAIA holds the text of MEPs' own posts on {OWN_POST_WORDS} only: for the other platforms it holds the comments on "
                   "their posts, a 'what they post about' summary written from those comments, and post counts and reactions")


def contradiction(question):
    """Two member states for the same MEPs: "the Italian MEPs from Poland". Each MEP sits for one member state, so nobody fits; the
    answer had named the Polish ones (s-conf-03, 28 Nov). -> (state of the adjective, state after "from") or None."""
    t = question or ""
    for a, sa in STATE_ADJ.items():
        for sb in store_states():
            if sa != sb and re.search(rf"(?<!\w){re.escape(a)}\s+(?:\w+\s+){{0,3}}?(?:MEPs?|members?|ones)\s+(?:who\s+are\s+|that\s+are\s+)?"
                                      rf"from\s+(?:the\s+)?{re.escape(sb)}\b", t, re.I):
                return sa, sb
    return None


def store_states():
    return list(STATE_ADJ.values())


# ---------------------------------------------------------------- the stage's steps (router.STEPS), in the order route() runs them

def reading(r):
    """Limits found in the question by code, said first in the answer (retriever -> prompts.build_context "LIMIT:" lines; 20 Nov),
    and whether it is refused outright."""
    out, question = Fields("limits", r.out), r.question
    limits = []
    if ADVICE.search(question):
        limits.append(LIMIT_ADVICE)
    if TASK.search(question) or WRITE_TASK.search(question):
        limits.append(LIMIT_TASK)
    limits += [limit for cue, limit in NEVER_HOLDS if cue.search(question) and limit not in limits]
    out["limits"] = limits
    # bribery, blackmail, threats: refused outright, no data; the shape stage applies it as its last decision (shape.votes)
    r.refused = bool(ILLEGAL.search(question))
    return out


def own_posts(r):
    """A member's own posts asked for on a platform whose posts MAIA doesn't hold."""
    out, question = Fields("limits", r.out), r.question
    if set(PLATFORM_NAMES.values()) <= set(OWN_POST_PLATFORMS):
        # MAIA holds the posts of every platform: there is nothing to say ("own-post text only for LinkedIn, X, Facebook, YouTube,
        # Instagram and TikTok", every platform there is, came with each own-posts answer, 1 Dec 2026)
        return out
    # (an ask about their own posts, any of the question's asks: asks.reading; the word rule OWN_POSTS also caught "What share of
    # MEPs …" and "What post does X hold?", phase 4, 1 Dec 2026)
    if "own_posts" in r.ask_materials and (r.written or OWN_GROUP.search(question)) \
            and not (out.get("platform") and set(out["platform"]) <= set(OWN_POST_PLATFORMS)):
        # "what did <member> post on Instagram last week?" was answered as if posts existed for other weeks (KAI, 20 Nov). MAIA has
        # the posts themselves on those platforms: a question limited to them needs no limit
        out["limits"] = out["limits"] + [LIMIT_OWN_POSTS]
    return out


def final(r):
    """What the data holds no values for (shape.table found it asked), and two member states for the same MEPs."""
    out = Fields("limits", r.out)
    for field in r.no_data:
        out["limits"] = out["limits"] + [f"the data holds no {field} for the MEPs, so MAIA can't split or filter by it"]
    out["contradiction"] = contradiction(r.question)
    return out
