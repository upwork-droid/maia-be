"""What the question asks, one ask per thing it wants (router refactor phase 4, 1 Dec 2026).

The AI reads the asks (router.SYSTEM: `asks`); this stage checks them against what MAIA can do (SUPPORTED, the one list of what
exists) and never takes the AI's "answerable" for a capability or a grouping MAIA doesn't have. Long questions with several asks
were read as one search with one kind of answer, and the other asks got nothing ("What was found does not show …", s-long-01,
c-q03): main.prepare now searches each ask in its own part, and the completeness gate says which ask found nothing.
A recorded reading without `asks` (or the fallback route) has none: every later step then behaves as before.
"""
from .reading import Fields

MATERIALS = ("votes", "comments", "own_posts", "own_words", "evidence", "facts")   # what an ask's answer is made of
CAPABILITIES = ("members_table", "votes_table", "topic_counts", "material_search", "member_facts", "write", "rows")   # the schema's words
GROUPINGS = ("ep_group", "member_state", "party", "platform", "member", "gender")                    # the schema's words
# whom an ask is about, against the conversation (group 6, 1 Dec 2026): who the question itself names or describes, the member(s)
# being discussed, the list on screen (whole or some of it), or the rest of a group (not on the list, not the member discussed).
# Readings recorded before it have refers_to_list (none / all / some / rest), mapped here
WHO_FROM = ("question", "conversation", "list_all", "list_some", "rest")
OLD_REFERS = {"none": None, "all": "list_all", "some": "list_some", "rest": "rest"}
# No cap on the number of asks (3 Dec 2026): the first six were kept and the rest dropped before any check, so "which EP group do
# most of them belong to?", the 7th ask of an eight-point brief, was never searched nor said to be missing (c-long-01). Each ask
# is searched in its own part; what time leaves unsearched is said (parts.run)

# What MAIA can do: each capability -> the materials it answers from and the groupings it can split by (None = no grouping;
# a capability whose "group_by" is None is a search, which has no grouping: the reading's is dropped, never refused). The one
# place this is written: a capability or grouping missing here is not answerable, whatever the reading says.
SUPPORTED = {
    "members_table": {"materials": {"facts", "evidence", "comments", "own_posts"},
                      "group_by": {None, "ep_group", "member_state", "party", "gender", "member", "platform"}},
    "votes_table": {"materials": {"votes"}, "group_by": {None, "ep_group", "member_state", "party", "gender", "member"}},
    # (retriever.topic_mentions_table: comments and own posts hold text; votes and the facts table don't)
    "topic_counts": {"materials": {"comments", "own_posts"}, "group_by": {None, "ep_group", "member_state", "party", "platform", "member"}},
    "material_search": {"materials": set(MATERIALS), "group_by": None},
    "member_facts": {"materials": set(MATERIALS), "group_by": None},
    # written from what the other asks found ("one sentence for a newsletter summarising this"): no search of its own (3 Dec 2026:
    # read as a facts search, it took a part). Writing posts, messages or campaigns stays a limit (limits.reading)
    "write": {"materials": set(MATERIALS), "group_by": None},
    # the posts or comments themselves, every one that meets the ask's conditions, listed or counted post by post (18 Dec 2026):
    # a query over all of them (skills/sql_rows.py, through complex mode's sql tool), never the search's sample; ranked by anything
    # counted on each, its comments and how they received it too (23 Dec 2026, post-15)
    "rows": {"materials": {"comments", "own_posts"}, "group_by": None},
}
WORDS = {"members_table": "count or rank members", "votes_table": "count votes", "topic_counts": "count the comments or posts on a topic",
         "material_search": "search", "member_facts": "look up member facts", "write": "write from the findings",
         "rows": "list the posts or comments themselves"}
GROUP_WORDS = {"ep_group": "EP group", "member_state": "member state", "party": "national party", "platform": "platform",
               "member": "member", "gender": "gender"}
MATERIAL_WORDS = {"votes": "votes", "comments": "comments", "own_posts": "own posts", "own_words": "what the MEPs themselves said",
                  "evidence": "tobacco evidence", "facts": "member facts"}

# Which of a question's conditions an ask's material can take (16 Dec 2026). The conditions of a whole question are handed to its
# asks by an AI call (skills/complex/skill.ask_conditions), which can hand any ask any of them; nothing checked them against the ask's own
# material, which the reading already has. The Italy brief: read as "only tobacco evidence" (2 runs in 8), the votes ask got
# "plenary speeches only" (its vote table kept the 4 MEPs who spoke) and the own-posts ask "tobacco evidence only" (no post was
# left), and the answer said the votes "cover only four Italian MEPs" and showed no posts. The second condition put on the wrong
# ask (9 Dec: "this year" on the following ranking), so the rule is here, as data, for every condition that is a kind:
#   KINDS: the kinds of material (router.POINT_TYPES) each material is made of; a material not listed takes any (facts: a count
#          can be of any kind, "who speaks most in plenary"); a vote has none.
#   NO_PLATFORM: materials that are on no platform (a vote, the public record). STANCE: materials a comment stance can narrow.
# A period applies to every material (votes, posts, comments and evidence are all dated): it stays the call's. A votes step that
# serves an ask about other material only picks out who: vote_step_conditions.
KINDS = {"votes": set(), "evidence": {"evidence", "plenary"}, "own_posts": {"own_posts", "posts_about"},
         "comments": {"praised", "criticised", "theme"}, "own_words": {"own_posts", "posts_about", "evidence", "plenary"}}
NO_PLATFORM = {"votes", "evidence"}
STANCE = {"comments", "facts"}


def conditions_for(ask, cond):
    """An ask's conditions without those its material can't take. A kind left with none is removed, not emptied: the ask's steps
    then keep their own reading of their material (an own-posts search still finds posts), as when the question names no kind."""
    material = (ask or {}).get("material")
    if material not in MATERIALS:
        return dict(cond)
    out = dict(cond)
    if "point_type" in out and material in KINDS:
        kept = [k for k in out["point_type"] if k in KINDS[material]]
        if kept:
            out["point_type"] = kept
        else:
            del out["point_type"]
    if material in NO_PLATFORM:
        out.pop("platform", None)
    if material not in STANCE:
        out.pop("sentiment", None)
    return out


def vote_step_conditions(ask, cond):
    """A votes step's conditions, from the ask it serves (23 Dec 2026, c-time-02). An ask about the votes takes its own ("who voted
    for it this year": only this year's votes). An ask about other material uses the vote only to pick out whose material it is:
    "since September, what have commenters said on the pages of MEPs who voted against the recast" dates the comments, not the
    vote of 17 June; with the period on the vote both sides had 0 MEPs and nothing was searched. Its conditions stay on that
    material's own steps. An ask with no known material keeps them, as before."""
    material = (ask or {}).get("material")
    if material in MATERIALS and material != "votes":
        return {}
    return conditions_for({"material": "votes"}, cond or {})


def checked(ask, n, question):
    """One ask from the reading -> the normalised ask, its answerable and why decided by SUPPORTED. n: its place (0 = first)."""
    a = ask if isinstance(ask, dict) else {}
    text = a.get("text") if isinstance(a.get("text"), str) and a["text"].strip() else question
    material = a.get("material") if a.get("material") in MATERIALS else None
    cap = a.get("capability")
    # a list in order (9 Dec 2026), the first where every reader of an ask has it (group_by), the rest in then_by; a reading
    # recorded before has one value
    given = a.get("group_by") if isinstance(a.get("group_by"), list) else [a.get("group_by")]
    given = list(dict.fromkeys(g for g in given if isinstance(g, str) and g))
    group, then_by = (given[0] if given else None), given[1:]
    if cap == "members_table" and material == "votes":
        cap = "votes_table"   # how members voted, counted, is the votes table (shape.votes builds it)
    if cap == "votes_table":
        material = "votes"
    if cap == "topic_counts" and not group:
        # a count with nothing to group by is not a count: "do MEPs with strong ties ever post about tobacco?" came back as a topic
        # count, was then refused ("nothing to count"), and the answer opened "MAIA can't answer" over the right posts (1 Dec
        # 2026). A capability that doesn't fit falls back to the one that does; "can't" is only for an ask nothing serves
        cap = "material_search"
    why = a.get("why") if isinstance(a.get("why"), str) and a["why"].strip() else None
    answerable = a.get("answerable") is not False
    if not answerable:
        why = why or "the data doesn't hold what this asks"
    elif cap not in SUPPORTED:
        answerable, why = False, f"MAIA has no way to answer this ({cap or 'no capability'} is not something it can do)"
    elif material is None or material not in SUPPORTED[cap]["materials"]:
        answerable, why = False, (f"MAIA can't {WORDS[cap]} from {MATERIAL_WORDS.get(material, 'this material')}"
                                  + (": topics are counted in comments and the MEPs' own posts only" if cap == "topic_counts" else ""))
    elif SUPPORTED[cap]["group_by"] is None:
        group, then_by = None, []   # a search has no grouping
    elif group not in SUPPORTED[cap]["group_by"]:
        answerable, why = False, f"MAIA can't {WORDS[cap]} by {GROUP_WORDS.get(group, str(group))}"
    # a later grouping it can't split by: the ask is answered by the others, and the answer says which it couldn't (main.py)
    can = (SUPPORTED.get(cap) or {}).get("group_by") or set()
    cannot_by = [g for g in then_by if g not in can]
    then_by = [g for g in then_by if g not in cannot_by] if answerable else []
    if answerable:
        why = None
    who_from = a.get("who_from") if a.get("who_from") in WHO_FROM else OLD_REFERS.get(a.get("refers_to_list"))
    # the tobacco categories it counts or is about (skills/complex/skill.check: asks that count different categories can't share one merged count)
    cats = sorted({c for c in a.get("categories") or [] if isinstance(c, str) and c.strip()})
    return {"text": text.strip(), "material": material, "capability": cap if cap in CAPABILITIES else None, "group_by": group,
            "then_by": then_by, "cannot_by": cannot_by if answerable else [],
            "categories": cats, "who_from": who_from, "uses_previous": bool(a.get("uses_previous")) and n > 0,
            "about_post": a.get("about_post") is True, "answerable": answerable, "why": why}


def searched(ask):
    """An ask that needs material of its own: answerable, and not written from what the others found."""
    return ask["answerable"] and ask["capability"] != "write"


# ---------------------------------------------------------------- the stage's step (router.STEPS)

def reading(r):
    """The asks, checked (after material.reading: a topic count needs the topic's words). Tells the later stages what the first
    answerable ask is: its material and capability (the material and the kind of answer: material.own_posts, shape.kind,
    shape.votes), a topic count (shape builds its table), and whom the first ask is about (who_from: who decides it)."""
    out = Fields("asks", r.out)
    asks = [checked(a, n, out["standalone_question"] or r.question) for n, a in enumerate(out.get("asks") or [])]
    for a in asks:
        if a["capability"] == "topic_counts" and a["answerable"] and not out.get("topic_keywords"):
            # no topic words to count (a tobacco question carries tobacco as a flag, not as words): the material is searched
            # instead, never refused (the same fallback as above)
            a["capability"], a["group_by"], a["then_by"] = "material_search", None, []
    out["asks"] = asks
    first = next((a for a in asks if searched(a)), None)
    r.ask, r.ask_materials = first, {a["material"] for a in asks if searched(a) and a["material"]}
    r.count_ask = first if first and first["capability"] == "topic_counts" else None
    r.who_from = asks[0]["who_from"] if asks else None
    r.rest = r.who_from == "rest"
    return out
