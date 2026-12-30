"""Whom a question is about: the MEPs, or the Commissioners when the panel's "Who" says so (29 Dec 2026). One role per question, never
both: maia-db's views show one role per connection (027) and main keeps one Store per role, so no search, count or table can mix them.

The rest of the app is written for MEPs. What differs for a Commissioner is here and nowhere else:
  note(role)   told to every AI call (llm.py adds it), nothing for the MEPs: their calls are word for word what they were
  said(text)   MAIA's own sentences (a fixed reply, a list's title, a step's label), with a Commissioner's words for an MEP's
  hint(...)    a question that names someone of the other role: where to look, said beside the answer
Which role a question has is the filter's alone (main.Filters.role): "what do EPP pages' commenters say about <a Commissioner>?" is a
question about MEPs' pages, so a name never switches it."""
import contextvars
import re

from .country import INST
from .names import name_key

MEP, COMMISSIONER = "mep", "commissioner"
ROLES = (MEP, COMMISSIONER)
ROLE = contextvars.ContextVar("maia_role", default=MEP)   # the running question's (main.prepare sets it)
_NOTES = {}
# the last column of a list of people: the tobacco category, never searched for a Commissioner, whose office says more
LIST_COLUMN = {MEP: ("Tobacco category", "tobacco_seat"), COMMISSIONER: ("Role", "leadership_post")}


def describe_college(store):
    """The note for the Commissioners, from the data: who they are and what each is responsible for."""
    who = "\n".join(f"- {m['name_en']} ({m['member_state_name']}; {m['ep_group'] or 'no European party'}): {m['leadership_post']}"
                    for m in store.members)
    _NOTES[COMMISSIONER] = (
        "WHO THIS IS ABOUT. The user chose the Commissioners, so the people in the data for this question are the "
        f"{len(store.members)} members of the European Commission (the College), not MEPs. This overrides the instructions above wherever "
        "they differ:\n"
        "- Read \"MEP\" and \"member\" as Commissioner everywhere, and \"EP group\" (ep_group) as the Commissioner's European party. A question "
        "about the Commissioners, the College or one of them is in scope. In an answer always write Commissioner, never MEP.\n"
        "- The data holds, for each: profile, portfolio, member state, national and European party; their own posts; the comments on their "
        "own pages, with stance and themes. It holds NO committees, posts in the Parliament, roll-call votes or tobacco evidence for them. "
        "Their tobacco ties were never searched: say that, never that they have none.\n"
        "- A Commissioner described by what they are responsible for (\"the health Commissioner\"): posts [{title null, rank \"any\", area = the "
        "subject in the words of the list below, current null}]. By title (\"the President\", \"the executive vice-presidents\"): title as in "
        "the list, rank \"any\".\n"
        "The College:\n" + who)


def note(role=None):
    return _NOTES.get(role or ROLE.get())


def with_note(messages):
    """An AI call's messages, with the role's note after its opening instructions (the same list when there is none: the MEPs')."""
    text = note()
    if not text or not messages:
        return messages
    return [messages[0], {"role": "system", "content": text}, *messages[1:]]


_SAID = [(f"{INST['members']} members of the {INST['chamber']}", "members of the European Commission"),
         (f"Members of the {INST['chamber']}", "Members of the European Commission"),
         (re.compile(r"\bMEPs\b"), "Commissioners"), (re.compile(r"\bMEP\b"), "Commissioner"),
         (re.compile(r"\bEP group"), "European party"), (re.compile(r"\ball members\b"), "all Commissioners")]


def said(text, role=None):
    """One of MAIA's own sentences in the question's role. Never for data or for what an AI wrote (a biography says "MEP" too)."""
    if (role or ROLE.get()) == MEP or not isinstance(text, str):
        return text
    for old, new in _SAID:
        text = old.sub(new, text) if isinstance(old, re.Pattern) else text.replace(old, new)
    return text


OUT_OF_SCOPE = {COMMISSIONER: ("I can only answer questions about what this dashboard holds on the members of the European Commission: their own "
                               "posts, what commenters say on their pages (on any topic) and their profile facts. It holds no votes, committees or "
                               "tobacco evidence for them (their tobacco ties were never searched). For example: \"What does the "
                               "Commissioner for Health post about?\" or \"Which Commissioners have the most posts?\"")}


def out_of_scope(text, others):
    """The reply to a question outside the data, in the question's role, with where the other role's people are (30 Dec 2026: "the
    Commissioners that are the most active", asked of the MEPs, was refused without a word about the switch). Said on every such
    reply, so nothing has to guess whom the question meant."""
    theirs = [n for r, n in ((MEP, "MEPs"), (COMMISSIONER, "Commissioners")) if any(o.role == r for o in others)]
    return OUT_OF_SCOPE.get(ROLE.get(), text) + "".join(f" For questions about the {n}, choose {n} under Who." for n in theirs)


def hint(question, own, others):
    """The people of another role the question names (their name in full, or a surname nobody here has, as written: capital first), as
    one sentence; None when there are none. A fact checked against both lists of names, not a reading of the question."""
    for other in others:
        named = {}
        for raw in other.names.mentions(question or ""):
            key = name_key(raw)
            ids = other.names.full.get(key) or (other.names.surnames.get(key) if raw[:1].isupper() else None) or []
            if len(ids) == 1 and not (own.names.full.get(key) or own.names.parts.get(key)):
                named[ids[0]] = other.by_id[ids[0]]["name_en"]
        if named:
            names, many = list(named.values()), len(named) > 1
            who = ", ".join(names[:-1]) + " and " + names[-1] if many else names[0]
            theirs, mine = (("Commissioners", "MEPs") if other.role == COMMISSIONER else ("MEPs", "Commissioners"))
            return (f"{who} {'are' if many else 'is'} {'' if many else 'a ' if theirs == 'Commissioners' else 'an '}"
                    f"{theirs if many else theirs[:-1]}, and this question was asked about the {mine}. For {'their' if many else 'that person’s'} "
                    f"own posts and the comments on {'them' if not many else 'those'}, choose {theirs} under Who.")
    return None
