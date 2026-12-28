"""What complex mode's four tools share (moved from app/tools.py unchanged, 17 Dec 2026): the groups of MEPs a step hands on to
later steps, the profile fields a group is built from, and the breakdowns a votes or table step can count by."""
import re

from ... import router

PROFILE = {"member_state": "member_state_name", "ep_group": "ep_group", "party": "party", "gender": "gender", "tobacco_category": "tobacco_seat"}
WHO_FIELDS = ("member_state", "member_state_except", "ep_group", "ep_group_except", "party", "party_except", "gender",
              "tobacco_category", "tobacco_category_except", "committee")
WHO = WHO_FIELDS + ("tobacco_searched", "with_tobacco_evidence")   # every condition on who: only find_members applies them
POSITIONS = ("for", "against", "abstention", "did_not_vote")
VOTE_TOP = re.compile(r"(for|against|abstention|did_not_vote)\.top:([1-9]\d?|100)")   # s1.against.top:5 (a votes step with `by`)
# how a votes or table step's counts are broken down: an ordered list (7 Dec 2026), in the plan as data, set on the step's table when
# it is read (bind_by) and compared with the asks' groupings by check(); the table key where it differs (tobacco_category).
# The breakdowns are the reading's own (router.GROUP_BY), never a second list: kept by hand, the planner's list twice lacked one the
# reading used (tobacco_category, 7 Dec; member, 9 Dec 2026: "how each voted" was read as votes per member, the planner could only
# count by position, and check() skipped the grouping its list didn't hold: the answer said the positions were "unavailable")
TABLE_KEY = {"tobacco_category": "tobacco_seat"}
PLAN_KEY = {v: k for k, v in TABLE_KEY.items()}
_BY_LABEL = {"ep_group": "EP group", "member_state": "member state", "party": "national party", "tobacco_seat": "tobacco category",
             "sentiment": "comment stance", "member": "MEP", "evidence_type": "kind of evidence", "file": "vote file"}
BY_WORDS = {PLAN_KEY.get(g, g): _BY_LABEL.get(g, g.replace("_", " ")) for g in router.GROUP_BY}


def by_of(s):
    """A step's groupings, in order (an old single value reads as one)."""
    b = s.get("by")
    return [x for x in dict.fromkeys(b if isinstance(b, list) else [b]) if x in BY_WORDS]


class ToolError(ValueError):
    pass


class Groups:
    """The groups of one question: handle -> {ids (None = every MEP), what, size}."""

    def __init__(self, store):
        self.store, self.g, self.n = store, {"ALL": {"ids": None, "what": "every MEP", "size": len(store.members)}}, 0

    def add(self, ids, what, handle=None):
        ids = list(dict.fromkeys(i for i in ids if i in self.store.by_id))
        if handle is None:
            self.n += 1
            handle = f"G{self.n}"
        self.g[handle] = {"ids": ids, "what": what, "size": len(ids)}
        return handle

    def ids(self, handle):
        if handle not in self.g:
            raise ToolError(f"unknown group {handle!r}")
        return self.g[handle]["ids"]

    def label(self, handle):
        return f"{self.g[handle]['what']} ({self.g[handle]['size']} MEPs)"


# the JSON schema pieces the tools' settings are made of
def enum(values):
    # (names with quotes in them, two Latvian parties, are refused by strict schemas: sent as router.wire writes them, read back by
    # router.unwire, as the router's own schema does)
    return sorted({router.wire(v) for v in values or []})


def arr(values=None):
    return {"type": "array", "items": {"type": "string", **({"enum": enum(values)} if values else {})}}


def one_of(values):
    return {"anyOf": [{"type": "string", "enum": list(values)}, {"type": "null"}]}


# `by` is a setting of both votes and table: one schema, here
def by_field(store):
    return {"type": "array", "items": {"type": "string", "enum": list(BY_WORDS)}}


def text_field(store):
    return {"anyOf": [{"type": "string"}, {"type": "null"}]}
