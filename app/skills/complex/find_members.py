"""Complex mode's tool find_members: the MEPs who fit conditions on WHO they are, inside a group. Code only, no AI call. Everything
about the tool is here (17 Dec 2026, moved from app/tools.py unchanged): what the planner reads, its settings, its checks, the code
that runs it, and what the user sees."""
from ..base import Tool
from .groups import PROFILE, WHO, WHO_FIELDS, arr

DESCRIPTION = ("find_members (any condition on WHO the MEPs are: member state, EP group, national party, gender, tobacco category, "
               "committee, has tobacco evidence, and what to leave out with the _except lists)")


def _flag(store):
    return {"anyOf": [{"type": "boolean"}, {"type": "null"}]}


# its settings, in the order the planner's schema has them; the allowed values come from the data
FIELDS = {}
for _field, _key in (("member_state", "member_state"), ("ep_group", "ep_group"), ("party", "party"), ("gender", "gender"),
                     ("tobacco_category", "tobacco_seat")):
    FIELDS[_field] = (lambda key: lambda store: arr(store.enums.get(key)))(_key)
    if _field != "gender":
        FIELDS[_field + "_except"] = (lambda key: lambda store: arr(store.enums.get(key)))(_key)
FIELDS["committee"] = lambda store: arr(sorted(store.committee_codes))
FIELDS["tobacco_searched"] = _flag
FIELDS["with_tobacco_evidence"] = _flag


def no_condition(s):
    return s.get("tool") == "find_members" and not any(s.get(f) not in (None, [], "") for f in WHO)


def check(s, c):
    """This step's own problems, in words for the planner. c: the check's context (start, has_group, allow_all, left_out,
    categories)."""
    problems, where = [], c.where
    for field, gone in (c.left_out or {}).items():
        kept = [v for v in s.get(field) or [] if v in gone]
        if kept:
            # (the question's first reading leaves them out, this step keeps them in: two readings of one question that disagree,
            # 4 Dec 2026: "apart from the German delegation" planned as member_state Germany)
            problems.append(f"{where}: keeps {', '.join(kept)} in, but the question leaves {'them' if len(kept) > 1 else 'it'} out: "
                            f"put {', '.join(kept)} in {field}_except")
    # (only when the question is about a group or named members: for a question about everyone, "find everyone" is harmless,
    # and refusing it dropped the vote steps behind it, c-p01, 4 Dec 2026)
    if (c.has_group or c.start) and not any(s.get(f) not in (None, [], "") for f in WHO):
        # (4 Dec 2026: "Isabella Tovaglieri is …" planned as find_members with no condition, every MEP, while NAMED held her)
        problems.append(f"{where}: a find_members step with no condition is just the group it works within"
                        + (f"; the question's named members are {', '.join(h for h in c.start if h == 'NAMED')}" if "NAMED" in c.start else "")
                        + ": work within that group directly")
    extra = sorted(set(s.get("tobacco_category") or []) - set(c.categories)) if c.categories else []
    if extra and not c.allow_all:
        # (the first reading named its tobacco categories; this step adds others: "industry ties" planned with "met only" too)
        problems.append(f"{where}: adds the tobacco categories {', '.join(extra)}, which the question doesn't name (it reads as "
                        f"{', '.join(sorted(c.categories))}); keep them only if the question really means them")
    return problems


def find_members(groups, store, base_handle, a, what_prefix=""):
    base = groups.ids(base_handle)
    pool = store.members if base is None else [store.by_id[i] for i in base]
    out = []
    for m in pool:
        ok = True
        for field, col in PROFILE.items():
            if a.get(field) and m.get(col) not in a[field]:
                ok = False
            if a.get(field + "_except") and m.get(col) in a[field + "_except"]:
                ok = False
        if ok:
            out.append(m["member_id"])
    if a.get("tobacco_searched") is not None:
        # from the members table: the in-memory member records don't carry it, so "searched for tobacco ties" matched nobody
        # (8 Dec 2026: c-long-01's "how many were searched" found 0 of the 373)
        searched = {r["member_id"] for r in store.q("SELECT member_id::text AS member_id FROM members WHERE tobacco_searched")}
        out = [i for i in out if (i in searched) == a["tobacco_searched"]]
    if a.get("with_tobacco_evidence") is not None:
        has = {r["member_id"] for r in store.q("SELECT member_id::text AS member_id FROM members WHERE tobacco_evidence_items > 0")}
        out = [i for i in out if (i in has) == a["with_tobacco_evidence"]]
    if a.get("committee"):
        on = {r["member_id"] for r in store.q("SELECT DISTINCT member_id FROM committees WHERE upper(code) IN ("
                                               + ",".join("?" * len(a["committee"])) + ")", [c.upper() for c in a["committee"]])}
        out = [i for i in out if i in on]
    said = {k: a[k] for k in WHO if a.get(k) not in (None, [], "")}
    what = "; ".join(f"{k.replace('_', ' ')}: {', '.join(v) if isinstance(v, list) else v}" for k, v in said.items()) or "no condition"
    if base_handle != "ALL":
        what = f"{groups.g[base_handle]['what']}; {what}"
    return groups.add(out, what_prefix + what)


async def run(ctx, k, s, handle):
    ctx.made[s["id"]] = {"": find_members(ctx.groups, ctx.store, handle, s)}
    return {"group": ctx.made[s["id"]][""], "size": ctx.groups.g[ctx.made[s["id"]][""]]["size"]}


def _said(s):
    return {f: s[f] for f in WHO if s.get(f) not in (None, [], "")}


def step_text(s, label):
    return "Finding the MEPs: " + "; ".join(f"{k.replace('_', ' ')}: {', '.join(v) if isinstance(v, list) else v}"
                                            for k, v in _said(s).items()) + f" (within {label})"


def result_text(s, out):
    return f"{out.get('size', 0):,} MEPs"


def group_label(s, suffix):
    return "the MEPs found with " + ("; ".join(f"{f.replace('_', ' ')}: {', '.join(v) if isinstance(v, list) else v}"
                                               for f, v in _said(s).items()) or "no condition")


TOOL = Tool(name="find_members", description=DESCRIPTION, fields=FIELDS, run=run, makes=frozenset({""}), check=check,
            step_text=step_text, result_text=result_text, group_label=group_label)

assert set(WHO_FIELDS) <= set(FIELDS)
