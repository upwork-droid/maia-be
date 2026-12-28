"""Complex mode's tool votes: how a group voted on a file. Splits the group by position (code, from the votes table) and builds the
vote table for the answer through the shared request runner. Everything about the tool is here (17 Dec 2026, moved from
app/tools.py unchanged): what the planner reads, its settings, its checks, the code that runs it, and what the user sees."""
import re

from ...route.asks import vote_step_conditions
from ..base import Tool
from .groups import BY_WORDS, VOTE_TOP, by_field, by_of, enum, one_of
from .run_request import run_request

DESCRIPTION = ("votes (how a group voted on a file: file, part, and `by` to break the counts down, e.g. \"did the Socialists split?\" = "
               "[ep_group], \"how did each of them vote?\" = [member], one row per MEP with their position)")


def _files(store):
    files = sorted({r["f"] for r in store.q("SELECT DISTINCT split_part(file, ' — ', 1) AS f FROM votes")})
    return one_of(enum(files))


FIELDS = {"file": _files, "part": lambda store: one_of(["final", "amendments"]), "by": by_field}
MAKES = frozenset({".for", ".against", ".abstention", ".did_not_vote"})
VOTED = {"for": "for", "against": "against", "abstention": "abstained", "did_not_vote": "did not vote"}


def accepts(suffix, by):
    """s1.against.top:5: those who voted against in the 5 groups of the step's first `by` with the most against (only with `by`)."""
    return bool(VOTE_TOP.fullmatch(suffix) and by)


def check(s, c):
    problems, where = [], c.where
    if not (s.get("file") and s.get("part")):
        problems.append(f"{where}: a votes step needs its file and part")
    n = s.get("ask")
    if c.asks and isinstance(n, int) and 1 <= n <= len(c.asks) and (c.vote_dates or {}).get(s.get("file")):
        # (a fact from the data: the file's vote dates against the ask's own period. 9 Dec 2026: "voted for tobacco this year"
        # planned on the smoke-free vote of 28 Nov 2024, and the 2026 votes were never asked)
        own = vote_step_conditions(c.asks[n - 1], (c.conds or {}).get(n))   # (only an ask about the votes dates them)
        lo, hi = own.get("date_from"), own.get("date_to")
        outside = lambda d: (hi and d[0] > hi) or (lo and d[1] < lo)   # noqa: E731
        first, last = c.vote_dates[s["file"]]
        if (lo or hi) and outside((first, last)):
            inside = [f for f, d in sorted(c.vote_dates.items()) if not outside(d)]
            problems.append(f"{where}: {s['file']} was voted {first}{'' if first == last else ' to ' + last}, outside ask {n}'s "
                            f"period ({lo or 'the start'} to {hi or 'the end'}): "
                            + (f"the files voted in it are {'; '.join(inside)}" if inside else "no file was voted in it"))
    return problems


def vote_groups(groups, store, base_handle, file, part, period=None):
    """{position: handle} of a group's votes on a file: the final vote (scope.FINAL_VOTE_MARKS) or the amendment votes; only votes
    in the ask's period when it has one (9 Dec 2026: the vote table kept to "this year" and found none, while the groups took the
    2024 votes and the comment search ran on them)."""
    from ...scope import FINAL_VOTE_MARKS
    base = groups.ids(base_handle)
    marks = " OR ".join("file LIKE ?" for _ in FINAL_VOTE_MARKS) or "FALSE"
    where = f"({marks})" if part == "final" else f"NOT ({marks})"
    lo, hi = period or (None, None)
    dated = "".join(f" AND date {op} ?" for op, v in ((">=", lo), ("<=", hi)) if v)
    rows = store.q(f"SELECT DISTINCT member_id::text AS m, position FROM votes WHERE split_part(file, ' — ', 1) = ? AND {where}{dated}",
                   [file] + [f"%{x}%" for x in FINAL_VOTE_MARKS] + [v for v in (lo, hi) if v])
    by = {}
    for r in rows:
        if base is None or r["m"] in set(base):
            by.setdefault(r["position"], []).append(r["m"])
    when = f", {lo or 'the start'} to {hi or 'the end'}" if lo or hi else ""
    return {p.replace(" ", "_"): groups.add(by.get(p, []), f"voted {p} on {file} ({part} vote{when})")
            for p in ("for", "against", "abstention", "did not vote")}


async def run(ctx, k, s, handle):
    n, asks = s.get("ask"), ctx.asks or []
    c = vote_step_conditions(asks[n - 1] if isinstance(n, int) and 1 <= n <= len(asks) else None, ctx.conds.get(n))
    ctx.made[s["id"]] = {"." + p: h for p, h in vote_groups(ctx.groups, ctx.store, handle, s["file"], s["part"],
                                                            (c.get("date_from"), c.get("date_to"))).items()}
    out = {p: ctx.groups.g[h]["size"] for p, h in ctx.made[s["id"]].items()}
    await run_request(ctx, k, {**s, "tool": "table", "code_request": True, "request": (
        f"How they voted on {s['file']}, " + ("the final vote on the whole text" if s["part"] == "final" else "the amendment votes")
        # (a vote table groups by one field, each position within it: "counted by position and by EP group" was read as
        # by position only, and merged with the plain one, 4 Dec 2026)
        + (f", counted by {' and '.join(BY_WORDS[b] for b in by_of(s))} (each position per "
           f"{' and '.join(BY_WORDS[b] for b in by_of(s))})" if by_of(s) else ", counted by position"))}, handle)
    return out


def step_text(s, label):
    by = by_of(s)
    return f"How {label} voted on {s.get('file')} ({s.get('part')} vote)" + (f", by {' and '.join(BY_WORDS[b] for b in by)}" if by else "")


def result_text(s, out):
    words = {".against": "against", ".for": "for", ".abstention": "abstained", ".did_not_vote": "did not vote"}
    return " · ".join(f"{n:,} {words[k]}" for k, n in out.items() if k in words)


def group_label(s, suffix):
    pos, _, top = suffix.partition(".")
    if pos not in VOTED:
        return None
    n = re.fullmatch(r"top:(\d+)", top)
    many = f" in the {n.group(1)} {BY_WORDS.get((by_of(s) or ['group'])[0], 'group')}s with the most" if n else ""
    return f"the MEPs who voted {VOTED[pos]} on {s.get('file')} ({s.get('part')} vote){many}"


TOOL = Tool(name="votes", description=DESCRIPTION, fields=FIELDS, run=run, makes=MAKES, accepts=accepts, check=check,
            step_text=step_text, result_text=result_text, group_label=group_label)
