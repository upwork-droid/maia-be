"""Complex mode's tool table: a count, ranking, average or list of a group (or its votes, evidence or topic counts), as one table.
The request in plain words is read by the router and run through the ordinary search (run_request.py); the table's rows are handed
on to later steps. Everything about the tool is here (17 Dec 2026, moved from app/tools.py unchanged): what the planner reads, its
settings, its checks, the code that runs it, and what the user sees."""
import re

from ..base import Tool
from .groups import BY_WORDS, by_field, by_of, text_field
from .run_request import run_request

DESCRIPTION = "table (a count, ranking, average or list: `request` in plain words, and `by` for how it is broken down)"
FIELDS = {"by": by_field, "request": text_field}
MAKES = frozenset({".listed", ".top"})


def accepts(suffix, by):
    """s2.top:5: the MEPs of the table's first five rows together ("those five member states")."""
    return bool(re.fullmatch(r"top:([1-9]\d?|100)", suffix))


def check(s, c):
    return [f"{c.where}: a table step needs its request"] if not (s.get("request") or "").strip() else []


async def run(ctx, k, s, handle):
    return await run_request(ctx, k, s, handle)


def shown(ctx, out):
    tb = (ctx.results[out["part"] - 1]["res"] or {}).get("table") if out.get("part") else None
    return f"a table of {len(tb.get('rows') or []):,} rows" if tb else "no table"


def step_text(s, label):
    req, by = (s.get("request") or "").strip().rstrip("."), by_of(s)
    return f"{req}" + (f", by {' and '.join(BY_WORDS[b] for b in by)}" if by else "") + f" · {label}"


TOOL = Tool(name="table", description=DESCRIPTION, fields=FIELDS, run=run, makes=MAKES, accepts=accepts, check=check,
            step_text=step_text, shown=shown)
