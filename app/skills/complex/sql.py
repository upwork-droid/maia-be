"""Complex mode's tool sql: one SELECT the planner writes, over all of MAIA's data (skills/sql_rows.py, 18 Dec 2026), within the
step's group of MEPs (ALL: every MEP) and the panel's filters. It serves an ask for the posts or comments themselves (the asks'
capability rows): every one that meets the question's conditions, listed or counted, never a sample."""
from ... import scope
from .. import sql_rows
from ..base import Tool
from ..post.summary import blank


def check(s, c):
    return [f"{c.where}: {x}" for x in sql_rows.problems(s.get("query"), s.get("meaning"))]


async def run(ctx, k, s, handle):
    ids = ctx.groups.ids(handle)
    if ids is not None and not ids:
        return {"note": f"{s['within']} has no members, so there is nothing to search"}
    try:
        got, done = await sql_rows.run_query(ctx.store, s["query"], s.get("meaning"), scope.merge_filters(ctx.user_filters, {}), ids)
    except ValueError as e:
        return {"note": f"the query couldn't run: {e}"}
    n = s.get("ask")
    asks = ctx.asks or []
    own = asks[n - 1]["text"] if isinstance(n, int) and 1 <= n <= len(asks) else None
    res = blank(query_type="rows", shape="rows", sources_used=["posts", "comments"], **got)
    ctx.results.append({"part": {"question": f"{own or 'A query on MAIA’s data'} · {ctx.groups.label(handle)}", "asks": []},
                        "rt": {}, "res": res, "fixed": None, "skipped": False, "ms": done["ms"], "step": k, "tool": "sql"})
    return {"part": len(ctx.results), **done}


def shown(ctx, out):
    return sql_rows.shown_text(out)


def result_text(s, out):
    return sql_rows.shown_text(out) if "rows" in out else "done"


TOOL = Tool(name="sql", description=sql_rows.DESCRIPTION, fields=sql_rows.FIELDS, run=run, check=check,
            step_text=sql_rows.step_text, shown=shown, result_text=result_text)
