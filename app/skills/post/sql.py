"""The post tool sql: one SELECT the planner writes, over ALL of MAIA's data (skills/sql_rows.py, 18 Dec 2026), within the panel's
filters. The planner is told this post's platform and post_id (dive.intro), so a query can stay on the post's comments or reach
any other post or comment ("the same text under her other posts", "his other posts on this topic").

Before (17 Dec): an in-memory SQLite copy of this post's comments only, so a query could never find a comment anywhere else, which
was what the tool was for."""
from ... import scope
from .. import sql_rows
from ..base import Tool

DESCRIPTION = sql_rows.DESCRIPTION
FIELDS = sql_rows.FIELDS


def check(s, c):
    return [f"{c.where}: {x}" for x in sql_rows.problems(s.get("query"), s.get("meaning"))]


async def run(ctx, k, s, _handle=None):
    try:
        got, done = await sql_rows.run_query(ctx.store, s["query"], s.get("meaning"),
                                             scope.merge_filters(getattr(ctx, "user_filters", None) or {}, {}))
    except ValueError as e:
        return {"note": f"the query couldn't run: {e}"}
    ctx.add(k, s, step_text(s), sources_used=["posts", "comments"], **got)
    return {**done, "shown": sql_rows.shown_text(done)}


def step_text(s, label=None):
    return sql_rows.step_text(s, label)


TOOL = Tool(name="sql", description=DESCRIPTION, fields=FIELDS, run=run, check=check, step_text=step_text)
