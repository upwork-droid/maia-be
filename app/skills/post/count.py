"""The post tool count: how many of the post's comments, split by theme, reception or day, with their likes (17 Dec 2026). Every row
is returned. A count by theme makes ".top": its first row's theme (".top:3", the first three), for a later step's theme. Everything
about the tool is here."""
from ..base import Tool
from . import rows

BY = {"theme": ("theme", "theme_key"), "reception": ("sentiment", None), "day": ("comment_date", None)}
RECEPTION_WORD = {v: k for k, v in rows.RECEPTION.items()}

DESCRIPTION = ("count (how many of the post's comments, split `by` theme, reception or day (two give a cross table), with their "
               "likes; `sort` by count or likes; the same filters as comments. Use it for how many, what share, which most)")

FIELDS = {"by": lambda store: {"type": "array", "items": {"type": "string", "enum": list(BY)}},
          **{k: (lambda store, v=v: v) for k, v in rows.FILTERS.items()},
          "sort": lambda store: {"type": "string", "enum": ["count", "likes"]}}


def accepts(suffix, by):
    return suffix.startswith("top") and "theme" in (by or [])


def check(s, c):
    by = s.get("by") or []
    if len(by) > 2:
        return [f"{c.where}: count splits by at most two things"]
    return []


async def run(ctx, k, s, _handle=None):
    w, params, _, _ = await rows.where(s, ctx)
    by = list(dict.fromkeys(s.get("by") or []))
    cols = [BY[b][0] for b in by]
    keys = [BY[b][1] for b in by if BY[b][1]]
    group = cols + keys
    sel = ", ".join(f"{c} AS \"{c}\"" for c in group)
    order = "likes DESC, n DESC" if s.get("sort") == "likes" else "n DESC, likes DESC"
    if "day" in by and len(by) == 1:
        order = "comment_date"
    sql = (f"SELECT {sel + ', ' if sel else ''}count(*) AS n, coalesce(sum(likes), 0) AS likes FROM comments_search WHERE {w}"
           + (f" GROUP BY {', '.join(group)}" if group else "") + f" ORDER BY {order}")
    got = ctx.store.q(sql, params)
    total = sum(r["n"] for r in got)
    out = []
    for r in got:
        row = {}
        for b in by:
            v = r[BY[b][0]]
            row[b] = RECEPTION_WORD.get(v, v) if b == "reception" else (v if v is not None else "(no theme)")
        row.update({"comments": r["n"], "% of these": round(100 * r["n"] / total, 1) if total else 0.0, "likes": r["likes"]})
        out.append(row)
    if "theme" in by:   # what ".top" hands on: the themes in row order
        ctx.made[s["id"]] = list(dict.fromkeys(r["theme_key"] for r in got if r.get("theme_key")))
    totals = {"comments": total}
    if "reception" in by:   # every reception asked about, with none counted as 0: a reception with no comments has no row
        for word in s.get("reception") or list(rows.RECEPTION):
            totals[f"{word} comments"] = sum(r["comments"] for r in out if r.get("reception") == word)
    table = {"description": f"{step_text(s)} (every row; exact, from SQL; a reception with no comments has no row, its total is 0)",
             "columns": list(out[0]) if out else by + ["comments"], "rows": out, "totals": totals}
    named = rows.theme_names(rows.theme_keys(s, ctx), ctx) if rows.REF.fullmatch((s.get("theme") or "").strip()) else None
    table["description"] = f"{step_text(s, themes=named)} (every row; exact, from SQL)"
    ctx.add(k, s, step_text(s, themes=named), table=table)
    return {"rows": len(out), "total": total, "text": step_text(s, themes=named), "shown": f"{total:,} comments in {len(out):,} rows"}


def step_text(s, label=None, themes=None):
    by = " and ".join(s.get("by") or []) or "all"
    return f"Counting the post's comments ({rows.described(s, themes)}) by {by}, most {s.get('sort') or 'count'} first"


TOOL = Tool(name="count", description=DESCRIPTION, fields=FIELDS, run=run, makes=frozenset({".top"}), accepts=accepts, check=check,
            step_text=step_text)
