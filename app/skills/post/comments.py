"""The post tool comments: the comments under the post that match, in their own words (17 Dec 2026). Everything about the tool is here:
what the planner reads, its settings, its checks, the code that runs it, and what the user sees."""
from ..base import Tool
from . import rows

SHOWN = 40   # comments the answer reads; how many matched is always said

DESCRIPTION = ("comments (the comments under this post that match: `text` = words to look for, matched by the words and by meaning; "
               "`theme` = one of this post's themes, or an earlier count step's first row(s) as \"s1.top\" / \"s1.top:3\"; `reception` "
               "= supportive / neutral / mixed / critical, the stance of the comment's theme; dates; `min_likes`. `sort` by likes, date "
               "or relevance (relevance only with text). Use it when the answer needs what people said, in their words)")

FIELDS = {**{k: (lambda store, v=v: v) for k, v in rows.FILTERS.items()},
          "sort": lambda store: {"type": "string", "enum": ["likes", "date", "relevance"]}}


def check(s, c):
    if s.get("sort") == "relevance" and not (s.get("text") or "").strip():
        return [f"{c.where}: sort relevance needs text"]
    return []


async def run(ctx, k, s, _handle=None):
    w, params, dist, dparams = await rows.where(s, ctx)
    n = ctx.store.q(f"SELECT count(*) AS n FROM comments_search WHERE {w}", params)[0]["n"]
    order = {"likes": "coalesce(likes, 0) DESC", "date": "comment_ts", "relevance": dist or "coalesce(likes, 0) DESC"}[s.get("sort") or "likes"]
    # (specific points first among equals: the tags order, never count)
    got = ctx.store.q(f"SELECT member_id, platform_key, comment_key FROM comments_search WHERE {w} "
                      f"ORDER BY {order}, (tag_kind = 'S') DESC, comment_key LIMIT {SHOWN}",
                      params + (dparams if s.get("sort") == "relevance" and dist else []))
    found = ctx.fetch([f"{r['member_id']}:{r['platform_key']}:{r['comment_key']}" for r in got])
    named = rows.theme_names(rows.theme_keys(s, ctx), ctx) if rows.REF.fullmatch((s.get("theme") or "").strip()) else None
    head = f"{step_text(s, themes=named)}: {n:,} match" + ("" if n <= SHOWN else f"; the {SHOWN} first by {s.get('sort') or 'likes'} are quoted")
    ctx.add(k, s, head, comments=found, coverage_note=f"{n:,} of the post's {ctx.post.stored:,} comments MAIA holds match.")
    return {"matched": n, "quoted": len(found), "text": step_text(s, themes=named), "shown": f"{n:,} match" + (f", {SHOWN} quoted" if n > SHOWN else "")}


def step_text(s, label=None, themes=None):
    return f"Comments under the post: {rows.described(s, themes)}, by {s.get('sort') or 'likes'}"


TOOL = Tool(name="comments", description=DESCRIPTION, fields=FIELDS, run=run, check=check, step_text=step_text)
