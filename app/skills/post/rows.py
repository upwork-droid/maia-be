"""Which of the post's comments a step means (17 Dec 2026): the one place the post tools' filters become SQL, so comments, count and
the plan check read them the same way. On api.comments_search (one post's rows through the comments_post index, maia-db 023).

Reception is the comment's theme's stance (supportive / neutral / mixed / critical), the dashboard's measure. A comment's own tags
(kind, stance) are never a filter or a count here (config.SPECIFIC_FIRST: "ordering only, never counted"; maia-db 005): kind
only puts specific points first."""
import re

from ... import config
from ...shared import EMBED_DIMS
from ...store import words_sql

# reception, in the dashboard's words -> api.comments_search.sentiment (the theme's)
RECEPTION = {"supportive": "praised", "neutral": "neutral", "mixed": "mixed", "critical": "criticised"}
REF = re.compile(r"(s\d+)\.top(?::(\d+))?")


class StepError(Exception):
    """A step that can't run as written: said in the step, the others run."""


def themes_of(store, p):
    """The post's themes (label -> (theme_key, reception)), most comments first: the values a step's theme can take."""
    word = {v: k for k, v in RECEPTION.items()}
    return {r["theme"]: (r["theme_key"], word.get(r["sentiment"], r["sentiment"])) for r in store.q(
        "SELECT theme, theme_key, sentiment, count(*) AS n FROM comments_search WHERE platform_key = ? AND post_id = ? "
        "AND theme_key IS NOT NULL GROUP BY 1, 2, 3 ORDER BY 4 DESC, 1", [p.platform, p.post_id])}


def theme_names(keys, ctx):
    names = {k: label for label, (k, _) in ctx.themes.items()}
    return [names.get(k, k) for k in keys or []]


def theme_keys(s, ctx):
    """The theme keys a step names: a theme of the post, or what an earlier count step's first row(s) were ("s1.top", "s1.top:3")."""
    v = (s.get("theme") or "").strip()
    if not v:
        return None
    m = REF.fullmatch(v)
    if m:
        made = ctx.made.get(m.group(1))
        if made is None:
            raise StepError(f"{v}: {m.group(1)} gave no rows to use")
        keys = made[: int(m.group(2) or 1)]
        if not keys:
            raise StepError(f"{v}: {m.group(1)} found no theme")
        return keys
    if v not in ctx.themes:
        raise StepError(f"theme \"{v}\" is not one of this post's themes")
    return [ctx.themes[v][0]]


async def where(s, ctx):
    """-> (SQL conditions on comments_search, params, distance SQL or None, its params): the post, then the step's filters."""
    p = ctx.post
    parts, params = ["platform_key = ?", "post_id = ?"], [p.platform, p.post_id]
    keys = theme_keys(s, ctx)
    if keys:
        parts.append(f"theme_key IN ({','.join('?' * len(keys))})")
        params += keys
    if s.get("reception"):
        parts.append(f"sentiment IN ({','.join('?' * len(s['reception']))})")
        params += [RECEPTION[r] for r in s["reception"]]
    if s.get("date_from"):
        parts.append("comment_date >= ?"); params.append(s["date_from"])
    if s.get("date_to"):
        parts.append("comment_date <= ?"); params.append(s["date_to"])
    if s.get("min_likes"):
        parts.append("coalesce(likes, 0) >= ?"); params.append(int(s["min_likes"]))
    dist, dparams = None, []
    text = (s.get("text") or "").strip()
    if text:
        # its words, or this close in meaning (config.TOPIC_MAX_DISTANCE: the topic search's own measure, 0.45)
        w, wp = words_sql(ctx.store.pool, [text], mark="?")
        emb = await ctx.embed(text)
        vec = "[" + ",".join(f"{x:.7g}" for x in emb) + "]"
        dist, dparams = f"(embedding <=> ?::halfvec({EMBED_DIMS}))", [vec]
        parts.append(f"({w} OR {dist} <= ?)")
        params += wp + dparams + [config.TOPIC_MAX_DISTANCE]
    return " AND ".join(parts), params, dist, dparams


def described(s, themes=None):
    """The step's filters in words (its line in "How MAIA searched"); themes: the theme(s) a reference stood for, once known."""
    theme = " / ".join(themes) if themes else s.get("theme")
    bits = [f"about \"{s['text']}\"" if s.get("text") else None, f"theme {theme}" if theme else None,
            ("reception " + "/".join(s["reception"])) if s.get("reception") else None,
            f"from {s['date_from']}" if s.get("date_from") else None, f"to {s['date_to']}" if s.get("date_to") else None,
            f"{s['min_likes']}+ likes" if s.get("min_likes") else None]
    return ", ".join(b for b in bits if b) or "all of them"


def nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


# the filters every comment step takes (comments, count): name -> schema
FILTERS = {"text": nullable({"type": "string"}),
           "theme": nullable({"type": "string"}),
           "reception": nullable({"type": "array", "items": {"type": "string", "enum": list(RECEPTION)}}),
           "date_from": nullable({"type": "string"}),
           "date_to": nullable({"type": "string"}),
           "min_likes": nullable({"type": "integer"})}
