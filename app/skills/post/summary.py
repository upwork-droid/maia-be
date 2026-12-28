"""The post deep dive's summary (17 Dec 2026): "what's in the comments of this post?" answered from fixed queries, never planned by the
AI. Each section is one part of the answer (main.parts_answer), in the shape the answer step already reads (prompts.build_context):
  1. the post: its words, its link, and how many of its comments MAIA holds (against what the platform listed);
  2. how commenters received it, next to how they receive this MEP usually (the dashboard's split, api.members);
  3. what the comments talk about: the MEP's comment themes, as shares of this post, next to the theme's share overall;
  4. the most-liked comments (specific points first among equals), and the most-liked of each theme, so every theme is heard;
  5. when the comments came, and texts posted more than once.
The split counts each comment by its theme's stance, as the dashboard does (api.members' pct_* are those counts: 57.5% / 37.2% /
5.3% for one MEP, checked 17 Dec), so "this post" and "usually" are counted the same way. A comment's own tags (kind, stance)
are never counted (maia-db 005: "filters only; never counted"); kind only puts specific points first among the quotes.
With 1-4 comments there are no shares: the comments are given whole."""
import time

from ...retriever import stakeholders
from ...shared import COMMENTS, PLATFORM_NAMES

FEW = 4            # at most this many comments: listed whole, no shares
TOP_LIKED = 10     # the most-liked comments quoted (said in the part's heading)
PER_THEME = 2      # and the most-liked of each theme
# the dashboard's words for a theme's sentiment (api.themes.sentiment -> api.members.pct_*)
RECEPTION = (("praised", "supportive", "pct_supportive"), ("neutral", "neutral", "pct_neutral"),
             ("mixed", "mixed", "pct_mixed"), ("criticised", "critical", "pct_critical"))
WHERE = "platform_key = ? AND post_id = ?"


def result(question, res, rt=None, ms=0):
    """One section as a part of the answer (the shape main.parts_answer and parts.merge read)."""
    return {"part": {"question": question, "asks": []}, "rt": rt if rt is not None else {}, "res": res, "fixed": None,
            "skipped": False, "ms": ms, "tool": "post"}


def blank(**over):
    """A part's material with nothing in it yet (every key build_context and parts read)."""
    return {"passages": [], "comments": [], "themes": {}, "members": [], "table": None, "limits": [], "sources_used": ["comments"],
            "suggested_sources": [], "filters_used": {}, "stakeholders": [], "query_type": "post", "shape": "post", **over}


def pct(n, total):
    return round(100 * n / total, 1) if total else 0.0


def post_card(p):
    """The post itself, as a citable source (an own post: its words and link)."""
    words = p.text or "(MAIA doesn't hold the post's own words; its link is below.)"
    return {"kind": "card", "id": f"{p.platform}:{p.post_id}", "distance": None,
            "text": f"{p.name} | own post | {words}",
            "md": {"member_id": p.member_id, "name_en": p.name, "point_type": "own post", "platform": p.platform_name, "date": p.date,
                   "source": "own_posts", "post_url": p.url, "platform_key": p.platform, "post_id": p.post_id}}


def coverage(p):
    """What MAIA holds of the post's comments, said before anything is counted."""
    held = f"MAIA holds {p.stored:,} comment{'s' if p.stored != 1 else ''} under this post"
    if p.listed is None:
        return held + " (MAIA has no record of the post itself, so how many the platform listed isn't known)."
    if p.listed > p.stored:
        return held + (f"; the platform listed {p.listed:,}. The comments MAIA doesn't hold (not collected, or the same text "
                       "kept once under another of the MEP's posts) aren't in any number below: say so.")
    return held + f"; the platform listed {p.listed:,}."


def section_post(p):
    return result(f"The post: {p.label()}", blank(passages=[post_card(p)], coverage_note=coverage(p), sources_used=["posts"]))


def section_reception(store, p):
    got = {r["sentiment"]: r["n"] for r in store.q(
        f"SELECT sentiment, count(*) AS n FROM comments_search WHERE {WHERE} GROUP BY 1", [p.platform, p.post_id])}
    themed = sum(n for s, n in got.items() if s)
    usual = (store.q("SELECT pct_supportive, pct_neutral, pct_mixed, pct_critical, comments_total FROM members WHERE member_id = ?",
                     [p.member_id]) or [{}])[0]
    rows = [{"reception": word, "comments on this post": got.get(s, 0), "% of this post": pct(got.get(s, 0), themed),
             f"% usually ({p.name}, all platforms)": usual.get(col)} for s, word, col in RECEPTION]
    unthemed = got.get(None, 0)
    t = {"description": f"how commenters received this post, next to how they receive {p.name} usually (the dashboard's split of "
                        f"all {usual.get('comments_total') or 0:,} comments on their pages). Each comment counted by its theme's stance",
         "columns": list(rows[0]), "rows": rows, "totals": {"comments with a theme": themed, "comments without a theme": unthemed}}
    return result("How commenters received the post, against the usual reception of this MEP's posts", blank(table=t))


def section_themes(store, p):
    rows = store.q(f"SELECT c.theme_key, count(*) AS n FROM comments_search c WHERE {WHERE} AND c.theme_key IS NOT NULL "
                   "GROUP BY 1 ORDER BY 2 DESC", [p.platform, p.post_id])
    themed = sum(r["n"] for r in rows)
    info = {r["theme_key"]: r for r in store.q(
        f"SELECT theme_key, label, description, stance, share, comments FROM themes WHERE theme_key IN ({','.join('?' * len(rows))})",
        [r["theme_key"] for r in rows])} if rows else {}
    out = [{"theme": info.get(r["theme_key"], {}).get("label") or r["theme_key"], "stance": info.get(r["theme_key"], {}).get("stance"),
            "comments on this post": r["n"], "% of this post": pct(r["n"], themed),
            f"% of all {p.name}'s {p.platform_name} comments": round(100 * (info.get(r["theme_key"], {}).get("share") or 0), 1)}
           for r in rows]
    t = {"description": f"what the comments on this post talk about: {p.name}'s {p.platform_name} comment themes, as shares of this "
                        "post and of all their comments on the platform (every theme the post's comments fall in)",
         "columns": list(out[0]) if out else ["theme", "comments on this post"], "rows": out, "totals": {"comments with a theme": themed}}
    return result("What the comments talk about (their themes)", blank(table=t)), info


def quotes(store, p, themes):
    """The most-liked comments, then the most-liked of each theme not yet heard; specific points first among equal likes."""
    order = "ORDER BY coalesce(likes, 0) DESC, (tag_kind = 'S') DESC, comment_key"
    top = store.q(f"SELECT member_id, platform_key, comment_key FROM comments_search WHERE {WHERE} {order} LIMIT {TOP_LIKED}",
                  [p.platform, p.post_id])
    per = store.q(f"SELECT member_id, platform_key, comment_key FROM (SELECT *, row_number() OVER (PARTITION BY theme_key {order}) "
                  f"AS k FROM comments_search WHERE {WHERE} AND theme_key IS NOT NULL) x WHERE k <= {PER_THEME}", [p.platform, p.post_id])
    ids = list(dict.fromkeys(f"{r['member_id']}:{r['platform_key']}:{r['comment_key']}" for r in top + per))
    got = store.cols[COMMENTS].get(ids=ids, include=["documents", "metadatas"]) if ids else {"ids": [], "documents": [], "metadatas": []}
    return [{"kind": "comment", "id": i, "text": doc, "md": md, "distance": None, "via": "post deep dive"}
            for i, doc, md in zip(got["ids"], got["documents"], got["metadatas"])]


def section_quotes(store, p, themes):
    found = quotes(store, p, themes)
    head = ("The comments, whole" if p.stored <= FEW else
            f"The {TOP_LIKED} most-liked comments, and the {PER_THEME} most-liked in each theme (quotes, not counts)")
    return result(head, blank(comments=found))


def section_timing(store, p):
    """When the comments came: the day of the post and the days after. None when the platform keeps no comment times (Facebook: the
    post's date stands in for every comment, maia-db 005)."""
    timed = store.q("SELECT count(*) AS n FROM public.comments c WHERE c.platform = ? AND c.post_id = ? AND c.commented_at IS DISTINCT FROM "
                    "c.posted_at", [p.platform, p.post_id])[0]["n"]
    # (repeat_copies counts every copy of the text, itself included: 1 = posted once)
    repeats = store.q(f"SELECT count(*) FILTER (WHERE similar_count > 1) AS texts, coalesce(sum(similar_count - 1) FILTER (WHERE "
                      f"similar_count > 1), 0) AS copies FROM comments_search WHERE {WHERE}", [p.platform, p.post_id])[0]
    res = blank()
    if not timed:
        res["limits"] = [f"{PLATFORM_NAMES.get(p.platform, p.platform)} keeps no time for its comments (MAIA dates them by the post), "
                         "so when they came can't be told. Say so if asked."]
    else:
        days = store.q(f"SELECT comment_date AS day, count(*) AS n FROM comments_search WHERE {WHERE} GROUP BY 1 ORDER BY 1",
                       [p.platform, p.post_id])
        start = days[0]["day"] if days else None
        rows, run = [], 0
        for d in days:
            run += d["n"]
            rows.append({"day": d["day"], "comments": d["n"], "so far": run, "% so far": pct(run, p.stored)})
        res["table"] = {"description": f"comments per day, from the first ({start}) to the last; {len(days)} days with comments",
                        "columns": ["day", "comments", "so far", "% so far"], "rows": rows,
                        "totals": {"comments": p.stored, "busiest day": max(days, key=lambda d: d["n"])["day"] if days else None}}
    if repeats["texts"]:
        res["coverage_note"] = (f"{repeats['texts']:,} of these comment texts were posted more than once ({repeats['copies']:,} further "
                                f"copies, on this post or the MEP's other {PLATFORM_NAMES.get(p.platform, p.platform)} posts): a "
                                "sign of copied or campaign comments.")
    else:   # said, so the answer states it instead of "the findings don't show which texts were repeated" (local test, 17 Dec 2026)
        res["coverage_note"] = (f"None of these comment texts was posted more than once, on this post or the MEP's other "
                                f"{PLATFORM_NAMES.get(p.platform, p.platform)} posts.")
    if not res["table"] and not res.get("coverage_note") and not res["limits"]:
        return None
    return result("When the comments came, and texts posted more than once", res)


def pack(store, p, rt):
    """-> the parts of the summary (main.parts_answer reads them), and what each took."""
    t = time.perf_counter()
    parts = [section_post(p)]
    if p.stored:
        if p.stored > FEW:
            parts.append(section_reception(store, p))
            themes_part, themes = section_themes(store, p)
            parts.append(themes_part)
        else:
            themes = {}
        parts.append(section_quotes(store, p, themes))
        if p.stored > FEW:
            timing = section_timing(store, p)
            if timing:
                parts.append(timing)
    # the sources table under the answer: the MEP, with the post and the platform of the comments quoted (retriever's own table)
    parts[0]["res"]["stakeholders"] = stakeholders(store, [c for x in parts for c in x["res"]["comments"]], parts[0]["res"]["passages"])
    parts[0]["rt"] = rt
    parts[0]["ms"] = round((time.perf_counter() - t) * 1000)
    return parts
