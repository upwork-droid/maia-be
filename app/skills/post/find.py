"""Finding the one post a question is about (the post deep dive, 17 Dec 2026). In this order:
  1. a link in the question: read by maia-db (api.post_lookup, migration 023), never by the AI: the post id from an X, Instagram,
     TikTok, YouTube or LinkedIn link, or the Facebook link that names the same post as a stored one. A Facebook share link
     ("Share > Copy link") names no post: the user is shown candidate posts instead, and told why;
  2. the post the chat is already on (the panel sends it back), or the one a "Dig into this post" button names;
  3. a description ("her Facebook post on the excise vote in March"): the MEP's single posts (platform_posts, one record per post,
     never the platform cards, which summarise a whole period) closest in meaning, within the MEP, platform and dates the reading
     has; up to 5, as cards the user picks from (the "which member?" pop-up's way: a click can't be misread)."""
import dataclasses
import re

from ... import config
from ...retriever import _query
from ...scope import post_where
from ...shared import PLATFORM_NAMES, PLATFORM_POSTS

# (the app's search path is api first: a bare "posts" is api.posts, the EP leadership posts; these tables are named in full)

# a link in the question (a fact, read by code; which post it names, maia-db reads)
LINK = re.compile(r"(?:https?://|www\.)\S+|\b(?:(?:[\w-]+\.)?(?:x|twitter|instagram|tiktok|youtube|linkedin|facebook|fb)\.com|youtu\.be|fb\.watch)/\S+",
                  re.I)
CANDIDATES = 5     # posts shown to choose from


@dataclasses.dataclass
class Post:
    platform: str               # the platform key: x, facebook, instagram, tiktok, youtube, linkedin
    post_id: str                # as the comments know it (maia-db 026, api.comments_post_id: a Facebook reel's own number, LinkedIn's bare one)
    member_id: str
    name: str
    url: str = None
    date: str = None
    listed: int = None          # comments the platform listed under it (None: no post record)
    stored: int = 0             # comments MAIA holds
    text: str = None            # the post's own words, when MAIA holds them
    has_record: bool = True
    how: str = "id"             # how it was found: id / link / chat / button / chosen

    @property
    def platform_name(self):
        return PLATFORM_NAMES.get(self.platform, self.platform)

    def ref(self):
        return {"platform": self.platform, "post_id": self.post_id}

    def label(self):
        return f"{self.name} · {self.platform_name}" + (f" · {self.date}" if self.date else "")


def links(question, rt):
    """The links in the question, in order: the reading's copy (material.reading keeps it only as the question writes it), then any
    other link in the words."""
    found = ([rt["post_link"]] if rt.get("post_link") else []) + [m.group().rstrip(".,;:!?)]}'\"") for m in LINK.finditer(question or "")]
    return list(dict.fromkeys(found))


def lookup(store, link):
    """-> ([(platform, post_id, how)], why): the posts a link names, or why none (share_link, not_found, unread)."""
    rows = store.q("SELECT platform, post_id, member_id, how FROM api.post_lookup(?)", [link])
    if rows and rows[0]["member_id"] and not any(str(r["member_id"]) in store.by_id for r in rows if r["member_id"]):
        return [], "other_role"   # (it reads every post MAIA holds; this question is about one role's: roles.py)
    found = [(r["platform"], r["post_id"], r["how"]) for r in rows if r["post_id"]]
    return found, (None if found else (rows[0]["how"] if rows else "unread"))


def load(store, platform, post_id, how):
    """The post with what the answer and the panel show of it; None when MAIA holds neither the post nor any comment under it.
    post_id: either of a post's two ids (a source and the search carry the posts table's, a link and the comments the other): from
    here on it is the comments' (28 Dec 2026: no Facebook reel had its comments)."""
    rec = store.q("SELECT mep_id::text AS member_id, url, to_char(posted_at, 'YYYY-MM-DD') AS date, comments, "
                  "api.comments_post_id(platform, post_id, url) AS comments_post_id FROM public.posts "
                  "WHERE platform = ? AND (post_id = ? OR api.comments_post_id(platform, post_id, url) = ?)", [platform, post_id, post_id])
    if rec:
        post_id = rec[0]["comments_post_id"]
    stored = store.q("SELECT count(*) AS n, min(member_id) AS member_id, min(comment_date) AS first FROM api.post_comments "
                     "WHERE platform_key = ? AND post_id = ?", [platform, post_id])[0]
    if not rec and not stored["n"]:
        return None
    member_id = rec[0]["member_id"] if rec else stored["member_id"]
    if str(member_id) not in store.by_id:   # someone of the other role (roles.py)
        return None
    own = store.q("SELECT text_en FROM public.platform_posts WHERE platform = ? AND api.comments_post_id(platform, post_id, url) = ?",
                  [platform, post_id])
    m = store.by_id.get(str(member_id)) or {}
    url = rec[0]["url"] if rec else (store.q("SELECT api.post_link(?, ?) AS url", [platform, post_id])[0]["url"])
    return Post(platform=platform, post_id=post_id, member_id=str(member_id), name=m.get("name_en") or f"MEP {member_id}", url=url,
                date=rec[0]["date"] if rec else None, listed=rec[0]["comments"] if rec else None, stored=stored["n"],
                text=(own[0]["text_en"] if own else None), has_record=bool(rec), how=how)


async def candidates(store, rt, ticked=()):
    """The MEP's single posts closest in meaning to the question (its standalone wording), within the MEP(s), platform and dates the
    reading has, or the MEP(s) ticked in the Member filter: up to CANDIDATES. Nobody named: none (all 450k posts by meaning alone
    would be guesses)."""
    ids = [str(i) for i in rt.get("member_ids") or ticked or []]
    if not ids:
        return []
    emb = await store.embed_query(rt.get("standalone_question") or "")
    where = post_where({"platform": rt.get("platform") or [], "date_from": rt.get("date_from"), "date_to": rt.get("date_to")}, ids)
    hits = _query(store, PLATFORM_POSTS, emb, where, CANDIDATES * 2)
    hits = [h for h in hits if h["distance"] is None or h["distance"] <= config.EXTRA_MAX_DISTANCE] or hits[:CANDIDATES]
    out = []
    for h in hits:
        key, _, pid = h["id"].partition(":")
        p = load(store, key, pid, "chosen")
        if p and p.ref() not in [x.ref() for x in out]:
            out.append(p)
        if len(out) == CANDIDATES:
            break
    return out


def card(p):
    """A candidate as the panel shows it (the "which one?" pop-up): enough to recognise the post, with its link."""
    first = " ".join((p.text or "").split())
    return {"ref": p.ref(), "member": p.name, "member_id": p.member_id, "platform": p.platform_name, "date": p.date,
            "first_lines": (first[:220] + "…") if len(first) > 220 else first, "url": p.url, "listed": p.listed, "stored": p.stored}


def router_note(p):
    """What the router is told when the chat is on a post (a follow-up): it decides whether the new question still is."""
    first = " ".join((p.text or "").split())[:160]
    return (f"This conversation is about ONE post: {p.label()}" + (f': "{first}"' if first else "")
            + ". Set about_one_post when this question is still about that post or its comments (null when it asks about "
              "anything else); post_link stays null unless the question pastes a link.")


WHY = {"share_link": "This is a Facebook share link (Share > Copy link), which doesn't say which post it is. Open the post and copy "
                     "the link from the browser's address bar.",
       "not_found": "MAIA doesn't hold the post this link points to (it holds the posts and comments of the MEPs' pages it "
                    "collected).",
       "other_role": "MAIA holds this post, but it isn't by one of the people this question is about: change Who (MEPs or Commissioners) "
                     "under Filters and ask again.",
       "unread": "This link isn't one MAIA can read as a post on Facebook, Instagram, X, YouTube, LinkedIn or TikTok."}
