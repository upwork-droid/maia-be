"""The material a question asks for: sources, kinds of points, stance, platform, own words, tobacco, topic words, evidence.
Moved from app/router.py (1 Dec 2026, router refactor phase 2)."""
import re

from ..shared import ACTIVITY, earlier_posts, earlier_source_ids
from .patterns import COMMENTER_POINTS, DEFAULT_SOURCES, TOBACCO_WORDS, TOPIC_FAMILIES
from .reading import OWNER, Fields

POST_ASKS = ("overview", "specific", "both")   # what a question asks of one post (router.about_one_post)


def expand_families(kws):
    """Add a whole product family when any topic word belongs to (or contains a name from) it."""
    low = [k.lower() for k in kws]
    out = list(kws)
    for fam in TOPIC_FAMILIES:
        names = [n.lower() for n in fam]
        if any(n in k for k in low for n in names):
            out += [n for n in fam if n.lower() not in low and n not in out]
    return out


def specific_keywords(kws, question="", counted=False):
    """Drop an ENGLISH keyword that is only a part of another, more specific one: "fire" next to "forest fire" would match every
    "fire" (the translation turns cheers, idioms and "fire them" into "fire"), "capital" next to "second capital" every capital.
    Japanese terms are kept even when broad (火災 next to 林野火災): the Japanese original doesn't merge senses like the translation,
    and the relevance check removes the rest. Decided from the list itself, not the wording.
    Only a SINGLE word goes: a phrase of two or more words is already specific, and it is the core phrase the prompt asks for
    ("Green Deal" next to "European Green Deal policy", "heated tobacco" next to "heated tobacco products"). Dropping it left a
    topic count of the Green Deal with 4 comments in 7 million (1 Dec 2026).
    A name the question asks about stays ("Gaza" next to "Gaza war": written with a capital by the reading, it has no everyday sense).
    counted: a topic COUNT keeps every word the reading gave: it is told to give no word with other senses, and a count without the
    topic's own word is wrong by far ("Gaza" dropped: 57 comments of 1,100; "migration" too; 30 Dec 2026)."""
    if counted:
        return kws
    asked = question.lower()
    low = [k.lower() for k in kws]
    return [k for k, lk in zip(kws, low)
            if len(lk.split()) > 1 or (k[:1].isupper() and lk in asked)
            or not (re.search(r"[a-z]", lk) and any(lk != o and re.search(r"(?<![a-z])" + re.escape(lk) + r"(?![a-z])", o) for o in low))]


def _side_fits_evidence(store, types, sides):
    """A tobacco_side that no record of these evidence types has would return nobody (e.g. the tobacco-control group's lists, whose
    members are all industry-aligned): checked against the data, not the wording."""
    if not types or not sides:
        return sides
    have = {r["tobacco_side"] for r in store.q(f"SELECT DISTINCT tobacco_side FROM evidence WHERE evidence_type IN "
                                                f"({','.join('?' * len(types))})", types)}
    return [s for s in sides if s in have]


# ---------------------------------------------------------------- the stage's steps (router.STEPS), in the order route() runs them

def reading(r):
    """The material as the question itself asks for it: tobacco, the topic words, the kinds of points."""
    out, question = Fields("material", r.out), r.question
    request = out.get("material_request")
    if isinstance(request, dict):
        out.update({k: v for k, v in request.items() if OWNER.get(k) == "material" and k != "material_request"})
    out["about_tobacco"] = out.get("about_tobacco") is True
    out_asks = r.out.get("asks") or []
    out["topic_keywords"] = expand_families(specific_keywords([k.strip() for k in out.get("topic_keywords") or []
                                                                if isinstance(k, str) and len(k.strip()) >= 2][:15], question,
                                                               any(isinstance(a, dict) and a.get("capability") == "topic_counts" for a in out_asks)))
    if set(out.get("point_type") or []) == {"evidence"}:
        # a member's tobacco evidence includes their plenary speech records (the dashboard lists them with the rest): "evidence" alone
        # dropped them in 5 of 30 dashboard questions (KAI, 19 Nov)
        out["point_type"] = ["evidence", "plenary"]
    if out.get("explain_listed_members") not in (True, False):
        out["explain_listed_members"] = None
    # one post (the post deep dive): what the question asks of it, from the reading; its link only as the question writes it (a
    # link the reading made up or took from elsewhere is no link: the post skill reads the question's own links, skills/post/find.py)
    if out.get("about_one_post") not in POST_ASKS:
        out["about_one_post"] = None
    link = out.get("post_link")
    out["post_link"] = link.strip() if isinstance(link, str) and link.strip() and link.strip() in question else None
    # a post an earlier answer linked, by its label in the conversation's list (shared.earlier_posts): only a label that list has,
    # and only for a question about one post
    labels = {p["label"] for p in earlier_posts(r.history)}
    out["earlier_post"] = out.get("earlier_post") if out["about_one_post"] and out.get("earlier_post") in labels else None
    return out


def own_words(r):
    """What the members themselves said, as the reading has it: its own_words flag, or an ask whose material is own_words
    (asks.reading); speeches alone only when the reading's own point type is plenary speeches alone. No word rules (OWN_WORDS,
    COMMENTERS, SPEECH_WORDS: group 1, 1 Dec 2026): the AI's reading varied run to run on 19 Nov, which the ask now carries."""
    out = Fields("material", r.out)
    speeches_only = set(out.get("point_type") or []) == {"plenary"}
    if r.ask:
        # the asks decide the material; the whole-question flag only when there are none. "commenters' reactions to what EPP MEPs say
        # about tobacco taxes" is an ask about comments: the flag (set for "what MEPs say") turned it into their own words and the
        # comments went (bank [meaning 1], 1 Dec 2026)
        out["own_words"] = r.ask["material"] == "own_words" or (speeches_only and r.ask["material"] in ("own_words", "evidence"))
    else:
        out["own_words"] = out.get("own_words") is True or speeches_only
    if out["own_words"]:
        # what members themselves say = their statements on record, for any topic: the WHOLE tobacco evidence (speeches, questions,
        # news, meetings) and their own posts. "What they post about" written from the COMMENTS switched the evidence off and missed
        # statements in the database (19 Nov). A new search, not an explanation of the earlier answer; a topic other than tobacco
        # goes through the topic search (every record on it, by word and by meaning: shape.reading)
        out["point_type"] = ["plenary"] if speeches_only else ["evidence", "plenary", "own_posts"]
        out["about_earlier_answer"] = None
    return out


def evidence(r):
    """The evidence kinds the question names, matched to the data's (and the record side that fits them)."""
    out, store = Fields("material", r.out), r.store
    if r.again.get("evidence_type") not in (None, []):
        out["evidence_type"] = r.again["evidence_type"]   # the question read again, alone (who.read_again)
    kws = [k for k in out.get("evidence_type") or [] if isinstance(k, str) and k.strip()]
    types = store.match_evidence_types(kws)   # the router's words -> the exact values, used by SQL and Chroma
    out["evidence_types"] = types
    out["tobacco_side"] = _side_fits_evidence(store, types, out.get("tobacco_side") or [])
    r.evidence_words = kws
    return out


def own_posts(r):
    """A question whose ask is the members' own posts: their own posts, never the commenters' summary of them. Decided by the
    first ask's material (asks.reading), not by words: the word rules for it (OWN_POSTS, POSTS_MOST_ABOUT) caught "What share of
    MEPs …" and "What post does X hold?" and missed new wordings (router refactor phase 4, 1 Dec 2026)."""
    out = Fields("material", r.out)
    if r.ask and r.ask["material"] == "own_posts":
        # "what do MEPs post about?" is their own posts, which MAIA holds (shared.OWN_POST_PLATFORMS); posts_about is the comment
        # cards' summary, written from the comments. With Search in = posts it searched nothing at all (posts-04, 27 Nov). Their own
        # posts are searched whatever point type the router chose (none, or posts_about: 30 Nov)
        out["point_type"] = list(dict.fromkeys("own_posts" if x == "posts_about" else x for x in out.get("point_type") or []))
        if "own_posts" not in out["point_type"] and out["point_type"]:
            out["point_type"] = out["point_type"] + ["own_posts"]   # a kind of point named with it ("who posts most about X")
        if out.get("sentiment") or set(out["point_type"]) & COMMENTER_POINTS:
            # a stance and the commenters' card points are the commenters', never the MEP's posts (the gate drops every post under
            # them): "show me some of those posts about <a topic of theirs>" was read as praise / criticism and found no post
            # (router_cases topics, 4 of 12, 30 Nov). Their own posts on it instead (the kind of answer: shape.kind)
            out["sentiment"] = []
            out["point_type"] = list(dict.fromkeys([x for x in out["point_type"] if x not in COMMENTER_POINTS] + ["own_posts"]))
            r.posts_not_comments = True
        if "posts" not in (out.get("suggested_sources") or []):
            out["suggested_sources"] = list(out.get("suggested_sources") or []) + ["posts"]
    return out


def sources(r):
    """A tobacco list's follow-up (now that who has settled the list), the sources the kind of answer suggests (shape has
    settled it), and the material of a count the posts answer."""
    out, history = Fields("material", r.out), r.history
    # (decided here, once who has settled the list and before the sources, the table and the votes read it: set after them, it
    # had changed none of their decisions, 1 Dec 2026. The question's own reading (shape.reading) uses the AI's flag)
    if out.get("listed_ref") and not out["about_tobacco"] and TOBACCO_WORDS:
        # "tell me more about those MEPs" after "which MEPs have strong tobacco ties?": the list on screen is a tobacco list, so
        # its MEPs bring their evidence (why they are listed). Read as member facts, they brought none (conv-04, 27 Nov)
        earlier = next((h["content"] for h in reversed(history or []) if h.get("role") == "user"), "")
        if TOBACCO_WORDS.search(earlier):
            out["about_tobacco"] = True
    if r.top_posts:   # a count about posts, answered from the posts themselves (shape.kind)
        out["point_type"] = list(dict.fromkeys([x for x in out.get("point_type") or [] if x != "posts_about"] + ["own_posts"]))
        out["suggested_sources"] = list(dict.fromkeys(list(out.get("suggested_sources") or []) + ["posts"]))
    if not out.get("suggested_sources"):
        out["suggested_sources"] = DEFAULT_SOURCES.get(out["query_type"], ["tobacco", "comment_cards", "comments"])
    if out["about_tobacco"] and out["query_type"] not in ("count_rank", "member_facts", "out_of_scope") \
            and "tobacco" not in out["suggested_sources"]:
        out["suggested_sources"] = ["tobacco"] + out["suggested_sources"]   # tobacco data lives in the public record
    return out


def final(r):
    """The material as the table reads it (shape decided the facts), and the earlier answer's sources."""
    out, history = Fields("material", r.out), r.history
    if r.rank_side:   # a side filter of the other side than the ranking's measure contradicts it (shape.table)
        other = "tobacco-control" if r.rank_side == "industry" else "industry-aligned"
        out["tobacco_side"] = [s for s in out.get("tobacco_side") or [] if s != other]
    if r.evidence_holders:
        out["point_type"] = ["evidence", "plenary"]   # "every MEP with tobacco evidence": those who have some (listed all 719)
    g = r.whole_too_field
    if g and OWNER.get(g) == "material" and out.get(g):
        out[g] = []   # the grouping gives the whole and the part (shape.votes)
    if r.count_ask and r.out.get("table") and r.out["table"].get("target") == "topic_mentions":
        # a topic count's material is the table's (comments or own posts): a kind of point would be a filter the count can't take,
        # and the stance is the commenters' (their posts have none). Phase 4
        out["point_type"] = []
        if r.count_ask["material"] == "own_posts":
            out["sentiment"] = []
    t = r.out.get("table") or {}
    if t.get("target") in (None, "members") and t.get("metric") in ("list", "sum", "avg") and t.get("order_by") in ACTIVITY:
        # their activity is counted on their own posts already: named as a kind of point too, it was a filter the table can't take, the
        # ranking was refused and a search answered instead ("which five post the least?" can't be known, 30 Dec 2026)
        out["point_type"] = [x for x in out.get("point_type") or [] if x not in ("own_posts", "posts_about")]
    if r.vote_table:   # a question about how members voted, as the votes table (shape.votes)
        out["suggested_sources"] = list(dict.fromkeys(["facts"] + list(DEFAULT_SOURCES.get("count_rank") or []) + ["tobacco"]))
        out["point_type"] = [x for x in out.get("point_type") or [] if x in ("evidence", "plenary")]   # commenters' points: not on votes
        # (the evidence kinds, side and strength stay: the votes table takes them as "MEPs with that evidence", scope.table_sql)
    # a question about the previous answer gets the material that answer cited, by id (the search adds it: retriever.py)
    out["earlier_sources"] = earlier_source_ids(history) if out.get("about_earlier_answer") else ([], [])
    return out
