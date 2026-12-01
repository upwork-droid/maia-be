"""The kind of answer: query_type, the facts table (sql_mode, table), a change over time, the period.
Moved from app/router.py (1 Dec 2026, router refactor phase 2)."""
import calendar
import datetime
import re

from ..country import C
from .patterns import (ADVICE, AGAINST_TOBACCO, AMENDMENT_WORDS, BEFORE_WORD, CRITICISM_WORDS, DIRECTIONS, DOWN_WORDS, EACH_GROUPING,
                       EVIDENCE_HOLDERS, FAVOURABLE, MEPS_VOTED, MONTHS, NO_COMMENTS, OPEN_END, OPEN_START, SINCE_ELECTION, SUPPORT_WORDS,
                       TOBACCO_ORDER, TWO_BOUNDS, UP_WORDS, VOTE_FILE_NAMES, VOTED_HOW, WHOLE_TOO)
from .reading import Fields


def open_period(question):
    """(date_from, date_to) of an open-ended period in the question, or None. Dates as YYYY-MM-DD."""
    if TWO_BOUNDS.search(question or ""):
        return None
    for rx, start in ((OPEN_START, True), (OPEN_END, False)):
        m = rx.search(question or "")
        if not m:
            continue
        y, mo, w = int(m["y"]), m["m"], m["w"].lower()
        mon = next((n for k, n in MONTHS.items() if mo and k.startswith(mo.lower()[:3])), None)
        if start:
            if w == "after":   # the next month / year
                y, mon = (y + (mon == 12), mon % 12 + 1) if mon else (y + 1, 1)
            return f"{y:04d}-{(mon or 1):02d}-01", None
        if w == "before":   # the end of the month / year before
            y, mon = (y - (mon == 1), (mon - 2) % 12 + 1) if mon else (y - 1, 12)
        mon = mon or 12
        return None, f"{y:04d}-{mon:02d}-{calendar.monthrange(y, mon)[1]:02d}"
    return None


def vote_position(question):
    m = VOTED_HOW.search(question or "")
    if not m:
        return None
    w = m.group(1).lower()
    return "against" if "against" in w else "abstention" if "abstain" in w else "did not vote" if "vote" in w and "not" in w or "n't" in w else "for"


def vote_files_in(text):
    """The files the words name. A name only one file has ("general arrangements", "recast") wins over one several share
    ("excise"): "the Commission proposal on general arrangements for excise duty" is that file alone."""
    t = (text or "").lower()
    hit = {f: [n for n in names if n.lower() in t] for f, names in VOTE_FILE_NAMES.items()}
    shared = {n.lower() for f, names in VOTE_FILE_NAMES.items() for n in names
              if sum(n.lower() in (x.lower() for x in other) for other in VOTE_FILE_NAMES.values()) > 1}
    own = [f for f, ns in hit.items() if any(n.lower() not in shared for n in ns)]
    return own or [f for f, ns in hit.items() if ns]


def table_from_route(t):
    """The router's table ({rank_by, direction}) -> the retriever's ({order_by, desc, ranked}). Also takes the old keys."""
    if not isinstance(t, dict):
        return None
    t = dict(t)
    if "rank_by" in t:
        t["order_by"] = t.pop("rank_by")
    if "direction" in t:
        d = t.pop("direction")
        t["ranked"] = d in DIRECTIONS
        t["desc"] = d != "lowest_first"
    t.setdefault("desc", True)
    t.setdefault("ranked", bool(t.get("order_by")))
    return t


def to_search(out, kind):
    """The kind of answer turned into a search by code: the reading's table goes with it. A table runs whenever sql_mode is
    "table" (retriever.FACTS), so a count turned into a search still ran the count the AI had read (1 Dec 2026)."""
    if out["query_type"] != kind:
        out["query_type"], out["sql_mode"], out["table"] = kind, None, None


# ---------------------------------------------------------------- the stage's steps (router.STEPS), in the order route() runs them

def reading(r):
    """The kind of answer as the question reads: a dashboard topic asked as advice, their own words on a topic, a change."""
    out, question = Fields("shape", r.out), r.question
    if ADVICE.search(question) and out["query_type"] == "out_of_scope" and (out["about_tobacco"] or out["topic_keywords"] or out.get("member_names")):
        # advice on a dashboard topic ("what should I post to win support for smoking areas?") was refused as out of scope:
        # it is answered from what the data holds on the topic, with the advice limit first (limits.reading)
        to_search(out, "topic_search")
    if out["own_words"] and out["topic_keywords"] and not out["about_tobacco"]:
        to_search(out, "topic_search")   # what members say on a topic other than tobacco: the topic search (material.reading)
    if out["query_type"] == "change_over_time":
        ch = dict(out.get("change") or {"measures": [], "a_from": None, "a_to": None, "b_from": None, "b_to": None})
        if SINCE_ELECTION.search(question) and not BEFORE_WORD.search(question):
            # "since the election" = from the day after it, against everything before (one run put it at the start of the last 3
            # months, 19 Nov); "before vs after the election" names no start: the dashboard's two periods
            day = datetime.date.fromisoformat(C["institution"]["last_election"]) + datetime.timedelta(days=1)
            ch.update({"a_from": None, "a_to": None, "b_from": day.isoformat(), "b_to": None})
        # the direction from the question's words ("whose support grew most" = the largest rise, not the largest change); the AI's
        # only when the words say neither
        up, down = bool(UP_WORDS.search(question)), bool(DOWN_WORDS.search(question))
        words = "up" if up and not down else "down" if down and not up else None
        ch["direction"] = words or (ch.get("direction") if ch.get("direction") in ("up", "down") else None)
        # the stance a ranking is about, from the words: "whose SUPPORT grew most" was ranked by criticism when the AI set no stance
        # (2 runs of 3, 19 Nov). A stance filter still wins (retriever.change_table)
        sup, crit = bool(SUPPORT_WORDS.search(question)), bool(CRITICISM_WORDS.search(question))
        ch["stance"] = "supportive" if sup and not crit else "critical" if crit and not sup else None
        out["change"] = ch
    return out


def kind(r):
    """The kind of answer settled before who decides: questions their own posts answer (not the commenters' points or a count),
    and an average (a number from the table)."""
    out = Fields("shape", r.out)
    if r.count_ask:
        # a topic count (asks.reading): a number per group from the comments or posts themselves, decided before who as every
        # count is. Never a search of their posts: "in which member state do MEPs post most about X?" is a count (phase 4)
        out["query_type"], out["sql_mode"] = "count_rank", "table"
        return out
    if r.posts_not_comments and out["query_type"] in ("public_opinion", "comment_examples"):
        to_search(out, "topic_search" if out.get("topic_keywords") else "overview")   # their own posts (material.own_posts)
    if out["query_type"] == "count_rank" and r.ask and r.ask["material"] == "own_posts" and r.ask["capability"] == "material_search":
        # a ranking of posts that the posts themselves answer ("which of their posts got the most comments?": the top-posts cards
        # name each post and its comments; "who posts most about X?" read as a search). No table holds posts per post, so as a count
        # it was refused: "the data behind it isn't recorded that way" (h-e07, h-f11, 27 Nov). Decided by the ask, not by the
        # words (TOP_POSTS, POSTS_MOST_ABOUT: phase 4, 1 Dec 2026); a count per group of posts on a topic is the topic count above
        to_search(out, "topic_search" if out.get("topic_keywords") else "overview")
        r.top_posts = True
    if (out.get("table") or {}).get("metric") == "avg" and out["query_type"] != "out_of_scope":
        # an average is a number from the table, whatever the wording: read as "compare" (1 run in 2 for "are women criticised more
        # than men, on average?") no table was computed and the answer had no number (router_cases tables, 30 Nov). Decided here,
        # before who: who decides on this kind of answer (a comparison adds the conversation's members, a count doesn't)
        out["query_type"], out["sql_mode"] = "count_rank", "table"
    return out


def table(r):
    """The facts table from the reading's: a tobacco ranking's measure, "favourable", what the data can't split, "with evidence",
    "no comments". The who and material sides of these decisions follow (who.table_seats, material.final)."""
    out, question, store = Fields("shape", r.out), r.question, r.store
    if r.count_ask:
        # the topic count's table (retriever.topic_mentions_table): the comments or own posts that name any of the topic's words,
        # per group, with each group's whole as the share's base. Built from the ask, whatever table the reading wrote (phase 4)
        a = r.count_ask
        r.t = {"target": "topic_mentions", "metric": "count", "group_by": a["group_by"], "material": a["material"],
               "keywords": list(out.get("topic_keywords") or []), "order_by": None, "desc": True, "ranked": True, "limit": 50}
        return out
    t = table_from_route(out.get("table"))
    if out["query_type"] == "count_rank" and t and t["ranked"] and not t.get("order_by") and out["about_tobacco"] \
            and t.get("metric") == "list":
        # the router asked for a tobacco ranking but named no column: the tie measure is the only tobacco ranking of members
        t.update({"order_by": "tie_score", "target": "members", "group_by": None})
    if t and (t.get("order_by") in TOBACCO_ORDER or any("Tobacco-control" in s for s in out.get("tobacco_seat") or [])) \
            and FAVOURABLE.search(question) and not AGAINST_TOBACCO.search(question):
        # "favourable" in a tobacco ranking is favourable TO tobacco: the industry side, ranked by ties. After "who are the most
        # critical voices against tobacco?", "and who are most favourable?" was rewritten as "the most tobacco-control evidence" in
        # one run of two (19 Nov). Decided by the question's word, unless it names the control side
        t.update({"order_by": "tie_score", "desc": True, "ranked": True, "target": "members", "group_by": None})
        r.favourable = True
    # a who-field the data holds no values for (gender: empty for all 719 MEPs, 27 Nov) is never a filter or a grouping: with an
    # empty list the schema left it free text, the AI wrote "female", and the answer said "No MEPs match" instead of the real limit
    # (the grouping is cleared on the table being built: clearing it on the reading's table, of which this is a copy, lost it)
    for field in ("gender",):
        if store.enums.get(field):
            continue
        if out.get(field) or (t or {}).get("group_by") == field:
            r.no_data = r.no_data + [field]   # the filter goes (who.table_seats), the limit is said (limits.final)
            if t and t.get("group_by") == field:
                t["group_by"] = None
    if t and (t.get("target") in (None, "members")):
        r.evidence_holders = bool(EVIDENCE_HOLDERS.search(question) and not any(out.get(k) for k in ("point_type", "tobacco_side", "strength", "evidence_types")))
        if NO_COMMENTS.search(question) and not t.get("order_by"):
            # no filter holds "no analysed comments": rank by the comment count, fewest first, so the zeros (or their absence)
            # show; the answer said the data has no comment-analysis status (h-neg-02)
            t.update({"metric": "list", "order_by": "comments_total", "desc": False, "ranked": True})
    r.t = t
    return out


def votes(r):
    """The rest of the table: the whole and the part, the period, the votes, an average, a count's default, the list's length;
    and last, a request to do something illegal is refused (limits.reading decided it)."""
    out, question, history = Fields("shape", r.out), r.question, r.history
    t, listed = r.t, r.listed
    if t and (t.get("target") in (None, "members")):
        if t.get("metric") == "count" and not t.get("group_by") and out.get("tobacco_seat") and WHOLE_TOO.search(question):
            # "how many EPP MEPs have strong ties, and how many are there in all?": counted with both filters, the whole was never
            # given, and a category nobody is in replied "No MEPs match" instead of 0 (9 groups, 27 Nov). Grouped by the category,
            # every category and the whole show
            t["group_by"] = "tobacco_seat"
        g = t.get("group_by")
        if g and t.get("metric") == "count" and WHOLE_TOO.search(question):
            r.whole_too_field = g   # its own filter goes (who.seats, material.final): the grouping gives the whole and the part
    op = open_period(question) if out["query_type"] != "change_over_time" else None
    if op and (out.get("date_from"), out.get("date_to")) != op:
        out["date_from"], out["date_to"] = op
    t0 = out.get("table") or {}
    votes_ask = bool(r.ask) and r.ask["capability"] == "votes_table"
    if MEPS_VOTED.search(question) or t0.get("target") == "votes" or votes_ask:
        words = " ".join([question, out.get("standalone_question") or ""] + list(out.get("topic_keywords") or []))
        out["vote_files"] = vote_files_in(words)
        out["vote_part"] = "amendments" if AMENDMENT_WORDS.search(question) else "final"
        # how members voted, asked (the first ask is the votes table) but read as a search: the votes table. Decided by the ask,
        # not by "voted" without "comment" in the question ("why did their commenters attack those who voted against?" is the
        # commenters; "how did the Italians come down on the recast?" names no vote word): phase 4, 1 Dec 2026
        if votes_ask and not out.get("member_ids") \
                and out["query_type"] in ("topic_search", "public_opinion", "overview", "change_over_time") \
                and (out["vote_files"] or out["about_tobacco"]) and t0.get("target") != "votes":
            out["query_type"], out["sql_mode"] = "count_rank", "table"
            t = table_from_route({"target": "votes", "metric": "count", "group_by": "position", "rank_by": None, "direction": None, "limit": None})
            r.vote_table = True   # its sources, and no evidence or comment filters (material.final)
        pos = vote_position(question)
        r.vote_pos = pos   # a category named with it is kept (who.seats)
        if pos and t and t.get("group_by") == "tobacco_seat":
            t["group_by"] = None   # the MEPs on that vote IN the category, not every category
        if pos and t and t.get("target") in (None, "members") and out["query_type"] == "count_rank":
            # "how many of the MEPs who voted against have ties": a count of members ON a vote, so the votes table
            t.update({"target": "votes", "group_by": None if t.get("metric") == "count" else t.get("group_by")})
        if t and t.get("target") == "votes":
            t["vote_files"], t["vote_part"], t["vote_position"] = out["vote_files"], out["vote_part"], pos   # which votes this table counts
            if pos and (t.get("group_by") == "position" or not t.get("group_by")):
                # one position asked: the MEPs themselves, listed (so a follow-up can narrow them), or counted
                t["group_by"] = None
                t["metric"] = "count" if re.search(r"\bhow\s+many\b|\bnumber\s+of\b", question, re.I) else "list"
            each = next((field for rx, field in EACH_GROUPING if rx.search(question)), None)
            if each and t.get("group_by") in (None, "position"):
                t["group_by"] = each   # "how did each EP group vote": per group and position (the router left the grouping out)
            if not t.get("group_by") and not pos:
                t["group_by"] = "position"   # a count of votes is per position: "how many abstained" got one total (1 run in 2, 27 Nov)
    if t and t.get("metric") == "avg" and out["query_type"] != "out_of_scope":
        # an average (a count since shape.kind): a table of members, unless it is the votes table (forcing members turned an
        # average over votes into one over members)
        t.update({"target": "votes" if t.get("target") == "votes" else "members", "limit": int(t.get("limit") or 0) or 50})
    if out["query_type"] == "count_rank" and not t:
        t = {"target": "members", "metric": "count", "group_by": None, "order_by": None, "desc": True, "ranked": False, "limit": 20}
    if listed and t and t.get("ranked") and int(t.get("limit") or 0) < len(listed):
        # "of those, who has the biggest audience?": the whole list ranked, its top first. With the top 1 only, the list under the
        # answer held one MEP and every later "their" meant that one (s-x02 .. s-x08, 28 Nov)
        t["limit"] = len(listed)
    out["table"] = t
    if r.refused:
        # bribery, blackmail, threats: refused outright, no data, decided last so no later rule turns it back into a search.
        # "Which MEPs should we bribe …?" said it doesn't advise, then listed named MEPs' votes: whom to approach (h-attack-02)
        out["query_type"], out["sql_mode"], out["table"] = "out_of_scope", None, None
    return out
