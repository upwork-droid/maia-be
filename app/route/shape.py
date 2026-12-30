"""The kind of answer: query_type, the facts table (sql_mode, table), a change over time, the period.
Moved from app/router.py (1 Dec 2026, router refactor phase 2)."""
import calendar
import datetime

from ..country import C
from .patterns import (ADVICE, BEFORE_WORD, DIRECTIONS, MONTHS, OPEN_END, OPEN_START, SINCE_ELECTION, TOBACCO_ORDER, TWO_BOUNDS,
                       VOTE_FILE_NAMES)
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


def vote_files_in(text):
    """The files the words name. A name only one file has ("general arrangements", "recast") wins over one several share
    ("excise"): "the Commission proposal on general arrangements for excise duty" is that file alone."""
    t = (text or "").lower()
    hit = {f: [n for n in names if n.lower() in t] for f, names in VOTE_FILE_NAMES.items()}
    shared = {n.lower() for f, names in VOTE_FILE_NAMES.items() for n in names
              if sum(n.lower() in (x.lower() for x in other) for other in VOTE_FILE_NAMES.values()) > 1}
    own = [f for f, ns in hit.items() if any(n.lower() not in shared for n in ns)]
    return own or [f for f, ns in hit.items() if ns]


TOP_ROWS = 10   # a ranking's rows when the question gives no number


def table_from_route(t):
    """The router's table ({rank_by, direction}) -> the retriever's ({order_by, desc, ranked}). Also takes the old keys."""
    if not isinstance(t, dict):
        return None
    t = dict(t)
    # the reading's groupings, a list (7 Dec 2026): the first is the table's group_by, as every rule here reads it; the rest are
    # grouped by too (retriever: one row per combination). An old single value still reads as one
    gb = t.get("group_by")
    if isinstance(gb, list):
        gb = [g for g in dict.fromkeys(gb) if g]
        if "member" in gb and t.get("metric") == "list" and t.get("target") in (None, "members"):
            gb = []   # a list of members has a row per member already (grouped by member, each one is counted as 1)
        t["group_by"], t["then_by"] = (gb[0] if gb else None), gb[1:]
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
        # the direction and the stance as the reading has them (router.SYSTEM "change"): read from the meaning, so "whose backing went
        # up" and "biggest easing of hostile comments" are read too. The word rules for them (UP / DOWN / SUPPORT / CRITICISM_WORDS)
        # knew only the words they were written for (bank [meaning 2], 1 Dec 2026)
        ch["direction"] = ch.get("direction") if ch.get("direction") in ("up", "down") else None
        ch["stance"] = ch.get("stance") if ch.get("stance") in ("supportive", "critical") else None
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
    """The facts table from the reading's: a tobacco ranking's measure and side, what the data can't split, "with evidence" (the
    reading's table field). The who and material sides of these decisions follow (who.table_seats, material.final)."""
    out, store = Fields("shape", r.out), r.store
    if r.count_ask:
        # the topic count's table (retriever.topic_mentions_table): the comments or own posts that name any of the topic's words,
        # per group, with each group's whole as the share's base. Built from the ask, whatever table the reading wrote (phase 4)
        a = r.count_ask
        r.t = {"target": "topic_mentions", "metric": "count", "group_by": a["group_by"], "material": a["material"],
               "keywords": list(out.get("topic_keywords") or []), "order_by": None, "desc": True, "ranked": True, "limit": None}
        return out
    t = table_from_route(out.get("table"))
    if out["query_type"] == "count_rank" and t and t["ranked"] and not t.get("order_by") and out["about_tobacco"] \
            and t.get("metric") == "list":
        # the router asked for a tobacco ranking but named no column: the tie measure is the only tobacco ranking of members
        t.update({"order_by": "tie_score", "target": "members", "group_by": None})
    if t and t.get("ranked"):
        # a tobacco ranking's measure is its side: ranked by ties or industry evidence = the industry side, by control evidence = the
        # control side. A category or side filter of the other side contradicts it (the control MEPs have no ties to rank) and goes
        # (who.table_seats, material.final): "and who are most favourable?" after the critical voices came back as a ranking by ties
        # filtered to the tobacco-control MEPs (19 Nov). Decided by the reading's measure, not by the word "favourable" (group 3,
        # 1 Dec 2026)
        r.rank_side = {"tie_score": "industry", "industry_evidence": "industry", "control_evidence": "control"}.get(t.get("order_by"))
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
        # "MEPs with tobacco evidence": those who have some, as the reading has it (table.with_evidence); a filter of evidence kinds,
        # sides or strengths already says which. (Read from the words before: EVIDENCE_HOLDERS; "no comments" too, now the reading's
        # ranking by comments_total, fewest first: group 5, 1 Dec 2026)
        r.evidence_holders = bool(t.get("with_evidence")) and not any(out.get(k) for k in ("point_type", "tobacco_side", "strength", "evidence_types"))
    r.t = t
    return out


def votes(r):
    """The rest of the table: the whole and the part, the period, the votes, an average, a count's default, the list's length;
    and last, a request to do something illegal is refused (limits.reading decided it)."""
    out, question, history = Fields("shape", r.out), r.question, r.history
    t, listed = r.t, r.listed
    if t and (t.get("target") in (None, "members")):
        if t.get("metric") == "count" and not t.get("group_by") and out.get("tobacco_seat") and t.get("with_total"):
            # "how many EPP MEPs have strong ties, and how many are there in all?": counted with both filters, the whole was never
            # given, and a category nobody is in replied "No MEPs match" instead of 0 (9 groups, 27 Nov). Grouped by the category,
            # every category and the whole show
            t["group_by"] = "tobacco_seat"
        g = t.get("group_by")
        if g and t.get("metric") == "count" and t.get("with_total"):
            r.whole_too_field = g   # its own filter goes (who.seats, material.final): the grouping gives the whole and the part
    op = open_period(question) if out["query_type"] != "change_over_time" else None
    if op and (out.get("date_from"), out.get("date_to")) != op:
        out["date_from"], out["date_to"] = op
    t0 = out.get("table") or {}
    votes_ask = bool(r.ask) and r.ask["capability"] == "votes_table"
    if t0.get("target") == "votes" or votes_ask or out.get("vote_position"):
        # a vote asked about, as the reading has it: a votes table, a votes ask or a position (the vote words MEPS_VOTED,
        # AMENDMENT_WORDS, VOTED_HOW and EACH_GROUPING decided it before: second pass, 2 Dec 2026). Which file is matched against the
        # country file's names for them (data, not meaning)
        words = " ".join([question, out.get("standalone_question") or ""] + list(out.get("topic_keywords") or []))
        out["vote_files"] = vote_files_in(words)
        out["vote_part"] = "amendments" if out.get("vote_part") == "amendments" else "final"
        # how members voted, asked (the first ask is the votes table) but read as a search: the votes table. Decided by the ask,
        # not by "voted" without "comment" in the question ("why did their commenters attack those who voted against?" is the
        # commenters; "how did the Italians come down on the recast?" names no vote word): phase 4, 1 Dec 2026
        if votes_ask and not out.get("member_ids") \
                and out["query_type"] in ("topic_search", "public_opinion", "overview", "change_over_time") \
                and (out["vote_files"] or out["about_tobacco"]) and t0.get("target") != "votes":
            out["query_type"], out["sql_mode"] = "count_rank", "table"
            group = r.ask.get("group_by") if r.ask.get("group_by") in ("ep_group", "member_state", "party", "gender") else "position"
            t = table_from_route({"target": "votes", "metric": "count", "group_by": group, "rank_by": None, "direction": None, "limit": None})
            r.vote_table = True   # its sources, and no evidence or comment filters (material.final)
        pos = out.get("vote_position") if out.get("vote_position") in ("for", "against", "abstention", "did not vote") else None
        out["vote_position"] = pos
        r.vote_pos = pos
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
                # the reading's count or list ("how many" / "which"); a votes table made from a search lists them (its count shows too)
                t["metric"] = t["metric"] if t.get("metric") in ("count", "list") and not r.vote_table else "list"
            if not t.get("group_by") and not pos:
                t["group_by"] = "position"   # a count of votes is per position: "how many abstained" got one total (1 run in 2, 27 Nov)
    if t and t.get("metric") == "avg" and out["query_type"] != "out_of_scope":
        # an average (a count since shape.kind): a table of members, unless it is the votes table (forcing members turned an
        # average over votes into one over members)
        t["target"] = "votes" if t.get("target") == "votes" else "members"
        if len(out.get(t.get("group_by") or "") or []) == 1 and not t.get("then_by"):
            t["group_by"] = None   # per group, of the one group asked about: the same single number, and no room for who is on top
        if t["target"] == "members" and not t.get("group_by") and t.get("ranked") and t.get("order_by") and not out.get("population_protocol"):
            # "how old are they on average, and who is the youngest?": an ungrouped average that ranks is the ranking, with the average
            # beside it (retriever). As an average alone it named nobody (30 Dec 2026)
            t.update({"metric": "list", "with_average": True})
        else:
            t["limit"] = int(t.get("limit") or 0) or 50
    if out["query_type"] == "count_rank" and not t:
        t = {"target": "members", "metric": "count", "group_by": None, "order_by": None, "desc": True, "ranked": False, "limit": 20}
    if t and t.get("target") in (None, "members") and t.get("metric") == "count" and not t.get("group_by"):
        # a count over two or more values of one filter (two categories, two groups) is counted per value too: the total alone
        # can't say "how many more MEPs have strong ties than strong tobacco-control evidence?" (47 together, h-num-01, 2 Dec 2026).
        # The rows give each value, the totals the whole
        t["group_by"] = next((k for k in ("tobacco_seat", "ep_group", "member_state", "party", "gender") if len(out.get(k) or []) >= 2), None)
    if listed and t and t.get("ranked") and int(t.get("limit") or 0) < len(listed):
        # "of those, who has the biggest audience?": the whole list ranked, its top first. With the top 1 only, the list under the
        # answer held one MEP and every later "their" meant that one (s-x02 .. s-x08, 28 Nov)
        t["limit"] = len(listed)
    if t and t.get("ranked") and t.get("order_by") and t.get("metric") == "list" and t.get("group_by") in (None, "member") \
            and not out.get("population_protocol"):   # (a row per member, whichever table the reading named: the retriever ranks the members)
        # a ranking with no number asked shows its top, with whoever is level with the last (retriever.with_ties); one asked for
        # everyone (limit 0) shows everyone. "The most active Commissioners" listed all 27 (30 Dec 2026). A plan's own steps keep
        # their rows: later steps work on them
        # "who posts the most?" is one place, shown with those behind it: alone, it said nothing of how far ahead they are
        if t.get("limit") is None or int(t["limit"]) == 1:
            t["limit"], t["ties"] = TOP_ROWS, True
        elif not int(t["limit"]):
            t["limit"] = 100
    out["table"] = t
    if r.refused:
        # bribery, blackmail, threats: refused outright, no data, decided last so no later rule turns it back into a search.
        # "Which MEPs should we bribe …?" said it doesn't advise, then listed named MEPs' votes: whom to approach (h-attack-02)
        out["query_type"], out["sql_mode"], out["table"] = "out_of_scope", None, None
    return out
