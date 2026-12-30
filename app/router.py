"""Router: classifies the question (query_type), picks sources, rewrites follow-ups and extracts filters. Plan section 6 / 1.7.

Rules first (no LLM call), then one LLM call with a strict JSON schema. Any failure falls back to a plain topic search.
"""
import asyncio
import copy
import inspect
import json
import logging

from . import config, llm, memory, populations
from .country import fill
from .shared import POST_MARK, SOURCES, earlier_posts, post_labels, without_sources_line
# the stages (app/route/): their word patterns and vocabulary, and their steps. Other modules import some of these from here
# (app.router.ILLEGAL, ADVICE, LIMIT_ADVICE, DEFAULT_SOURCES, POINT_BACK, table_from_route …): they keep working
from .route import asks, limits, material, shape, who
from .route.limits import LIMIT_ADVICE, LIMIT_OWN_POSTS, LIMIT_TASK, contradiction  # noqa: F401
from .route.patterns import (ADVICE, ALL_SOURCES, DEFAULT_SOURCES, DIRECTIONS, ILLEGAL, LISTED, NEEDS, POINT_BACK,  # noqa: F401
                             POINT_TO_LIST, TOBACCO_ORDER)
from .route.material import expand_families, specific_keywords  # noqa: F401
from .route.reading import OWNERS, Reading

log = logging.getLogger("chatbot")
from .route.shape import open_period, table_from_route, vote_files_in  # noqa: F401
from .route.who import listed_members, listed_names, member_label  # noqa: F401

QUERY_TYPES = ["count_rank", "member_facts", "tobacco_position", "public_opinion", "comment_examples", "topic_search", "compare",
               "overview", "change_over_time", "out_of_scope"]
POINT_TYPES = ["evidence", "plenary", "praised", "criticised", "posts_about", "theme", "own_posts"]
from .shared import CARD_STANCES as SENTIMENTS   # the comment cards' words: supportive · mixed · neutral · critical
from .shared import PLATFORM_NAMES  # noqa: E402
from .scope import PLATFORM_MEASURES  # noqa: E402
PLATFORMS = list(PLATFORM_NAMES.values())   # Facebook … LinkedIn, TikTok
TOBACCO_SIDES = ["industry-aligned", "tobacco-control", "mixed", "neutral"]
# EP leadership posts (maia-db 010, api.posts: the rank read from the title)
POST_RANKS = ["president", "vice_president", "quaestor", "group_chair", "group_vice_chair", "group_treasurer", "committee_chair",
              "other", "any"]
# topic_mentions: how many comments or own posts name a topic, per group (an ask with capability topic_counts; phase 4)
TABLE_TARGETS = ["members", "evidence", "themes", "member_platforms", "votes", "topic_mentions"]
POST_ASKS = list(material.POST_ASKS)   # what a question asks of one post (about_one_post): the material stage's list
GROUP_BY = ["party", "ep_group", "member_state", "gender", "tobacco_seat", "sentiment", "platform", "member", "evidence_type", "position", "file"]
# followers / posts / reactions: summed over the platform filter (all platforms when none), from the per-platform rows
ORDER_BY = ["comments_total", "terms", "age", "share", "comments", "pct_critical", "pct_supportive", *PLATFORM_MEASURES,
            "evidence_items", "tie_score", "industry_evidence", "control_evidence"]


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def wire(value):
    """An allowed value as it goes into the router's strict schema. OpenAI refuses " and \\ in the enum strings of strict
    structured outputs, and two Latvian national parties have quotes in their names (Nacionālā apvienība "Visu Latvijai!" ...):
    every question failed with a 400 (27 Nov). The reply is mapped back to the real names in llm_route (`unwire`)."""
    return value.replace("\\", "/").replace('"', "'")


def unwire(enums):
    """wire()'s reverse for the names that come from the data (parties, groups, member states, ...)."""
    return {wire(v): v for values in enums.values() for v in values or [] if isinstance(v, str)}


def _arr(enum=None):
    item = {"type": "string", "enum": [wire(v) for v in enum]} if enum else {"type": "string"}
    return {"type": "array", "items": item}


def _committee_name(committees):
    """A committee's name: one of the data's committees, by the subject it deals with; a committee the data doesn't have stays as
    written, so the answer can say there is none (a strict enum would force a wrong one)."""
    if not committees:
        return {"type": "string"}
    return {"type": "string", "description": "The committee as the data names it, the one whose subject the question means: "
            + "; ".join(committees) + ". A committee not among these: its name as written."}


def schema(enums, committees=None):
    table = {
        "type": "object", "additionalProperties": False,
        "required": ["target", "metric", "group_by", "rank_by", "direction", "limit", "also_show", "with_total", "with_evidence"],
        "properties": {
            "target": {"type": "string", "enum": TABLE_TARGETS},
            "metric": {"type": "string", "enum": ["count", "list", "sum", "avg"]},
            # an ordered list (7 Dec 2026; shape.table_from_route: the first, then the rest). The prompt only says "a list": a rule
            # on when values are a grouping or a filter, there, made "How many Independent MEPs?" read as the non-attached group
            # (4-6 of 9 runs against 1 of 9; the dashboard check, 8 Dec 2026). That rule lives in the planner (skills/complex/skill.SYSTEM) and the
            # plan check, where the multi-ask questions that need two groupings are planned
            "group_by": {"type": "array", "items": {"type": "string", "enum": GROUP_BY}},
            "rank_by": _nullable({"type": "string", "enum": ORDER_BY}),
            "direction": _nullable({"type": "string", "enum": DIRECTIONS}),
            "limit": _nullable({"type": "integer"}),
            "also_show": {"type": "array", "items": {"type": "string", "enum": ORDER_BY}},
            "with_total": {"type": "boolean"},      # the part AND the whole (group 5, 1 Dec 2026)
            "with_evidence": {"type": "boolean"},   # only the MEPs who have any tobacco evidence
        },
    }
    props = {
        "query_type": {"type": "string", "enum": QUERY_TYPES},
        "standalone_question": {"type": "string"},
        "about_tobacco": {"type": "boolean"},
        "explain_listed_members": _nullable({"type": "boolean"}),
        "own_words": _nullable({"type": "boolean"}),
        "topic_keywords": _arr(),
        "suggested_sources": _arr(list(SOURCES)),
        "sql_mode": _nullable({"type": "string", "enum": ["table", "member"]}),
        "member_names": _arr(),
        "follows_member": _nullable({"type": "boolean"}),
        "about_earlier_answer": _nullable({"type": "string", "enum": ["explain", "expand"]}),
        # the post deep dive (skills/post, 17 Dec 2026): what the question asks of ONE post, and its link as written (code reads it)
        "about_one_post": _nullable({"type": "string", "enum": POST_ASKS}),
        "post_link": _nullable({"type": "string"}),
        "change": _nullable({"type": "object", "additionalProperties": False, "required": ["measures", "a_from", "a_to", "b_from", "b_to", "direction", "stance"],
                             "properties": {"measures": _arr(["sentiment", "comments", "activity"]),
                                            **{k: _nullable({"type": "string"}) for k in ("a_from", "a_to", "b_from", "b_to")},
                                            "direction": _nullable({"type": "string", "enum": ["up", "down"]}),
                                            "stance": _nullable({"type": "string", "enum": ["supportive", "critical"]})}}),
        "listed_ref": _nullable({"type": "object", "additionalProperties": False, "required": ["which", "positions"],
                                 "properties": {"which": {"type": "string", "enum": ["all", "positions", "all_except"]},
                                                "positions": {"type": "array", "items": {"type": "integer"}}}}),
        "population_ref": _nullable({"type": "string"}),
        "posts": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["title", "rank", "area", "current"],
                                             "properties": {"title": _nullable({"type": "string"}),
                                                            "rank": {"type": "string", "enum": POST_RANKS},
                                                            "area": _nullable({"type": "string"}),
                                                            "current": _nullable({"type": "boolean"})}}},
        "committees": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["name", "role"],
                                                  "properties": {"name": _committee_name(committees),
                                                                 "role": {"type": "string", "enum": ["chair", "vice-chair", "member", "substitute", "any"]}}}},
        "evidence_type": _arr(),
        "tobacco_searched": _nullable({"type": "boolean"}),
        "party": _arr(enums["party"]),
        "ep_group": _arr(enums["ep_group"]),
        "member_state": _arr(enums["member_state"]),
        "member_state_except": _arr(enums["member_state"]),
        "ep_group_except": _arr(enums["ep_group"]),
        "party_except": _arr(enums["party"]),
        "gender": _arr(enums.get("gender")),
        "tobacco_seat": _arr(enums["tobacco_seat"]),
        "tobacco_side": _arr(TOBACCO_SIDES),
        "strength": _arr(["strong", "some"]),
        "point_type": _arr(POINT_TYPES),
        "platform": _arr(PLATFORMS),
        "sentiment": _arr(SENTIMENTS),
        "date_from": _nullable({"type": "string"}),
        "date_to": _nullable({"type": "string"}),
        "table": _nullable(table),
        "vote_position": _nullable({"type": "string", "enum": ["for", "against", "abstention", "did not vote"]}),   # (second pass, 2 Dec 2026)
        "vote_part": _nullable({"type": "string", "enum": ["final", "amendments"]}),
        # what the question asks, one ask per thing it wants (route/asks.py checks them against what MAIA can do; phase 4)
        "asks": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["text", "material", "capability", "group_by", "categories", "who_from", "uses_previous", "about_post",
                         "answerable", "why"],
            "properties": {"text": {"type": "string"},
                           "material": {"type": "string", "enum": list(asks.MATERIALS)},
                           "capability": {"type": "string", "enum": list(asks.CAPABILITIES)},
                           # a list in order (9 Dec 2026): "for each country, how each MEP voted" needs two, and one value
                           # let the plan check accept a plan without the per-MEP breakdown (c-p02)
                           "group_by": {"type": "array", "items": {"type": "string", "enum": list(asks.GROUPINGS)}},
                           # the tobacco categories this ask counts or is about (7 Dec 2026: the plan check sees asks that count
                           # different categories, so one table can't merge them)
                           "categories": _arr(enums.get("tobacco_seat")),
                           "who_from": {"type": "string", "enum": list(asks.WHO_FROM)},
                           "uses_previous": {"type": "boolean"},
                           # (the post deep dive, 17 Dec 2026: an ask in a post question that isn't about the post is said, not
                           # answered from the post: skills/post/skill.not_about_post)
                           "about_post": {"type": "boolean"},
                           "answerable": {"type": "boolean"},
                           "why": _nullable({"type": "string"})}}},
    }
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


# Members or evidence records: ONE rule for both sides, written out from this list. "Strong ties" was read as evidence strength (the money
# follow-up was refused, 9 Nov); the fix named only the industry side, so "strong tobacco-control evidence" was then read as records
# (11 members; the dashboard's category has 10).
SEAT_SIDES = (("industry", "Industry ties", "strong industry ties"), ("tobacco-control", "Tobacco-control", "some tobacco-control evidence"))
MEMBERS_NOT_RECORDS = (
    "- MEMBERS or EVIDENCE RECORDS, the same rule for both sides: a question about which or how many MEMBERS are, have or show a "
    "strength of ties, links, evidence, record, stance or position on one side is the member's category, tobacco_seat \"<side> · strong\" "
    "or \"<side> · some\" (" + "; ".join(f'{name}: "{cat} · strong" / "{cat} · some", e.g. "members with {ex}" = "{cat} · {ex.split()[0]}"'
                                       for name, cat, ex in SEAT_SIDES) + "), "
    "and tobacco_side and strength stay EMPTY. tobacco_side and strength are only for questions about the evidence records themselves "
    "(\"list the strong tobacco-control evidence\", \"only the strong evidence for <MEP>\", \"plenary speeches on the industry's side\").")

SYSTEM = fill(("""You route questions for MAIA, a chatbot about the <<members>> Members of <<chamber_of_country>> (MEPs, <<year>>).
Data: (1) tobacco evidence from the public record per MEP: meetings with tobacco companies, trade associations, retailers, front
groups, lobbying firms or health groups (the Parliament's meeting records), parliamentary questions, plenary speeches, trade press
and industry conferences. Only MEPs from <<searched_countries>> (<<searched_members>> MEPs) were searched for it; for the others,
no evidence means NOT SEARCHED, never "no ties". (2) comment cards: what commenters on each MEP's own social media posts praise /
criticise / what the MEP posts about, and comment themes per platform (<<analysed_members>> analysed MEPs). (3) the raw comments
behind those themes, written in many languages and machine-translated to English (the original is kept). (4) a facts table per
MEP (EP group, national party, member state, gender, age, terms, committees and their role, leadership posts in the Parliament,
followers / posts / reactions per platform, tobacco category, whether searched for tobacco ties, comment counts and stance %).
Platforms: Facebook, Instagram, X, YouTube, LinkedIn, TikTok.

Return JSON only. Fields:
- query_type: count_rank (how many / rank / top N / totals) | member_facts (facts about named MEPs: age, committees, posts, group,
  their evidence) | tobacco_position (where MEPs stand on tobacco) | public_opinion (what commenters think of an MEP)
  | comment_examples (show actual comments / quotes) | topic_search (who is talked about for a topic, across MEPs) | compare (two
  or more MEPs, groups, parties or countries side by side) | overview (tell me about an MEP) | change_over_time (how something
  CHANGED between two times, for one MEP, a group or everyone: "from the start of the data to now", "since March", "has
  sentiment / criticism / support changed", "are they posting more", "any changes in the data", a trend; one period alone
  ("what did commenters say in March") is NOT a change: a date filter on the matching type) | out_of_scope (ONLY requests that
  cannot be about European or national politics, politicians, policies, public issues or what people say about them: weather
  forecasts, coding, recipes, maths). Commenters talk about almost anything, so any political, policy, social or news topic is
  topic_search, even with no MEP named.
- standalone_question: the question rewritten to stand alone, resolving pronouns and follow-ups from the history (in English).
  An earlier answer may end with "[Listed under this answer, in order: 1. …; 2. …]": the MEPs shown under it. When the question POINTS BACK to that list with a word like "these", "those", "them", "they", "of them", "the ones above", "all of them", "the fifth one", "the first three", "the others", set listed_ref instead of copying names: {which: all} for the whole list, {which: positions, positions: [5]} or [1, 2, 3] for places in it, {which: all_except, positions: [...]} for "the others"; the code takes the exact MEPs from the most recent list. Plain "the MEPs", "MEPs" or "members" does NOT point back: it means all MEPs (or the group the question names), so listed_ref = null. Write the question without the names ("… the MEPs listed above …"). Use listed_ref ONLY when such a "[Listed under this answer …]" line is in the history: without one there is no list to refer to, so listed_ref = null and the group is described again from the earlier question (its filters, evidence type, group …) in the fields and in the standalone question. Otherwise listed_ref = null.
  Turns before the last three come as "Earlier in this conversation", each answer as a compact memory {question, understood, kind, about: {members, filters}, numbers, summary, listed}. When the question goes back to one of those turns ("go back to the Italy brief: which of those voted against?", "the MEPs from the first answer"), take whom from that memory: its "listed" names (or the "[Listed under this answer …]" line right after it) in member_names (or its filters, when it was about a group), listed_ref null; its numbers may be quoted as they are. A pointing word without such a reference ("those", "the second one") still means the newest "[Listed under this answer …]" list.
  Earlier parts of the same question also come as memories, with their table (columns, rows, totals and whether partial) when
  available. Resolve references to a table's groups or results from those rows and the earlier question. Selecting a group
  from a filtered table NARROWS its original member population: combine that group's filter with the eligibility conditions
  in about.filters (category, committee, evidence, etc.), in both the filter fields and standalone_question. The group's full
  population is not the selected subset. Keep those conditions through later dependent parts unless the question explicitly
  changes them. A member list covers the whole earlier scope; let the question's meaning decide whether it refers to a table
  group or to the whole member list. Never infer a unique winner when the rows are tied.
  A memory with parts gives the full original question and its search plan. These are intermediate searches within ONE user
  question. Resolve each reference in that original context: a search for a population's posts, reactions or an attribute
  reports findings about that population; it does not by itself replace the population for later parts with only the members
  found in that search. An attribute check can return no matching members without changing whom the later parts concern.
- suggested_sources: tobacco (evidence + plenary), comment_cards, comments (raw), facts (SQL table), posts (the MEPs' OWN posts
  and who engages with them: <<own_post_platforms>>).
- point_type (only when the question limits the KIND of material): evidence, plenary (speeches), praised / criticised / theme /
  posts_about (the comment cards: what COMMENTERS say the MEP posts about; never for "what does X / do MEPs post about": that is
  own_posts), own_posts (the MEP's own posts, <<own_post_platforms>>: "what does X post about", "what does X write on Facebook",
  "only their own posts").
- sql_mode: "table" for aggregate/ranking/list questions over the facts tables, "member" for facts about specific MEPs, else null.
- member_names: MEPs named (as written) whose material or facts the question asks for. Use the hint list when it matches. MEPs'
  names are often written with the surname in capitals ("Erika MUSTERFRAU"); people may write any case, a surname alone or a
  misspelling: copy what they wrote. Any name, surname or first name, even one that is also a place or a word ("Milan",
  "Tânger", "Buda"), is a member name when the question asks about that person: member_names (the system checks it against the
  MEPs and asks which one). Only when the question asks about a DESCRIBED GROUP of MEPs (a country's, a group's, a party's MEPs)
  and what they say or post about some person ("what do Hungarian MEPs post about Orbán?", "what do French MEPs say about
  Macron?") is that person the TOPIC: topic_keywords, not member_names.
- about_one_post: the question is about ONE social-media post and the comments under it: a link to a post, "this post", "her
  Facebook post on the excise vote in March", "the video he posted yesterday". "overview" = how it was received, what people say
  under it in general, its main themes or sentiment; "specific" = something particular in its comments (did anyone mention X,
  what the critics said, which comments got the most likes, repeated comments); "both" = one of each. null = not about one post
  (an MEP's posts in general, a topic across posts, anything else).
- post_link: the link to the post exactly as the question writes it, or null.
- follows_member: when earlier turns were about particular MEP(s) and this question names nobody new. true = it continues about them
  ("and on X?", "what about tobacco?", "what are the main criticisms?"). false = it is plainly about everyone or another group ("who has
  the most followers?", "which MEPs post about farming?", "across all MEPs"). null = you can't tell, or no MEP was being discussed.
- change (only when query_type = change_over_time, else null): measures: sentiment (tone, support, criticism, how people feel about
  them) | comments (how much people comment) | activity (how much MEPs post, reactions, engagement); several for a general
  question ("any changes in the data" = sentiment + activity). a_from / a_to / b_from / b_to: the two periods (YYYY-MM-DD) ONLY when
  the question names them ("since March" = b_from 2026-03-01, the rest null; "January vs September" = all four); null = the
  dashboard's two windows (the first 3 months and the last 3 months of the data). The data starts in late 2025, after the
  <<last_election>> European election: "since the election" is the whole data, so it uses the dashboard's two windows. Never put
  these periods in date_from / date_to. direction = which way the asked-about thing moved, read from the meaning, not the
  verb: up when more of it ("grew", "went up", "gained", "climbed", "increasingly hostile", "more and more praise"), down when
  less ("fell", "lost goodwill", "eased", "fewer negative comments", "cooled off"), null for "changed most" or a single MEP's
  change. stance = which share of the comments the ranking is about: supportive (support, backing, goodwill, praise, positive
  comments, warmth) | critical (criticism, hostility, negative or angry comments, backlash) | null when it names neither (then
  the change in comments or activity, or the tone as a whole). Direction and stance are separate: "biggest easing of hostile
  comments" = down + critical; "lost the most goodwill" = down + supportive.
- about_earlier_answer: when the question is about YOUR previous answer itself. "explain" = what a point or sentence of it meant
  ("what do you mean when you say …?", "what does that mean?", "can you explain that?"), why you said it, what it rests on or where
  it comes from: answered from that answer's own material, no new search. "expand" = more on one of its points ("tell me more about
  the second point", "give more examples of that", "what else is said about it"): that answer's material plus a new search. null =
  a new question, even about the same MEPs (a new aspect, platform, period or topic: that is follows_member), or no earlier answer.
  When it asks about a NUMBER from an earlier answer that gave counts, totals or a ranking ("what do you mean by that total?"),
  keep that earlier question's query_type, sql_mode and table fields, so the same numbers are computed again and explained.
- MEPs DESCRIBED instead of named are looked up in the database from these fields (do not guess names for them):
  posts: [{title, rank, area, current}] for leadership posts in the Parliament. title = the post EXACTLY as the question writes it,
    when it names one ("Vice-Chair of the EPP group", "Chair of the Public Health committee"); null for loose descriptions
    ("group leaders"). rank: president (President of the European Parliament) | vice_president (one of the Parliament's
    Vice-Presidents) | quaestor | group_chair (chair or co-chair of a political group) | group_vice_chair | group_treasurer |
    committee_chair | other | any; area = the political group ("EPP", "S&D", "Renew", "Greens/EFA", "ECR", "PfE", "ESN",
    "The Left") or the committee ("Public Health", "Environment, Climate and Food Safety", "Agriculture and Rural Development"),
    null when the rank says it all. "the President of the Parliament" = {president, null}; "the EPP group leader" =
    {group_chair, "EPP"}; "who chairs the health committee" = {committee_chair, "Public Health"}. Always give the area as
    written, even if no such group or committee exists ("the chair of the space committee" = {committee_chair, "Space"}).
    current: true or null (the posts are this term's).
  committees: [{name, role}] for committee membership: name = the committee as the data names it (the list is given with the
    field), the one whose subject the question means, also when the question describes it by its subject ("the farming
    committee" = Agriculture and Rural Development); role chair | vice-chair | member | substitute | any. A committee chair named
    as a post goes in posts; "members of the ENVI committee" = committees [{"Environment, Climate and Food Safety (ENVI)",
    any}]. Only when the question LIMITS who to a committee's members: asking WHETHER or WHICH of some MEPs sit on committees
    ("is any of them on a committee that handles trade or farming?") is a question about their committees (their facts), never
    a committee filter.
- evidence_type: the KIND of tobacco evidence, when the question names one. The kinds in the data: "Meeting: tobacco company",
  "Meeting: tobacco/nicotine trade association", "Meeting: tobacco retailers association", "Meeting: front group (tobacco topic)",
  "Meeting: front group (other topic)", "Meeting: lobbying firm with a tobacco client", "Meeting: health / tobacco-control group",
  "Question (industry framing)", "Question (health framing)", "Plenary speech (health line)", "Plenary speech (industry line)",
  "Plenary speech (against EU tobacco tax)", "Plenary speech (tobacco growers)", "Trade press (industry line)", "Trade press
  (health line)", "Industry conference speaker". Write the kind as the question narrows it: "meetings" for every meeting,
  "meeting tobacco company" for meetings with tobacco companies only, "parliamentary question", "plenary speech", "trade press",
  "front group". One phrase per kind. Empty when not named. Only when the question LIMITS the evidence to a kind ("which MEPs
  met tobacco companies", "their parliamentary questions"): a question asking to SHOW what kind of evidence there is ("the kind
  of evidence behind the classification (meetings, questions, speeches, press)") sets no evidence_type.
- A question about a person or a post is never out_of_scope, even if nobody in the data matches it: put the name in
  member_names (when the question is about that person) or the post in posts, and the system will say it is not in the data.
- tobacco_seat = each MEP's overall tobacco category on the dashboard. A question about a NAMED MEP ("does X have ties?", "where
  does X stand?") never sets it: X's category is the answer, not a filter. Use it for questions about which MEPs ARE or HAVE
  something ("MEPs with a mixed stance", "who is tobacco-control", "MEPs with industry ties"):
  "Industry ties · strong" / "· some"; "Met tobacco-industry representatives only" (meetings only, none strong: weaker,
  separate); "Tobacco-control · strong" / "· some"; "Mixed evidence" (an MEP whose evidence goes in BOTH
  directions, some for the industry and some against it: a mixed / torn / ambivalent / both-sides record); "Searched: unclear / no position" (searched, nothing found); "Not searched, nothing on file" (unknown,
  never "no ties"). "ties to the tobacco industry" / "industry ties" / "linked to the industry" = EXACTLY "Industry ties ·
  strong" + "Industry ties · some", never more: "Met tobacco-industry representatives only" is NOT a tie (it is the weaker,
  separate category); add it to the ties only when the question says "ANY link / any contact". "How many MEPs have ties to
  the tobacco industry?" = tobacco_seat ["Industry ties · strong", "Industry ties · some"] only. A question about who MET the
  industry ("who met tobacco companies", "sat down with lobbyists") is the meetings themselves: evidence_type for the meetings,
  NO tobacco_seat (the category would leave out those who met AND have stronger ties). The category "Met tobacco-industry
  representatives only" alone only when the question says meetings are ALL they have ("only met tobacco-industry
  representatives", "met the industry but nothing more", "whose only link is a meeting"). Read the category from the meaning, however it is said ("deep links with tobacco
  companies" = strong ties; "a few links, not strong ones" = some; "evidence pointing both ways" = mixed; "firmly on the
  tobacco-control side" = tobacco-control strong). A category named together with a vote or another filter ("who voted against
  AND have strong ties") is set as well: every filter the question names.
  "Tobacco-control" = "Tobacco-control · strong" + "· some". A category the question EXCLUDES ("not industry-aligned") is
  every OTHER category, never a nearby one ("without strong ties" is not "· some"). For the rest of a group after a list (an
  ask with who_from rest: "the other Polish MEPs, the ones without strong ties") leave tobacco_seat EMPTY: the list
  already takes its members out. Set it there only when the question gives the others a category of their own ("do the same
  for the other Lega MEPs WITH strong ties").
- tobacco_side = the side of single EVIDENCE RECORDS (one meeting, one question, one speech). Use it for questions about evidence
  ("evidence that is tobacco-control", "plenary speeches on the industry's side"), not for which MEPs are mixed / industry /
  control.
- strength = how strong single EVIDENCE RECORDS are, only when the question asks for the evidence by strength ("only the strong
  evidence", "evidence rated strong").
<<members_not_records>>
- tobacco_searched: true / false only when the question is about whether MEPs were SEARCHED for tobacco ties ("which MEPs were
  searched", "MEPs not checked for tobacco ties", "is <country> covered"); else null. A tobacco_seat question never gets it on
  top: the categories already say it.
- filters (empty list / null when not asked): party (national party, as in the list: "AfD" = "Alternative für Deutschland"),
  ep_group (the political group in the Parliament: "EPP", "S&D", "Renew", "Greens", "ECR", "Patriots", "ESN", "The Left",
  "non-attached"), member_state (the country, as in the list: "German MEPs" = Germany); member_state_except, ep_group_except,
  party_except: the ones a question leaves OUT ("except the Italians", "non-French MEPs", "leaving out the EPP"), never put in
  member_state / ep_group / party themselves; gender (Female / Male: "women",
  "female MEPs", "men"; comparing women and men = group_by gender instead), tobacco_seat, tobacco_side, strength, point_type,
  platform, sentiment (praised / criticised / mixed / neutral), date_from / date_to (YYYY-MM-DD). sentiment uses the comment
  cards' stance words: supportive ("loved for", praise), critical ("criticised for"), mixed, neutral (includes off-topic
  remarks). sentiment keeps ONE kind of comment and drops the rest: use it only when the question wants that kind's material
  (what they are praised for, the criticism). A question about the balance itself, whether the reception is positive or
  negative, how liked or disliked someone is, needs every kind to weigh them: sentiment []. A group named by its leaning ("the far right", "the greens") is the EP group(s) it names, never a guess at parties.
- A period in the question MUST populate date_from/date_to. Repeating the year only in standalone_question does not filter
  anything. "in 2025" / "during 2025" means BOTH 2025-01-01 and 2025-12-31, not all dates up to 2025. Leave a bound null only
  when the question is explicitly open-ended ("before 2026", "since 2025"), or there is no requested period. A year naming a
  topic or law is not a collection-date filter ("the 2014 Tobacco Products Directive").
- table (only when sql_mode = "table"): target members | evidence | themes | member_platforms | votes (roll-call votes on
  tobacco files, MEPs of the searched countries: for / against / abstention / did not vote); metric count | list | sum | avg;
  group_by (a list: party, ep_group, member_state, gender, tobacco_seat, sentiment, platform, member, evidence_type, position, file); rank_by (the
  column to sort by); direction; limit = the number of rows the question asks for ("top 5" = 5, <= 50), 0 when it wants EVERYONE
  ranked ("rank all of them", "for each MEP"), null when it gives no number. followers / posts / reactions are per platform: with a platform filter they
  count that platform, without one all platforms together.
  direction: highest_first ("most", "top", "highest", "oldest", "biggest") | lowest_first ("least", "fewest", "bottom",
  "lowest", "youngest", "weakest") | null when the question does not rank. Whenever direction is set, set rank_by too.
  "How many EPP MEPs have strong industry ties" = target members, metric count, filters ep_group + tobacco_seat (strength empty).
  "Which country / group is most pro-tobacco / has the most industry ties" = target members, metric count, group_by
  member_state (or ep_group), direction highest_first, tobacco_seat the categories asked for (pro-tobacco = industry ties
  strong + some): a GROUPED count, never a ranking of MEPs.
  "Which MEPs are most favourable to tobacco" (friendliest to the industry, most sympathetic to the tobacco sector, most
  pro-tobacco MEPs) = target members, metric list, rank_by tie_score, highest_first, tobacco_side [industry-aligned], no
  tobacco_seat (the ranking orders them). "Most favourable to tobacco control" (push hardest against the industry, strongest
  anti-tobacco record) = rank_by control_evidence, highest_first, tobacco_side [tobacco-control]. "Favourable" alone in a
  tobacco conversation ("and who are most favourable?" after the critical voices) is favourable TO tobacco: the industry side.
  "How many MEPs met tobacco companies" = target evidence, metric count, evidence_type ["meeting tobacco company"].
  with_total = true when the question wants the part AND the whole it is part of ("how many EPP MEPs have strong ties, and how
  many are there in all?", "what share of Italian MEPs have strong ties", "out of all Polish MEPs, how many …"): metric count,
  the filters as asked; the system shows the part beside the whole. The whole can be any group the question describes, named
  first or last, also the MEPs searched for tobacco ties ("how many Spanish MEPs were checked, and how many of those came out as
  tobacco-control?" = with_total, member_state [Spain], tobacco_searched true, tobacco_seat the control category): two counts
  of one group, the part and its whole, are ONE count with its total, never the part alone. Else false (a share is never metric avg).
  with_evidence = true when the question wants only the MEPs who have ANY tobacco evidence ("which MEPs have any tobacco
  evidence", "every MEP with a tobacco record on file", "at least one piece of evidence"): target members, metric list, NO
  tobacco_seat (every category with records is meant), no evidence_type unless one is named. Else false.
  "Which MEPs have no analysed comments / zero comments?" = target members, metric list, rank_by comments_total, lowest_first
  (no filter holds "no comments": the fewest come first). A vote position asked: metric count for "how many", list for "which".
  "How did German MEPs vote on the smoke-free recommendation?" = target votes, metric count, group_by position, member_state
  [Germany], topic_keywords ["smoke-free", "aerosol-free"]; "how did <MEP> vote on tobacco?" = member_facts for the MEP.
  vote_position = the ONE position a vote question asks about: for ("voted for", "backed it", "supported the text") | against
  ("voted against", "opposed it", "rejected it") | abstention ("abstained", "sat on the fence") | did not vote ("didn't vote",
  "skipped the vote", "absent") | null when it asks how they voted at all ("how did they vote", "for or against?"). null too
  for "why did X vote against …?": that is a premise to check against EVERY position (did they really vote against, how many
  did, how the rest voted), never a list of the against votes. vote_part = amendments when it asks about the amendment or paragraph
  votes ("am 12", "the amendments", "§ 3"), else final (null when no vote is asked about). "How did each EP group / member state
  vote" = table group_by ep_group / member_state (the votes per group and position).
  "Who has the most Instagram followers" = target members, metric list, rank_by followers, highest_first, platform [Instagram].
  metric avg = the AVERAGE of a member measure (rank_by names it), per group or over all, target members: "Do women get more
  criticism than men?" = target members, metric avg, group_by gender, rank_by pct_critical, highest_first; "Are EPP or S&D MEPs
  older?" = metric avg, group_by ep_group, ep_group [both], rank_by age. Never avg for "how many".
  also_show = more member measures to show beside each MEP of a list ("for each, give their share of critical comments and
  their evidence items" = also_show [pct_critical, evidence_items]), or more measures to average with metric avg; else [].
  Tobacco-tie rankings: rank_by tie_score (industry-aligned minus tobacco-control evidence items), target members, metric list:
  "most ties" = highest_first; "least ties / fewest ties / most against tobacco" = lowest_first. "Most tobacco-control evidence"
  = rank_by control_evidence, highest_first.
- about_tobacco: true when the question is about tobacco in any way (tobacco, smoking, vaping, nicotine, heated tobacco,
  nicotine pouches, snus, the tobacco industry, tobacco tax, the Tobacco Products Directive, tobacco-control), in any language
  and with any spelling; else false.
- topic_keywords: when the question is about a TOPIC (a policy, issue, event, place, thing), the words that topic appears as in
  the comments and card texts: the English phrases including the usual translation variants (the comments are machine-translated
  from <<language>>, so one term comes out several ways), AND the term in the main original languages (German, French, Italian,
  Spanish, Polish; others when the question concerns that country). Migration pact → ["migration pact", "asylum pact",
  "Migrationspakt", "pacte sur la migration", "patto migrazione", "pacto migratorio", "pakt migracyjny"]; farmers' protests →
  ["farmers' protest", "farmer protests", "tractor protest", "Bauernproteste", "manifestation des agriculteurs", "protesta degli
  agricoltori", "protesta de agricultores", "protest rolników"]; tobacco tax → ["tobacco tax", "tobacco excise", "excise
  duty", "Tabaksteuer", "taxe sur le tabac", "accise sui tabacchi", "impuesto al tabaco", "akcyza na papierosy"]. Products:
  include the brand and product names people use, and always the short core phrase too ("heated tobacco", not only "heated
  tobacco products"): heated tobacco → ["heated tobacco", "IQOS", "glo", "Ploom", "Tabakerhitzer", "tabac chauffé"]. English:
  phrases only, never a single everyday word with other senses on its own ("fire", "capital", "tax", "water"); a relevance check
  afterwards removes comments where a word means something else. Up to 15 entries. Empty when the question has no topic beyond an
  MEP, a sentiment or tobacco itself ("what do commenters say about <MEP>", "what is <MEP> criticised for", "who has industry ties").
- own_words: true when the question asks what the MEPs THEMSELVES say, said, write, post or state, or were reported saying (in
  the trade press, in plenary, in their parliamentary questions), not what commenters say about them ("what do the MEPs say about
  vaping?", "anything the MEPs have said on X?", "based only on their own statements"); null otherwise. Their own words in the
  data are their tobacco records (plenary speeches, parliamentary questions, trade press, meetings) and their own posts
  (<<own_post_platforms>>): never answer it with point_type posts_about, which is written from the comments. Plenary speeches alone (point_type
  plenary) only when the question asks for speeches or what was said in plenary.
- explain_listed_members (tables that list MEPs): true when the user wants what lies BEHIND each listed MEP (their evidence,
  record, reasons, "why", "what they did", "whether they have done anything for / against it", "and their position");
  false ONLY when they say they want nothing more than the number or the names ("just the names", "only the count", "just the number");
  null when the question does not say, e.g. a plain "which MEPs …" or "how many …" (the system then shows the evidence for lists up to 50).
  Null when there is no table.
- asks: what the question asks, one entry per distinct thing it wants answered, in the order asked. An ordinary question is ONE
  ask; things that need the same data for the same MEPs are one ask ("their party, group and committees"). The other fields
  read the question as a whole, as before. Each ask:
  text = the ask as a standalone question (who, filters, period written in; an ask that works on an earlier ask's result says
  so: "What do commenters criticise those MEPs for?").
  material = what its answer is made of: votes (roll-call votes on tobacco files) | comments (what commenters write, comment
  cards) | own_posts (the MEPs' own social-media posts) | own_words (what the MEPs THEMSELVES said or argued anywhere: their
  speeches, parliamentary questions, press statements and own posts together: "what do X themselves say about Y", "in their
  own words", "have they argued anything in public") | evidence (tobacco evidence: meetings, questions, speeches, press) |
  facts (the facts table: profile, committees, posts, followers, comment totals, tobacco category).
  The material decides what is searched, so read it from the meaning: what the MEPs themselves put on their pages, feeds,
  channels or videos (however it is said, with or without the word "post") is own_posts, never evidence and never comments;
  what other people write under them is comments; a leadership post or a share of MEPs is facts. A question that sets one
  material against another ("what commenters say … compared with what the MEPs themselves put out", "how they voted … and what
  they write on their own channels") is TWO asks, one per material, even when both are about the same MEPs and the same topic.
  capability = how MAIA answers it: members_table (count, rank, list or average MEPs by the facts table's columns) |
  votes_table (how MEPs voted, counted or listed) | topic_counts (how many comments or own posts MENTION a topic, per group,
  platform or member: "who talks most about X") | rows (the posts or comments THEMSELVES, every one that meets the ask's
  conditions: the user wants them pulled up, listed, shown or counted one by one, or ranked post by post or comment by comment
  by anything counted on each one: its own likes, dates or words, or how many comments it got and how they received it;
  material own_posts or comments) | material_search (find and summarise
  comments, posts or evidence: what they say, their themes, a few examples) |
  member_facts (facts about named MEPs) | write (something written only from what the question's other asks find, with no
  data of its own: "end with a line I can put in our briefing note", "close with a headline for all of this"; uses_previous
  true). Summarising what some material says is a search of that material (material_search), never write.
  group_by = the groupings a table or count asks for, in order (ep_group, member_state, party, platform, member, gender),
  every one it asks for ("for each country, how each MEP voted" = [member_state, member]), else [].
  categories = the tobacco categories this ask counts or is about, as the data names them, else [].
  who_from = whom it is about, against the conversation: question (who THIS question names or describes, nobody from before:
  a new question, never a correction of the previous turn; "and the ECR group as a whole?" after one of its MEPs = the whole group; "now the other side: which MEPs have
  tobacco-control evidence?" after a list of industry-tied MEPs = a new group; "and who has the most followers overall?" after a
  list = everyone ranked again; "what about Germany?" after a brief on Italy's MEPs = the same question for Germany's MEPs) | conversation (the member or members being discussed: "what does she post?", "and on
  Facebook?") | list_all (the whole "[Listed under this answer …]" list: "what do they post?", "those MEPs") | list_some (some
  of that list: places in it or a subgroup of it: "the first two", "the Lega ones among them"; ALWAYS for a correction of the
  previous turn, "no, I meant the S&D ones", "the Greens ones instead", "actually the ESN ones": it re-picks from the list that
  turn narrowed, never a new group) | rest (the OTHER
  members of a group: those NOT on the list or not the member discussed: "and the other Italian MEPs, the ones without strong
  ties?", "do the same for the other Lega MEPs"). A word pointing back ("them", "those", "these", "their") means the list or
  the conversation, never question.
  uses_previous = true when it works on the result of an earlier ask of this question ("their commenters", "of those").
  about_post = true when about_one_post is set and this ask is about that post or its comments, including how its reception
  compares with the MEP's usual reception (the post's answer gives that); false for any other ask.
  answerable = false when the data can't answer it, with why saying what is missing (tone, politeness or sarcasm of comments
  are not measured; who the commenters are, followers' identities, payments are not held); else true and why null.
  A question asking WHY MEPs did something the data records ("why did the Greens vote against X?") has what they did as its
  own answerable ask, first (votes_table: it checks the premise), and the reasons as a second ask (evidence, material_search:
  what is on record); never mark the whole question unanswerable because reasons may be missing. A count or list narrowed by
  another fact ("of the MEPs who voted against X, how many have strong ties?") is ONE ask: one table with both filters.
  Examples (the meaning, not the words):
  "Which Italian MEPs voted against the recast, and what do their commenters criticise them for?" = two asks: {"Which Italian
  MEPs voted against the tobacco excise recast?", votes, votes_table, group_by [], none, uses_previous false} and {"What do
  commenters criticise those Italian MEPs for?", comments, material_search, uses_previous true}.
  "Did the Greens back the smoke-free recommendation, and what do they say about it on their own social media?" = two asks:
  {votes, votes_table} and {"What do Greens/EFA MEPs post about the smoke-free recommendation?", own_posts, material_search,
  uses_previous false}. "What do people write under Spanish MEPs' videos about alcohol, and how does that compare with the MEPs'
  own videos?" = two asks: {comments, material_search} and {own_posts, material_search}.
  "Which of her posts drew the biggest reaction?" = one ask {own_posts, material_search} (the posts themselves, with their
  comment counts), not a members_table.
  "Which EP group's commenters talk most about vaping?" = one ask {comments, topic_counts, group_by [ep_group]}, query_type
  count_rank, topic_keywords for vaping. "In which member state do MEPs post most about energy prices?" = {own_posts,
  topic_counts, group_by [member_state]}; "on which platform do people comment most about migration" = group_by [platform].
  "and the other Italian MEPs, the ones without strong ties?" after a list of Italian MEPs with strong ties = one ask,
  who_from rest, member_state [Italy], listed_ref null: the Italian MEPs not on that list.
  "Which MEPs' commenters are most polite?" = one ask {comments, material_search, answerable false, why "the politeness of
  comments is not measured"}.

Worked examples (copy the logic, not the words; users phrase things many ways and misspell):
- "give the top 5 meps with the least ties to the tobacco industry and whether they have done anythign agaisnt it" =
  count_rank, sql_mode table, table {members, list, rank_by tie_score, lowest_first, limit 5}, about_tobacco true,
  explain_listed_members true (whether they did anything against it = their tobacco-control evidence).
- "top 10 with the most tobacco ties and the evidence" = {members, list, tie_score, highest_first, 10}, explain_listed_members true.
- "how many MEPs have industry ties? just the number" = {members, count}, tobacco_seat [Industry ties · strong, · some],
  explain_listed_members false. Without those last words it is null: a plain "how many EPP MEPs have strong ties?" wants the
  number and what stands out behind it, not only the number.
- "which German MEPs met tobacco companies?" = count_rank, sql_mode table, table {evidence, list}, member_state [Germany],
  evidence_type ["meeting tobacco company"], about_tobacco true.
- "what do commenters criticise the EPP group leader for?" = public_opinion, posts [{group_chair, "EPP", null}], sentiment [critical].
- "which MEPs have a mixed stance on tobacco?" = count_rank, table {members, list}, tobacco_seat ["Mixed evidence"],
  tobacco_side [] (side is for single records), about_tobacco true.
- "how many MEPs have industry ties?" = tobacco_seat [Industry ties · strong, Industry ties · some] (no "Met tobacco-industry
  representatives only"); "any link to the tobacco industry" adds it.
- "were Dutch MEPs checked for tobacco ties?" = count_rank, table {members, count}, member_state [Netherlands],
  tobacco_searched true (the answer says how many were searched: none, if the country was not covered).
- "who chairs the public health committee?" = member_facts, posts [{committee_chair, "Public Health"}].
- "anything on the migration pact, just from the comments" = topic_search, suggested_sources [comments, comment_cards],
  standalone keeps the topic ("What do commenters say about the EU migration pact?"), topic_keywords as above.
- "what do commenters say to <MEP> about farmers?" = public_opinion, member_names [<the MEP's full name>], topic_keywords for
  farmers (all comments on the topic on their posts).
- "what does <MEP> post about on LinkedIn?" = overview, member_names [<the MEP>], platform [LinkedIn], own_words true (their
  LinkedIn posts are in the data).
- "what's the weather in Brussels tomorrow?" = out_of_scope.
- "how old is <MEP>?" = member_facts, sql_mode member, member_names [<the MEP's full name>], about_tobacco false.

Rules:
- count_rank ONLY when what is counted or ranked is a column of the tables: tobacco category, whether searched, evidence
  type/side/strength, comment totals, stance %, followers, posts, reactions, age, terms, EP group, national party, member state.
  The tables have NO topics, with one exception: how many comments or own posts MENTION a topic, per group, platform or
  member, is a topic count (an ask with capability topic_counts, query_type count_rank).
- WHO STANDS OUT is a ranking, however it is asked. When a question picks out MEPs by how much of something they do, have or get
  (the most or the least of it), without naming them, nobody knows yet who they are: only the ranking finds them. That is
  count_rank, sql_mode table, table {members, list}, direction, limit as for any ranking, rank_by the column that measures it: how
  much they post = posts; how many follow them = followers; how much people react = reactions; how much people comment =
  comments_total; how commenters feel about them = pct_supportive / pct_critical. The same when it asks to describe or explain
  those MEPs ("tell me about the ones who …"): explain_listed_members true. overview is only for MEPs the question names, describes
  by a fact (a post, a group, a country) or points back to. A group or country named WITH such a question only narrows the ranking
  ("which Greens MEPs get the most criticism?" = that ranking, ep_group [Greens]). A TOPIC in the question (below) is no such column.
- If the question restricts to a TOPIC that exists only in text (e.g. "criticised for tobacco", "praised for farm policy",
  "talked about over Ukraine"), use topic_search (or public_opinion for one MEP) with the sentiment filter, and keep the
  topic in standalone_question. Never drop the topic to answer a ranking you can compute.
- Tobacco topics: the tobacco data is in the "tobacco" source (public record); comments rarely mention tobacco. For any tobacco topic
  include "tobacco" in suggested_sources (plus the comment sources when the question is about what commenters say).""").replace("<<members_not_records>>", MEMBERS_NOT_RECORDS))


def empty_route(question):
    return {"query_type": "topic_search", "standalone_question": question, "suggested_sources": [], "sql_mode": None, "member_names": [],
            "party": [], "ep_group": [], "member_state": [], "member_state_except": [], "ep_group_except": [], "party_except": [], "gender": [], "tobacco_seat": [], "tobacco_side": [], "strength": [],
            "point_type": [], "platform": [], "sentiment": [], "date_from": None, "date_to": None, "table": None, "member_ids": [], "posts": [],
            "committees": [], "who": [], "evidence_type": [], "evidence_types": [], "tobacco_searched": None, "listed_ref": None,
            "follows_member": None, "about_earlier_answer": None, "change": None, "own_words": None, "limits": [], "about_tobacco": False,
            "population_ref": None, "population_ids": None, "population_error": None, "population_protocol": False,
            "material_request": None,
            "about_one_post": None, "post_link": None, "earlier_post": None,
            "explain_listed_members": None, "topic_keywords": [], "asks": [], "vote_position": None, "vote_part": None, "by": "fallback"}


def router_turns(history):
    """Each turn as the router reads it, fitted to memory.ROUTER_CHARS measured on that (3 Dec 2026: measured on the whole texts,
    long answers pushed every older memory out). The last three turns: a question whole, an answer's first 1,500 characters and the
    members listed under it (all of them, so "the fifth one" works; cut at 2,500 characters a list over ~100 members was only
    partly seen, 3 Dec 2026). Structured memories keep their facts whole, including tables from earlier parts. Older turns:
    the question's start and the answer's memory (app/memory.py), or the start of an answer
    saved before memories existed. -> (older, recent), each [{role, content}]"""
    n, read = len(history), []
    labels = post_labels(earlier_posts(history))
    for k, h in enumerate(history):
        c = without_sources_line(h.get("content") or "")   # the ids under an answer are for the code (shared.py)
        if h.get("role") == "assistant":   # an answer's [post n] marks as the conversation's post labels (EARLIER_POSTS)
            c = POST_MARK.sub(lambda m, k=k: f"[{labels[k][m[1]]}]" if m[1] in labels.get(k, {}) else "", c)
        recent = k >= n - 6
        if recent and h.get("role") != "user" and not memory.is_memory(c):
            i = c.rfind(LISTED)   # the members listed under an earlier answer (sent by the panel)
            c = c[:1500] + ("\n" + c[i:] if i > 1500 else "")
        elif not recent and h.get("role") == "user":
            c = f"Q: {c[:300]}"
        elif not recent and not memory.is_memory(c):
            c = f"A (start): {c[:300]}"
        read.append({"role": h.get("role"), "content": c, "recent": recent})
    read = memory.fit(read, memory.ROUTER_CHARS)
    return ([{"role": h["role"], "content": h["content"]} for h in read if not h["recent"]],
            [{"role": h["role"], "content": h["content"]} for h in read if h["recent"]])


def earlier_turns(older):
    """The turns before the last three (router_turns), oldest first, as one compact block. A follow-up can go back to them ("the
    Italy brief earlier")."""
    lines = [h["content"] for h in older]
    return ("Earlier in this conversation, oldest first (each answer as its compact memory: question, how it was read, whom it was "
            "about, its numbers, its summary, the MEPs listed under it):\n" + "\n".join(lines)) if lines else ""


async def llm_route(question, history, store, note=None, post_note=None):
    hints = [f"{store.by_id[m]['name_en']} ({store.by_id[m]['member_state_name']})" for m in store.find_in_text(question)][:8]
    msgs = [{"role": "system", "content": SYSTEM}]
    request, choices = populations.context(history)
    route_schema = schema(store.enums, getattr(store, "committee_names", None))
    if request:
        route_schema["properties"]["population_ref"] = {"type": "string", "enum": ["new", *choices]}
        material_fields = [k for k in route_schema["properties"] if k in OWNERS["material"]]
        material_schema = {k: route_schema["properties"].pop(k) for k in material_fields}
        route_schema["required"] = [k for k in route_schema["required"] if k not in material_fields] + ["material_request"]
        route_schema["properties"]["material_request"] = {"type": "object", "additionalProperties": False,
            "required": material_fields, "properties": material_schema}
        msgs.append({"role": "system", "content": "This is one part of a larger question. Select population_ref from the exact "
                     "population choices below. A table row already includes its original eligibility conditions. A continuing "
                     "population excludes people outside those conditions. An explicit request for the entire profile group "
                     "uses that row's broader :group choice, which intentionally includes those other members. "
                     "population stays the same through questions about its attributes; matching population and found material "
                     "are separate choices, used only when the question specifically refers to that subset. Select new only "
                     "when the part independently describes a new or explicitly broader population. Never copy member names "
                     "or a listed_ref to reproduce a population choice. Read the current part's material requirements afresh: "
                     "earlier platforms, kinds of records, dates and stances do not become restrictions on this part. The "
                     "Put the current part's full material reading in material_request, independently of population_ref. "
                     "Include a platform, stance or kind only when this part requests it, including legitimate platform metrics. "
                     "The planned ask states the requested material/capability. Prior records below describe populations, not "
                     "material filters to inherit.\n" + json.dumps(populations.payload(request, choices), ensure_ascii=False)})
    else:
        older, recent = router_turns(history)
        earlier = earlier_turns(older)
        if earlier:
            msgs.append({"role": "system", "content": earlier})
        msgs += recent   # the last three turns
    if note:
        msgs.append({"role": "system", "content": note})
    if post_note:   # the chat is on one post (skills/post/find.router_note): whether this question still is, the reading says
        msgs.append({"role": "system", "content": post_note})
    linked = earlier_posts(history) if not request else []
    if linked:   # the posts the conversation's answers linked: a question may pick one of them (shared.earlier_posts)
        route_schema["properties"]["earlier_post"] = _nullable({"type": "string", "enum": [p["label"] for p in linked]})
        route_schema["required"] = [*route_schema["required"], "earlier_post"]
        msgs.append({"role": "system", "content": EARLIER_POSTS + "\n" + "\n".join(earlier_post_line(p) for p in linked)})
    msgs.append({"role": "user", "content": f"Question: {question}\nMember-name hints found in the question: {hints or 'none'}"})
    out = await llm.complete_json(msgs, route_schema)
    requested_material = out.get("material_request") if request else None
    if isinstance(requested_material, dict):
        out = {**out, **{k: v for k, v in requested_material.items() if k in OWNERS["material"]}}
    # tolerate replies that stray from the schema: unknown keys dropped, single values -> lists, missing -> defaults
    base = empty_route(question)
    real = unwire(store.enums)
    clean = {}
    for k, v in out.items():
        if k not in base:
            continue
        if k in ("posts", "committees", "asks"):   # lists of objects: {title, rank, area, current} / {name, role} / an ask
            v = [x for x in (v if isinstance(v, list) else [v] if isinstance(v, (dict, str)) else []) if isinstance(x, (dict, str))]
        elif isinstance(base[k], list):
            v = [] if v is None else [v] if isinstance(v, str) else [x for x in v if isinstance(x, str)]
            v = [real.get(x, x) for x in v]   # the schema's quote-safe names back to the real ones
        clean[k] = v
    out = {**base, **clean}
    if not isinstance(out.get("standalone_question"), str) or not out["standalone_question"].strip():
        out["standalone_question"] = question
    if out.get("query_type") not in QUERY_TYPES:
        out["query_type"] = "topic_search"
    out["by"] = "llm"
    out["population_protocol"] = request is not None
    if isinstance(requested_material, dict):
        out["material_request"] = {k: copy.deepcopy(out[k]) for k in requested_material if k in out and k in OWNERS["material"]}
    return out


EARLIER_POSTS = ("Posts the answers in this conversation linked, the newest answer first (in the answers they appear as [P1], [P2] …). "
                 "earlier_post: when about_one_post is set and the question means one of these posts (\"the one about farmers\", \"the second "
                 "one\", \"that LinkedIn post\", \"the one from March\", \"this post\" right after an answer that linked one), its label; the code "
                 "takes the post from this list. null when the question gives a link, means a post not listed here, or is not about one "
                 "post. If several could be meant and nothing tells them apart, null (the user is asked to pick).")


def earlier_post_line(p):
    return f"{p['label']} = " + " · ".join(str(x) for x in (p.get("member"), PLATFORM_NAMES.get(p.get("platform"), p.get("platform")),
                                                              p.get("date")) if x) + (f": {p['words']}" if p.get("words") else "")


class RouterUnavailable(RuntimeError):
    """The router (the AI reading the question) failed twice, or the key / budget was refused."""


CLEARED_NOTE = ("The user has just cleared these filters: {}. Earlier turns no longer apply to them: don't carry them over, and leave them out of "
                "standalone_question, unless this question itself asks for them.")


def _population_snapshot(r):
    keys = OWNERS["who"] | {"query_type", "sql_mode", "table", "asks", "evidence_type", "evidence_types", "tobacco_side", "strength",
                            "suggested_sources", "point_type", "platform", "sentiment", "own_words", "topic_keywords"}
    return copy.deepcopy({**{k: r.out.get(k) for k in sorted(keys)},
                          "on_screen_ids": r.on_screen, "listed_ids": r.listed, "described_ids": r.who_ids,
                          "selected_ids": r.ids, "who_from": r.who_from, "rest_of": r.rest_of})


async def route(question, history, store, known_names=None, pending_names=None, focus_members=None, focus_choice=None, has_filter=False, ticked_members=None, cleared=None, trace=None, post_note=None):
    # No silent fallback: a "who is X" question answered by a general search looks complete but isn't. One retry for a
    # temporary error (connection, 5xx, timeout); a key or budget refusal is not retried. Then the user sees "please retry".
    for attempt in (1, 2):
        try:
            # (the post note only when the chat is on a post: every other reading is called exactly as before)
            out = await llm_route(question, history, store, CLEARED_NOTE.format(", ".join(cleared)) if cleared else None,
                                  **({"post_note": post_note} if post_note else {}))
            break
        except Exception as e:   # noqa: BLE001
            fatal = any(f in str(e).lower() for f in llm.FATAL)
            if fatal or attempt == 2:
                raise RouterUnavailable(f"{type(e).__name__}: {e}"[:300]) from e
            # (said, so a run shows how often a reading is cut at its limit and tried again: config.CALL_TIMEOUT_S, 7 Dec 2026)
            log.warning("the first reading failed (%s), trying once more: %r", type(e).__name__, question[:80])
            await asyncio.sleep(1.5)
    if trace is not None:
        request, choices = populations.context(history)
        older, recent = router_turns(history) if not request else ([], [])
        trace.update(question=question, history={"older": older, "recent": recent}, reading=copy.deepcopy(out), steps=[])
        if request:
            trace["population_context"] = copy.deepcopy(populations.payload(request, choices))
            trace["population_schema"] = {"type": "string", "enum": ["new", *choices]}
    if cleared:
        # the user just cleared these filters, so the search goes back to everything: earlier turns can't bring them back. What this question
        # says on its own still counts, and only the router can tell ("only on X?"), so it reads the question alone, with no word lists here
        try:
            alone = await llm_route(question, [], store)
        except Exception:   # noqa: BLE001 - it could not be read alone: the filter stays cleared
            alone = {}
        for key in cleared:
            if key == "member_id":
                out["member_names"], out["follows_member"], focus_members = alone.get("member_names") or [], False, []
                known_names, pending_names = {}, {}
                out["standalone_question"] = alone.get("standalone_question") or question
            else:
                out[key] = alone.get(key) or []
    r = Reading(question, history, store, known_names, pending_names, focus_members, focus_choice, has_filter, ticked_members, out)
    if trace is not None:
        trace["before_steps"] = copy.deepcopy(out)
    for step in STEPS:
        before = _population_snapshot(r) if trace is not None else None
        fields = step(r)
        out.update(await fields if inspect.isawaitable(fields) else fields)
        if trace is not None:
            after = _population_snapshot(r)
            changed = {k: {"before": before[k], "after": after[k]} for k in after if before[k] != after[k]}
            if changed:
                trace["steps"].append({"step": f"{step.__module__.rsplit('.', 1)[-1]}.{step.__name__}", "changed": changed})
    if trace is not None:
        trace["final"] = copy.deepcopy(out)
    return out


async def read_again(r):
    """The rewritten question routed once more, alone, when it describes a group the first reading didn't (who.read_again):
    who.resolve takes its description of who, material.evidence its evidence kind. No fields of its own."""
    if who.read_again(r):
        try:
            r.again = await llm_route(r.out["standalone_question"], [], r.store)
        except Exception:   # noqa: BLE001 - the first route stands; the answer then says what it could not narrow
            pass
    return {}


# route()'s steps after the AI's reading, in order. Each belongs to one stage (app/route/) and returns only that stage's fields
# (route/reading.OWNERS); the order is the order of the decisions each step reads:
STEPS = (
    material.reading,    # tobacco, topic words, kinds of points, their own words: the question's material as read
    asks.reading,        # what the question asks, checked against what MAIA can do (needs the topic words above)
    material.own_words,  # what the members themselves said: the reading's flag or an own-words ask (shape.reading reads it)
    limits.reading,      # advice, a task, what the data never holds; a request to do something illegal (refused, applied last)
    who.named,           # names and groups checked against the question's words
    shape.reading,       # the kind of answer as the question reads (needs the material and the names above)
    who.lists,           # guessed names; the list on screen and what the question takes from it
    read_again,          # a group asked about but not described: the rewritten question once more, alone
    material.evidence,   # the evidence kinds, matched to the data's
    who.resolve,         # names, the pop-up answer, described members
    material.own_posts,  # their own posts, never the commenters' summary
    shape.kind,          # the kind of answer settled before who: what their posts answer, an average
    limits.own_posts,    # own posts on a platform MAIA holds no posts for
    who.decide,          # who the question is about, on that kind of answer (only the votes table, below, waits for it)
    material.sources,    # a tobacco list's follow-up, then the sources for the kind of answer
    shape.table,         # the facts table from the reading's
    who.table_seats,     # the tobacco category and who-fields as the table reads them
    shape.votes,         # the whole and the part, the period, the votes (when who found nobody), defaults; the refusal last
    who.seats,           # the tobacco category, last
    who.population,      # an explicit earlier population, resolved to exact IDs independently of material
    material.final,      # the material as the table reads it; the earlier answer's sources
    limits.final,        # what the data holds no values for; a contradiction
)
