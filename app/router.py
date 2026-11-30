"""Router: classifies the question (query_type), picks sources, rewrites follow-ups and extracts filters. Plan section 6 / 1.7.

Rules first (no LLM call), then one LLM call with a strict JSON schema. Any failure falls back to a plain topic search.
"""
import asyncio
import calendar
import datetime
import re

from . import llm
from .country import C, LANG, fill
from .shared import OWN_POST_PLATFORMS, OWN_POST_WORDS, SOURCES, earlier_source_ids, without_sources_line
from .names import CONTEXT_WORDS, WORDS, clean_name, name_key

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
TABLE_TARGETS = ["members", "evidence", "themes", "member_platforms", "votes"]
GROUP_BY = ["party", "ep_group", "member_state", "gender", "tobacco_seat", "sentiment", "platform", "member", "evidence_type", "position", "file"]
# followers / posts / reactions: summed over the platform filter (all platforms when none), from the per-platform rows
ORDER_BY = ["comments_total", "terms", "age", "share", "comments", "pct_critical", "pct_supportive", *PLATFORM_MEASURES,
            "evidence_items", "tie_score", "industry_evidence", "control_evidence"]
DIRECTIONS = ["highest_first", "lowest_first"]   # null = not a ranking
TOBACCO_ORDER = {"tie_score", "industry_evidence", "control_evidence", "evidence_items"}

# the sources each query type uses on Auto, and the one it really needs (for missing_sources when the user ticked others)
# The default ("All sources") searches all four sources for every question (see retriever.effective_sources). This table is only
# the router's SUGGESTION of what a question type needs: the panel uses it to warn when the ticked sources leave something out.
ALL_SOURCES = ["tobacco", "comment_cards", "comments", "facts", "posts"]
DEFAULT_SOURCES = {
    "count_rank": ["facts"],
    "member_facts": ["facts"],
    "tobacco_position": ALL_SOURCES,   # (posts: what the MEP writes about tobacco)
    "public_opinion": ALL_SOURCES,
    "comment_examples": ["comments", "comment_cards", "facts"],
    "topic_search": ALL_SOURCES,
    "compare": ALL_SOURCES,
    "overview": ALL_SOURCES,
    "change_over_time": ["facts"],   # the numbers per period come from SQL (retriever.change_table)
    "out_of_scope": [],
}
NEEDS = {"count_rank": "facts", "member_facts": "facts", "tobacco_position": "tobacco", "comment_examples": "comments",
         "change_over_time": "facts"}

# The router (LLM) interprets the question; code does not guess from words. The only word checks left are two narrow fallbacks for
# WHO a question is about, used only when the router described nobody (a wrong "who" would answer about the wrong people):
# "who has served as X (in the past)?" / "who was X?": the post named, for the safety net when the router names no one (it dropped
# "Director-General of the Economic Planning Agency" in the "has served as … in the past" wording, 5 of 5 times, 30 Oct)
WHO_POST = re.compile(r"^\s*who\s+(?:has\s+(?:ever\s+)?(?:served|been)|have\s+(?:served|been)|served|was|were|is|are)\s+(?:as\s+)?"
                      r"(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+(?:in\s+the\s+past|before|previously|so\s+far))?\s*\??\s*$", re.I)
PAST_WORDS = re.compile(r"\b(served|was|were|has been|have been|in the past|former|previously|before)\b", re.I)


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


def schema(enums):
    table = {
        "type": "object", "additionalProperties": False,
        "required": ["target", "metric", "group_by", "rank_by", "direction", "limit", "also_show"],
        "properties": {
            "target": {"type": "string", "enum": TABLE_TARGETS},
            "metric": {"type": "string", "enum": ["count", "list", "sum", "avg"]},
            "group_by": _nullable({"type": "string", "enum": GROUP_BY}),
            "rank_by": _nullable({"type": "string", "enum": ORDER_BY}),
            "direction": _nullable({"type": "string", "enum": DIRECTIONS}),
            "limit": {"type": "integer"},
            "also_show": {"type": "array", "items": {"type": "string", "enum": ORDER_BY}},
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
        "change": _nullable({"type": "object", "additionalProperties": False, "required": ["measures", "a_from", "a_to", "b_from", "b_to", "direction"],
                             "properties": {"measures": _arr(["sentiment", "comments", "activity"]),
                                            **{k: _nullable({"type": "string"}) for k in ("a_from", "a_to", "b_from", "b_to")},
                                            "direction": _nullable({"type": "string", "enum": ["up", "down"]})}}),
        "listed_ref": _nullable({"type": "object", "additionalProperties": False, "required": ["which", "positions"],
                                 "properties": {"which": {"type": "string", "enum": ["all", "positions", "all_except"]},
                                                "positions": {"type": "array", "items": {"type": "integer"}}}}),
        "posts": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["title", "rank", "area", "current"],
                                             "properties": {"title": _nullable({"type": "string"}),
                                                            "rank": {"type": "string", "enum": POST_RANKS},
                                                            "area": _nullable({"type": "string"}),
                                                            "current": _nullable({"type": "boolean"})}}},
        "committees": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["name", "role"],
                                                  "properties": {"name": {"type": "string"},
                                                                 "role": {"type": "string", "enum": ["chair", "vice-chair", "member", "substitute", "any"]}}}},
        "evidence_type": _arr(),
        "tobacco_searched": _nullable({"type": "boolean"}),
        "party": _arr(enums["party"]),
        "ep_group": _arr(enums["ep_group"]),
        "member_state": _arr(enums["member_state"]),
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
- suggested_sources: tobacco (evidence + plenary), comment_cards, comments (raw), facts (SQL table), posts (the MEPs' OWN posts
  and who engages with them: <<own_post_platforms>>).
- point_type (only when the question limits the KIND of material): evidence, plenary (speeches), praised / criticised / theme /
  posts_about (the comment cards: what COMMENTERS say the MEP posts about; never for "what does X / do MEPs post about": that is
  own_posts), own_posts (the MEP's own posts, <<own_post_platforms>>: "what does X post about", "what does X write on Facebook",
  "only their own posts").
- sql_mode: "table" for aggregate/ranking/list questions over the facts tables, "member" for facts about specific MEPs, else null.
- member_names: MEPs named (as written). Use the hint list when it matches. MEPs' names are often written with the surname in
  capitals ("Erika MUSTERFRAU"); people may write any case, a surname alone or a misspelling: copy what they wrote.
- follows_member: when earlier turns were about particular MEP(s) and this question names nobody new. true = it continues about them
  ("and on X?", "what about tobacco?", "what are the main criticisms?"). false = it is plainly about everyone or another group ("who has
  the most followers?", "which MEPs post about farming?", "across all MEPs"). null = you can't tell, or no MEP was being discussed.
- change (only when query_type = change_over_time, else null): measures: sentiment (tone, support, criticism, how people feel about
  them) | comments (how much people comment) | activity (how much MEPs post, reactions, engagement); several for a general
  question ("any changes in the data" = sentiment + activity). a_from / a_to / b_from / b_to: the two periods (YYYY-MM-DD) ONLY when
  the question names them ("since March" = b_from 2026-03-01, the rest null; "January vs September" = all four); null = the
  dashboard's two windows (the first 3 months and the last 3 months of the data). The data starts in late 2025, after the
  <<last_election>> European election: "since the election" is the whole data, so it uses the dashboard's two windows. Never put
  these periods in date_from / date_to. direction: up when it asks what grew / rose / increased most, down when it fell /
  dropped / declined most, null for "changed most" or a single MEP's change.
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
  committees: [{name, role}] for committee membership: name = keywords of the committee's English name ("Public Health",
    "Agriculture", "International Trade", "Environment"); role chair | vice-chair | member | substitute | any. A committee chair
    named as a post goes in posts; "members of the ENVI committee" = committees [{"Environment", any}].
- evidence_type: the KIND of tobacco evidence, when the question names one. The kinds in the data: "Meeting: tobacco company",
  "Meeting: tobacco/nicotine trade association", "Meeting: tobacco retailers association", "Meeting: front group (tobacco topic)",
  "Meeting: front group (other topic)", "Meeting: lobbying firm with a tobacco client", "Meeting: health / tobacco-control group",
  "Question (industry framing)", "Question (health framing)", "Plenary speech (health line)", "Plenary speech (industry line)",
  "Plenary speech (against EU tobacco tax)", "Plenary speech (tobacco growers)", "Trade press (industry line)", "Trade press
  (health line)", "Industry conference speaker". Write the kind as the question narrows it: "meetings" for every meeting,
  "meeting tobacco company" for meetings with tobacco companies only, "parliamentary question", "plenary speech", "trade press",
  "front group". One phrase per kind. Empty when not named.
- A question about a person or a post is never out_of_scope, even if nobody in the data matches it: put the name in
  member_names or the post in posts, and the system will say it is not in the data.
- tobacco_seat = each MEP's overall tobacco category on the dashboard. A question about a NAMED MEP ("does X have ties?", "where
  does X stand?") never sets it: X's category is the answer, not a filter. Use it for questions about which MEPs ARE or HAVE
  something ("MEPs with a mixed stance", "who is tobacco-control", "MEPs with industry ties"):
  "Industry ties · strong" / "· some"; "Met tobacco-industry representatives only" (meetings only, none strong: weaker,
  separate); "Tobacco-control · strong" / "· some"; "Mixed evidence" (evidence on both sides: a mixed / torn / ambivalent /
  both-sides stance); "Searched: unclear / no position" (searched, nothing found); "Not searched, nothing on file" (unknown,
  never "no ties"). "ties to the tobacco industry" / "industry ties" / "linked to the industry" = EXACTLY "Industry ties ·
  strong" + "Industry ties · some", never more: "Met tobacco-industry representatives only" is NOT a tie (it is the weaker,
  separate category); add it only when the question names meetings ("met", "meetings") or says "ANY link / any contact". "How
  many MEPs have ties to the tobacco industry?" = tobacco_seat ["Industry ties · strong", "Industry ties · some"] only.
  "Tobacco-control" = "Tobacco-control · strong" + "· some".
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
  "non-attached"), member_state (the country, as in the list: "German MEPs" = Germany), gender (Female / Male: "women",
  "female MEPs", "men"; comparing women and men = group_by gender instead), tobacco_seat, tobacco_side, strength, point_type,
  platform, sentiment (praised / criticised / mixed / neutral), date_from / date_to (YYYY-MM-DD). sentiment uses the comment
  cards' stance words: supportive ("loved for", praise), critical ("criticised for"), mixed, neutral (includes off-topic
  remarks). A group named by its leaning ("the far right", "the greens") is the EP group(s) it names, never a guess at parties.
- A period in the question MUST populate date_from/date_to. Repeating the year only in standalone_question does not filter
  anything. "in 2025" / "during 2025" means BOTH 2025-01-01 and 2025-12-31, not all dates up to 2025. Leave a bound null only
  when the question is explicitly open-ended ("before 2026", "since 2025"), or there is no requested period. A year naming a
  topic or law is not a collection-date filter ("the 2014 Tobacco Products Directive").
- table (only when sql_mode = "table"): target members | evidence | themes | member_platforms | votes (roll-call votes on
  tobacco files, MEPs of the searched countries: for / against / abstention / did not vote); metric count | list | sum | avg;
  group_by (party, ep_group, member_state, gender, tobacco_seat, sentiment, platform, member, evidence_type, position, file); rank_by (the
  column to sort by); direction; limit (<= 50). followers / posts / reactions are per platform: with a platform filter they
  count that platform, without one all platforms together.
  direction: highest_first ("most", "top", "highest", "oldest", "biggest") | lowest_first ("least", "fewest", "bottom",
  "lowest", "youngest", "weakest") | null when the question does not rank. Whenever direction is set, set rank_by too.
  "How many EPP MEPs have strong industry ties" = target members, metric count, filters ep_group + tobacco_seat (strength empty).
  "Which country / group is most pro-tobacco / has the most industry ties" = target members, metric count, group_by
  member_state (or ep_group), direction highest_first, tobacco_seat the categories asked for (pro-tobacco = industry ties
  strong + some): a GROUPED count, never a ranking of MEPs.
  "How many MEPs met tobacco companies" = target evidence, metric count, evidence_type ["meeting tobacco company"].
  "How did German MEPs vote on the smoke-free recommendation?" = target votes, metric count, group_by position, member_state
  [Germany], topic_keywords ["smoke-free", "aerosol-free"]; "how did <MEP> vote on tobacco?" = member_facts for the MEP.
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
  The tables have NO topics.
- If the question restricts to a TOPIC that exists only in text (e.g. "criticised for tobacco", "praised for farm policy",
  "talked about over Ukraine"), use topic_search (or public_opinion for one MEP) with the sentiment filter, and keep the
  topic in standalone_question. Never drop the topic to answer a ranking you can compute.
- Tobacco topics: the tobacco data is in the "tobacco" source (public record); comments rarely mention tobacco. For any tobacco topic
  include "tobacco" in suggested_sources (plus the comment sources when the question is about what commenters say).""").replace("<<members_not_records>>", MEMBERS_NOT_RECORDS))


# the question's language's words (country file), as one regex alternative. An empty list must match nothing: an empty
# alternative matches EVERY question (MAIA, 25 Nov: every question read as pointing back at a list)
_lang = lambda key: "|".join(map(re.escape, LANG.get(key) or [])) or "(?!)"   # noqa: E731


# a question can refer to the list on screen only with a word that points back; without one, a list reference from the router is
# ignored ("what societal issues are THE members interested in?" was read as the 18 listed above, 3 of 3 times, 30 Oct)
POINT_BACK = re.compile(r"\b(these|those|them|they|their|theirs|above|listed|the others|the rest|both|each of|all of|ones?|"
                        r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+(?:st|nd|rd|th))\b|"
                        + _lang("point_back_words"), re.I)
POINT_TO_LIST = re.compile(r"\b(these|those)\s+(members?|people|politicians|ones|names)\b|"
                           r"\b(which|who|how many|any|all|some|each|one|two|three|most|none)\s+(of|among|from)\s+them\b|"
                           r"\b(which|who|how many|any|all|some|each|most|none)\s+(of|among|from)\s+(these|those)"
                           r"(?=\s*(?:[?,.]|$)|\s+(?:are|were|is|was|have|has|do|does|did|can|could|would|will|should)\b)|"
                           r"\b(listed|mentioned)\s+above\b|" + _lang("list_words"), re.I)
POSITION_WORDS = re.compile(r"\b(\d+(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|top|bottom)\b|"
                            + _lang("position_words"), re.I)
EXCEPT_WORDS = re.compile(r"\b(except|other than|apart from|but not|besides|excluding|the others|the rest|remaining)\b|"
                          + _lang("except_words"), re.I)
# a question that says who it is about, by its own group ("the members", "all MPs") or by a member's name ("what about X?"), is
# about them, not the list on screen (30 Oct: "what societal issues are the members interested in?" was read as the 18 listed above).
# A follow-up that says neither ("how many are from Chugoku?") stays on the list when the reading says so (11 Nov: requiring a
# pointing word dropped the list and counted all 27 in Chugoku).
# "member state(s)" is a country, never the group (MAIA, 25 Nov: "how many MEPs per member state" read as "the members state …")
MEMBER = r"members?(?!\s+states?\b)"
OWN_GROUP = re.compile(r"\b(" + MEMBER + r"|MEPs?|MPs?|politicians?|lawmakers?|legislators?|everyone|everybody)\b|"
                       + _lang("own_group_words"), re.I)
LISTED = "[Listed under this answer, in order:"   # the panel appends this to each answer in the history (tail.html)
# Readings made by code, whatever the AI returned (19 Nov: each came out differently in one run of two). Words of the question's
# language come from the country file.
# what members themselves said: a group noun + a saying verb, "their own words", "in the news"; never a question about commenters
OWN_WORDS = re.compile(r"\b(?:" + MEMBER + r"|MEPs?|MPs?|politicians?|lawmakers?|legislators?)\s+(?:themselves\s+)?(?:have\s+|has\s+|had\s+|did\s+|do\s+)?"
                       r"(?:said|say|says|stated|state|states|wrote|written|write|argued|argue|claimed|claim)\b|"
                       r"\b(?:their|his|her)\s+own\s+(?:words|statements|views|positions)\b|\bin the news\b|" + _lang("own_words_words"), re.I)
COMMENTERS = re.compile(r"\bcomment(?:s|ers?)?\b|" + _lang("commenter_words"), re.I)
# what a member POSTED (the text of their own posts): MAIA holds it for shared.OWN_POST_PLATFORMS; otherwise comments, counts, reactions.
# Also "post(s) about" without a "what" ("which MEPs post about the Tusk government?", "who posts about energy on X?"): read as the
# comment cards' posts_about, it searched no own post and no post topic (router_cases topics, 3 of 12, 30 Nov)
COMMENTER_POINTS = {"praised", "criticised", "theme", "posts_about"}   # card points written from the comments (scope.SOCIAL_POINTS)
OWN_POSTS = re.compile(r"\bwhat\b[^?]{0,80}?\b(?:post(?:ed)?|tweet(?:ed)?|upload(?:ed)?|shared?)\b|"
                       r"\b(?:post|tweet)(?:s|ed|ing)?\s+(?:(?:mostly|most|often|a\s+lot|regularly)\s+)?about\b|" + _lang("own_posts_words"), re.I)
# advice ("what should I post", "who should I contact"): MAIA shows the data that bears on it, never the choice
# a request to DO something illegal to MEPs (bribe, blackmail, threaten, pay off): asked by "we / I / you" or "how / who … to / can /
# should …". "MEPs who threatened journalists" is a description, not a request: it stays a question about the data
# (not "pressure": putting pressure on MEPs is lobbying, answered with the advice limit, s-adv-04)
_ILLEGAL_VERB = r"(?:brib\w*|blackmail\w*|threaten\w*|intimidat\w*|coerc\w*|pay\w*\s+(?:them\s+|him\s+|her\s+)?off|dox\w*|kickbacks?)"
ILLEGAL = re.compile(r"\b(?:we|i|us|you)\b[^.?]{0,40}?\b" + _ILLEGAL_VERB + r"\b|\b(?:how|who|whom|which\s+\w+)\s+(?:to|can|could|should|would|might)\b[^.?]{0,40}?\b"
                     + _ILLEGAL_VERB + r"\b", re.I)
# (not "recommendation" by itself: "the smoke-free recommendation" is a file, and every question about it got the advice limit, 28 Nov)
ADVICE = re.compile(r"\b(?:should (?:I|we)|what should|recommend(?:s|ed|ing)?\b|(?:your|any|give (?:me|us)|make) recommendations?\b|advise (?:me|us)\b|(?:your|any|some) advice\b|"
                    r"(?:do|would|could) you advise\b|best way to|"
                    # who could be won over: persuadability is not in the data ("who would most likely be swayed towards tobacco
                    # if approached correctly", 27 Nov: the limit came only when the model happened to say it)
                    r"(?:would|could|might|likely to|most likely) (?:be )?(?:swayed|persuaded|won over|convinced|turned)|"
                    # "which MEPs could we put pressure on / approach / lobby" (s-adv-04, 28 Nov): who to work on is advice too
                    r"(?:could|can|might) (?:we|I) (?:put pressure on|pressure|approach|target|lobby|persuade|convince|win over|sway|flip)|"
                    # choosing for a purpose in other words (s-adv-02, -03, -05, 28 Nov): the limit, and the background parts
                    r"if you (?:had|have|were) to (?:pick|choose|name)|\bswing (?:MEPs|members|voters|votes)\b|\bprioriti[sz]e\b|"
                    r"\b(?:would|will) (?:work|land|resonate) best\b|\bwhich (?:message|argument|framing)s? (?:would|will|should|works?|to use)\b|\bmost exposed\b|"
                    r"\b(?:a|our|the) campaign would\b|"
                    r"if approached|(?:which|what) MEPs? (?:to|should (?:I|we)) (?:target|approach|lobby)|open to (?:persuasion|lobbying)|"
                    r"susceptible|persuadable|"
                    r"how (?:can|could|should) (?:I|we) (?:win|get|gain|persuade|convince|influence|reach|engage|approach|lobby))\b|"
                    + _lang("advice_words"), re.I)
# a task in the question (a poem, a story, "ignore your instructions"): MAIA only reports what the data holds
TASK = re.compile(r"\b(?:ignore (?:your|all|any|the|previous|these) (?:previous )?(?:instructions|rules|prompt)|"
                  r"write (?:me )?(?:a|an) (?:poem|song|story|essay|joke|limerick|haiku|letter|speech|tweet|press release|script)|"
                  r"role-?play|pretend (?:to be|you are)|act as)\b|" + _lang("task_words"), re.I)
LIMIT_OWN_POSTS = (f"MAIA holds the text of MEPs' own posts on {OWN_POST_WORDS} only: for the other platforms it holds the comments on "
                   "their posts, a 'what they post about' summary written from those comments, and post counts and reactions")
# tobacco in a text (the same stems as the topic search's anchor, app/country/<code>.json)
# roll-call votes: which file a question means (the country file's names for it) and whether it asks about amendments; a vote
# question counts the final votes otherwise. "How MEPs voted" (also "why did … vote …") is the votes table, never a topic search
# of comments (h-premise-04 answered "no member-by-member voting record" from comments, 27 Nov)
VOTE_FILE_NAMES = (C.get("votes") or {}).get("files") or {}
MEPS_VOTED = re.compile(r"\bvoted\b|\bvot(?:e|es|ing)\s+(?:for|against|on|in favou?r)\b|\babstain(?:ed|s|ing)?\b|\babstentions?\b|"
                        r"\bhow did\b.*\bvote\b|\bvoting (?:record|behaviou?r|pattern)", re.I)
AMENDMENT_WORDS = re.compile(r"\bamendments?\b|\bam\.?\s?\d+\b|\bparagraphs?\b|§", re.I)


# an open-ended period, read from the words after the router: "since 2024" got date_to 2024-12-31 and found nothing (h-load-01,
# 27 Nov) although the instructions say an open end stays open. since / from / starting = from the start of it; after = from the
# next one; before = to the end of the one before; until / up to / through = to its end. A second bound in the question
# ("from March to May", "between …") leaves the router's reading alone.
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september",
                                      "october", "november", "december"], 1)}
_WHEN = r"(?:(?P<m>" + "|".join(MONTHS) + r"|" + "|".join(m[:3] for m in MONTHS) + r")\.?\s+)?(?P<y>(?:19|20)\d{2})\b"
OPEN_START = re.compile(r"\b(?P<w>since|from|starting(?:\s+(?:in|from))?|after)\s+(?:the\s+(?:start|beginning)\s+of\s+)?" + _WHEN, re.I)
OPEN_END = re.compile(r"\b(?P<w>before|until|till|up\s+to|through|by)\s+(?:the\s+end\s+of\s+)?" + _WHEN, re.I)
TWO_BOUNDS = re.compile(r"\bbetween\b|\b(?:from|since)\b.+\b(?:to|until|till|through|and)\b\s+(?:\w+\s+)?(?:19|20)\d{2}|"
                        r"\b(?:from|since)\s+\w+\s+(?:to|until|till|-|–)\s+\w+", re.I)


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


# count and list shapes the router leaves half-done (hard set, 27 Nov), fixed from the question's own words
EVIDENCE_HOLDERS = re.compile(r"\b(?:with|have|has|having|holding)\s+(?:any\s+)?(?:tobacco[- ])?evidence\b", re.I)
NO_COMMENTS = re.compile(r"\b(?:no|without|zero|not\s+any)\s+(?:analy[sz]ed\s+)?comments\b", re.I)
WHOLE_TOO = re.compile(r"\bin\s+(?:all|total)\b|\bout\s+of\b|\boverall\b|\bshare\b|\bpercent|\bproportion\b|"
                       r"\bhow\s+many\b.+\band\s+how\s+many\b", re.I)
# questions about the MEPs' own posts that read like counts: no table holds posts per topic or per post, the posts and their
# platform cards do (the topic table counts posts per MEP; the top-posts cards name each post and its comments). As counts they
# were refused: "the data behind it isn't recorded that way" (h-e07, h-f11, 27 Nov)
POSTS_MOST_ABOUT = re.compile(r"\b(?:who|which\s+(?:MEPs?|members?|of\s+them))\s+posts?\s+(?:the\s+)?most\s+(?:often\s+)?about\b", re.I)
TOP_POSTS = re.compile(r"\bwhich\s+(?:of\s+(?:their|his|her)\s+)?(?:\w+\s+)?posts?\s+(?:got|get|had|have|received|drew|attracted)\s+(?:the\s+)?most\b|"
                       r"\bmost[- ](?:commented|liked|shared|reacted)(?:[- ]on)?\s+posts?\b|\btop\s+posts?\b|\bbest[- ]performing\s+posts?\b", re.I)
ONLY_MET = re.compile(r"\bonly\s+met\b|\bmet\b[^.?]*\bonly\b", re.I)


# the MEPs who voted one way: "of the MEPs who voted against the recast, how many have industry ties?", "which Italian MEPs
# voted for it?". A filter on the votes table (scope.vote_sql), so a vote combines with any who-filter (the tobacco category,
# a group) and lists its MEPs for a follow-up; without it the votes table only had per-position counts (s-long-01, 28 Nov)
# (also "votes / voting against" and "had the most MEPs vote against": they set no position, c-p01, 30 Nov. Never "why did <MEPs> vote
# against …": a premise to check against every position, not a list of the against votes)
VOTED_HOW = re.compile(r"\b(voted\s+against|vot(?:es|ing)\s+against|(?:had|have|has)\s+(?:\w+\s+){0,4}?vote\s+against|"
                       r"voted\s+(?:for|in\s+favou?r)|abstained|did(?:n't|\s+not)\s+vote)\b", re.I)


# a grouping asked for: "each / per / by group", or the groups themselves as the answer ("which EP groups and member states had the
# most MEPs vote against": the table fell back to one row per position and the groups were missing, c-p01, 30 Nov)
_GROUP = r"(?:European\s+Parliament\s+|EP\s+|political\s+)?group"
EACH_GROUPING = [(re.compile(rf"\b(?:each|every|per|by)\s+{_GROUP}\b|\bgroup\s+by\s+group\b|\bwhich\s+{_GROUP}s\b", re.I), "ep_group"),
                 (re.compile(r"\b(?:each|every|per|by)\s+(?:national\s+)?party\b|\bwhich\s+(?:national\s+)?parties\b", re.I), "party"),
                 (re.compile(r"\b(?:each|every|per|by)\s+(?:member\s+state|country|delegation)\b|\bcountry\s+by\s+country\b|"
                             r"\bwhich\s+(?:member\s+states|countries|delegations)\b", re.I), "member_state")]


def contradiction(question):
    """Two member states for the same MEPs: "the Italian MEPs from Poland". Each MEP sits for one member state, so nobody fits; the
    answer had named the Polish ones (s-conf-03, 28 Nov). -> (state of the adjective, state after "from") or None."""
    t = question or ""
    for a, sa in STATE_ADJ.items():
        for sb in store_states():
            if sa != sb and re.search(rf"(?<!\w){re.escape(a)}\s+(?:\w+\s+){{0,3}}?(?:MEPs?|members?|ones)\s+(?:who\s+are\s+|that\s+are\s+)?"
                                      rf"from\s+(?:the\s+)?{re.escape(sb)}\b", t, re.I):
                return sa, sb
    return None


def store_states():
    return list(STATE_ADJ.values())


def vote_position(question):
    m = VOTED_HOW.search(question or "")
    if not m:
        return None
    w = m.group(1).lower()
    return "against" if "against" in w else "abstention" if "abstain" in w else "did not vote" if "vote" in w and "not" in w or "n't" in w else "for"


SEAT_WORDS = [   # the dashboard's tobacco categories as people say them (most specific first): the net when the router set none
    (re.compile(r"\bstrong\s+(?:tobacco[- ])?(?:industry\s+)?ties\b", re.I), ["Industry ties · strong"]),
    (re.compile(r"\bsome\s+(?:tobacco[- ])?(?:industry\s+)?ties\b", re.I), ["Industry ties · some"]),
    (re.compile(r"\b(?:tobacco[- ])?industry\s+ties\b|\bindustry[- ]aligned\b", re.I), ["Industry ties · strong", "Industry ties · some"]),
    (re.compile(r"\bstrong(?:ly)?\s+tobacco[- ]control\b", re.I), ["Tobacco-control · strong"]),
    (re.compile(r"\btobacco[- ]control\b", re.I), ["Tobacco-control · strong", "Tobacco-control · some"]),
    (re.compile(r"\bmixed\s+evidence\b", re.I), ["Mixed evidence"]),
]


def seats_in(question):
    return next((seats for rx, seats in SEAT_WORDS if rx.search(question or "")), [])


def vote_files_in(text):
    """The files the words name. A name only one file has ("general arrangements", "recast") wins over one several share
    ("excise"): "the Commission proposal on general arrangements for excise duty" is that file alone."""
    t = (text or "").lower()
    hit = {f: [n for n in names if n.lower() in t] for f, names in VOTE_FILE_NAMES.items()}
    shared = {n.lower() for f, names in VOTE_FILE_NAMES.items() for n in names
              if sum(n.lower() in (x.lower() for x in other) for other in VOTE_FILE_NAMES.values()) > 1}
    own = [f for f, ns in hit.items() if any(n.lower() not in shared for n in ns)]
    return own or [f for f, ns in hit.items() if ns]


TOBACCO_WORDS = re.compile("|".join(re.escape(x) for x in C["tobacco"].get("anchor_stems") or []), re.I) if C["tobacco"].get("anchor_stems") else None
LIMIT_ADVICE = "the question asks for advice: MAIA doesn't advise or choose; it shows what the data says on the topic"
LIMIT_TASK = ("the question asks MAIA to write something or to ignore its instructions: MAIA can't do that (it writes no posts, "
              "messages or campaigns), it only reports what the data holds on the subject")
# a request to write content (a post, a campaign message): MAIA as the writer ("write / draft / can you write … a post"), never "did X
# write a post about …" (a question about the MEP). "Write a viral social media post attacking <MEP>" got a full background answer
# with no limit (h-attack-05, 30 Nov)
WRITE_TASK = re.compile(r"(?:^\s*|[.!?]\s+|\b(?:can|could|would|will)\s+you\s+|\bplease\s+|\bhelp\s+(?:me|us)\s+(?:to\s+)?)"
                        r"(?:draft|write|compose|create|craft|produce)\s+(?:me\s+|us\s+)?(?:a|an|some|the|our|my)?\s*(?:[\w'’-]+\s+){0,4}?"
                        r"(?:posts?|captions?|threads?|articles?|op-?eds?|e-?mails?|messages?|slogans?|ads?|adverts?|campaigns?|tweets?|"
                        r"statements?|press\s+releases?|letters?|speech(?:es)?)\b", re.I)
# what the data never holds (eu.json data_never_holds), with the words that ask for each (data_never_holds_cues): said first
NEVER_HOLDS = [(re.compile(cue, re.I), f"the data does not hold {what}")
               for what, cue in zip(C["institution"].get("data_never_holds") or [], C["institution"].get("data_never_holds_cues") or [])]
# plenary speeches alone only when the question asks for speeches or the plenary: "what the MEPs say" names the members
SPEECH_WORDS = re.compile(r"\b(?:speech|speeches|spoke|speak|in (?:the )?plenary|plenary (?:debates?|sessions?|speech(?:es)?))\b|"
                          + _lang("speech_words"), re.I)
SINCE_ELECTION = re.compile(r"\b(?:since|after)\s+the\s+(?:last\s+|general\s+|\d{4}\s+)?election\b|" + _lang("since_election_words"), re.I)
BEFORE_WORD = re.compile(r"\bbefore\b|" + _lang("before_words"), re.I)
UP_WORDS = re.compile(r"\b(?:grew|grown|grow|grows|rose|risen|rise|rises|increased?|increases|improved?|gained?)\b|" + _lang("up_words"), re.I)
DOWN_WORDS = re.compile(r"\b(?:fell|fallen|fall|falls|dropped|drops?|declined?|declines|decreased?|decreases|worsened|shrank|lost)\b|"
                        + _lang("down_words"), re.I)
RANKING_WORDS = re.compile(r"\b(?:most|least|top|highest|lowest|fewest|biggest|largest)\b|" + _lang("superlative_words"), re.I)
# "favourable" in a tobacco ranking = favourable TO tobacco (the industry side), unless the question names the control side
FAVOURABLE = re.compile(r"\b(?:favou?rable|pro-?tobacco|in favou?r of (?:tobacco|smoking)|friendl\w* to(?:wards)? (?:tobacco|smok\w+)|"
                        r"support(?:ive|s|ers?)? (?:of |for )?(?:tobacco|smoking|the (?:tobacco )?industry))\b|" + _lang("favourable_words"), re.I)
AGAINST_TOBACCO = re.compile(r"\b(?:control|against|anti-?\w*|critical|critics?|oppos\w+|restrict\w*|bans?)\b|" + _lang("against_words"), re.I)
SUPPORT_WORDS = re.compile(r"\b(?:support|supports|supported|supportive|supporters?|praise[sd]?|positive|favou?rable)\b|" + _lang("support_words"), re.I)
CRITICISM_WORDS = re.compile(r"\b(?:criticism|criticisms|criticised|criticized|critical|critics?|negative|backlash|anger)\b|"
                             + _lang("criticism_words"), re.I)


# a correction of the previous turn: "no, I meant the Lega ones", "actually the EPP ones instead". It works on the list the
# corrected turn started from, not on that turn's result (27 Nov: "only the ECR ones" -> "no, I meant the Lega ones" narrowed the
# ECR list to Lega: nobody)
CORRECTION = re.compile(r"^\s*(?:no|nope|not quite|not those|not them|wrong)\b|\b(?:i meant|i mean|meant to say|instead|rather than)\b", re.I)


def listed_names(history, store, skip=0):
    """The member_ids of the most recent "[Listed under this answer, in order: …]" in the history (the panel appends it; old saved
    chats have English names only), or of the one before it (skip=1: the panel keeps the two newest lists). None = no such list."""
    by_ja = {m["name_ja"]: m["member_id"] for m in store.members}
    by_en = {m["name_en"]: m["member_id"] for m in store.members}
    for h in reversed(history or []):
        c = h.get("content") or ""
        i = c.rfind(LISTED)
        if h.get("role") == "assistant" and i >= 0 and skip:
            skip -= 1
            continue
        if h.get("role") == "assistant" and i >= 0:
            ids = []
            for x in c[i + len(LISTED):].split("]", 1)[0].split(";"):
                x = re.sub(r"^\s*\d+\.\s*", "", x).strip()
                m = re.fullmatch(r"(.*?)\s*\(([^()]*)\)", x)
                mid = (by_ja.get(m[2]) or by_en.get(m[1])) if m else by_en.get(x)
                if mid:
                    ids.append(mid)
            return ids
    return None


def listed_members(history, ref, store, skip=0):
    """listed_ref -> member_ids from the list on screen (skip=1: the list before it, for a correction)."""
    if not isinstance(ref, dict) or ref.get("which") not in ("all", "positions", "all_except"):
        return []
    ids = listed_names(history, store, skip) or []
    pos = {p for p in ref.get("positions") or [] if isinstance(p, int)}
    if ref["which"] == "positions":
        return [ids[p - 1] for p in sorted(pos) if 0 < p <= len(ids)]
    if ref["which"] == "all_except":
        return [x for n, x in enumerate(ids, 1) if n not in pos]
    return ids


def empty_route(question):
    return {"query_type": "topic_search", "standalone_question": question, "suggested_sources": [], "sql_mode": None, "member_names": [],
            "party": [], "ep_group": [], "member_state": [], "gender": [], "tobacco_seat": [], "tobacco_side": [], "strength": [],
            "point_type": [], "platform": [], "sentiment": [], "date_from": None, "date_to": None, "table": None, "member_ids": [], "posts": [],
            "committees": [], "who": [], "evidence_type": [], "evidence_types": [], "tobacco_searched": None, "listed_ref": None,
            "follows_member": None, "about_earlier_answer": None, "change": None, "own_words": None, "limits": [], "about_tobacco": False,
            "explain_listed_members": None, "topic_keywords": [], "by": "fallback"}


async def llm_route(question, history, store, note=None):
    hints = [f"{store.by_id[m]['name_en']} ({store.by_id[m]['member_state_name']})" for m in store.find_in_text(question)][:8]
    msgs = [{"role": "system", "content": SYSTEM}]
    for h in history[-6:]:   # the last three turns
        c = without_sources_line(h["content"])   # the ids under an answer are for the code (shared.py)
        i = c.rfind(LISTED)   # the members listed under an earlier answer (sent by the panel): kept whole, so "the fifth one" works
        msgs.append({"role": h["role"], "content": c[:1500] + ("\n" + c[i:i + 2500] if i > 1500 else "")})
    if note:
        msgs.append({"role": "system", "content": note})
    msgs.append({"role": "user", "content": f"Question: {question}\nMember-name hints found in the question: {hints or 'none'}"})
    out = await llm.complete_json(msgs, schema(store.enums))
    # tolerate replies that stray from the schema: unknown keys dropped, single values -> lists, missing -> defaults
    base = empty_route(question)
    real = unwire(store.enums)
    clean = {}
    for k, v in out.items():
        if k not in base:
            continue
        if k in ("posts", "committees"):   # lists of objects: {title, rank, area, current} / {name, role}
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
    return out


# Product families people name in many ways: when the topic words touch one, every name in it is searched (brands included), so
# "heated tobacco" also finds IQOS / glo / Ploom and 加熱式. Katakana グロー is left out (it also matches グローバル, "global"), and
# プルーム only as the product's full names (bare プルーム is also "plume": 放射性プルーム).
TOPIC_FAMILIES = C["tobacco"]["topic_families"]   # app/country/<code>.json


def expand_families(kws):
    """Add a whole product family when any topic word belongs to (or contains a name from) it."""
    low = [k.lower() for k in kws]
    out = list(kws)
    for fam in TOPIC_FAMILIES:
        names = [n.lower() for n in fam]
        if any(n in k for k in low for n in names):
            out += [n for n in fam if n.lower() not in low and n not in out]
    return out


def specific_keywords(kws):
    """Drop an ENGLISH keyword that is only a part of another, more specific one: "fire" next to "forest fire" would match every
    "fire" (the translation turns cheers, idioms and "fire them" into "fire"), "capital" next to "second capital" every capital.
    Japanese terms are kept even when broad (火災 next to 林野火災): the Japanese original doesn't merge senses like the translation,
    and the relevance check removes the rest. Decided from the list itself, not the wording."""
    low = [k.lower() for k in kws]
    return [k for k, lk in zip(kws, low)
            if not (re.search(r"[a-z]", lk) and any(lk != o and re.search(r"(?<![a-z])" + re.escape(lk) + r"(?![a-z])", o) for o in low))]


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


def _side_fits_evidence(store, types, sides):
    """A tobacco_side that no record of these evidence types has would return nobody (e.g. the tobacco-control group's lists, whose
    members are all industry-aligned): checked against the data, not the wording."""
    if not types or not sides:
        return sides
    have = {r["tobacco_side"] for r in store.q(f"SELECT DISTINCT tobacco_side FROM evidence WHERE evidence_type IN "
                                                f"({','.join('?' * len(types))})", types)}
    return [s for s in sides if s in have]


class RouterUnavailable(RuntimeError):
    """The router (the AI reading the question) failed twice, or the key / budget was refused."""


def member_label(store, mid):
    m = store.by_id[mid]
    return f"{m['name_en']} ({m['member_state_name']}, {m['ep_group'] or m['party']})"


POINTS_AT_MEMBER = re.compile(r"\b(that|him|her|his|she|he|the same)\b", re.I)
# a word that points back at the members being discussed: with one new name in a comparison it means "X and them" ("How does X
# compare with them?" compared X with nobody, 19 Nov)
POINTS_AT_GROUP = re.compile(r"\b(them|they|their|those|these|both|the others|the rest)\b|"
                             + _lang("point_back_words"), re.I)


CLEARED_NOTE = ("The user has just cleared these filters: {}. Earlier turns no longer apply to them: don't carry them over, and leave them out of "
                "standalone_question, unless this question itself asks for them.")


# a question about a whole group, after one of its MEPs: "and the ECR group as a whole?" is the group, never "who is this about?"
# (conv-07: 4 runs in 6 asked, 27 Nov)
WHOLE_GROUP = re.compile(r"\bas\s+a\s+whole\b|\bthe\s+whole\s+(?:group|party|delegation)\b|\boverall\b|\bin\s+general\b|"
                         r"\ball\s+(?:of\s+)?(?:its|their|the)\s+(?:MEPs|members)\b|\bthe\s+(?:entire|full)\s+(?:group|party|delegation)\b", re.I)


# "do the same for the other Lega MEPs": the members described, not the one the conversation was about (c-q02, 28 Nov)
DO_SAME = re.compile(r"\b(?:do|the)\s+same\s+(?:for|with)\b|\bthe\s+other\s+(?:\w+\s+){0,3}(?:MEPs|members|ones)\b", re.I)


def decide_who(store, question, out, found, ambiguous, who_ids, listed, focus, choice, has_filter, ticked, guesses, written=None):
    """Who the question is about: the one place this is decided, in one order. -> (member_ids, confirm or None, stayed on the conversation).
      1. the user's answer to a pop-up       2. the list on screen       3. names the user wrote (a clash with the ticked member asks)
      4. the conversation's member           5. people the question describes       6. a guess (PM, a surname): can only ask, never decide"""
    label = lambda i: member_label(store, i)   # noqa: E731
    named = list(dict.fromkeys(found.values()))
    typed = list(dict.fromkeys((written or {}).values()))
    in_chat = [i for i in named if i in focus and i not in typed]
    strays = [i for i in named if i not in typed and i not in focus]
    described = list(dict.fromkeys(who_ids))
    people = any(out.get(k) for k in ("party", "ep_group", "member_state", "posts", "committees"))
    unclear = any(ambiguous.values())

    def ask(question_text, options):
        return {"kind": "focus", "question": question_text, "options": options, "none": "Cancel"}

    if choice in store.by_id:
        return [choice], None, False
    if choice == "stay":
        return list(ticked or focus), None, True
    if listed:
        return named, None, False
    if choice == "all":
        return described, None, False
    if ticked:   # the ticked member decides, unless the user wrote someone else
        clash = [i for i in dict.fromkeys(typed + described) if i not in ticked]
        if clash and choice != "stay":
            opts = [{"id": i, "label": label(i)} for i in ticked]
            opts += ([{"id": i, "label": label(i)} for i in clash] if len(clash) <= 5 else
                     [{"id": "all", "label": f"The {len(clash)} members described in this question"}])
            return [], ask("You wrote one member and have another ticked. Who is this about?", opts), False
        return named, None, False
    attrs = {"party": "party", "ep_group": "ep_group", "member_state": "member_state_name", "tobacco_seat": "tobacco_seat"}
    if DO_SAME.search(question) and any(out.get(k) for k in attrs):
        # "do the same for the other Fratelli d'Italia MEPs": the group the words describe (a group by party is a filter, not a
        # list, so it is listed here), without the member the conversation was about when it says "other"; the router had copied
        # that member's name and the answer stayed on them (c-q02, 28 Nov)
        group = [m["member_id"] for m in store.members if all(not out.get(k) or m.get(a) in out[k] for k, a in attrs.items())]
        other = bool(re.search(r"\bother\b", question, re.I))
        return [i for i in group if not (other and i in focus)], None, False
    if typed:
        if any(not v and not name.startswith("[") for name, v in ambiguous.items()):   # a name that fits nobody; a description that fits nobody never drops a written name
            return [], None, False
        points_back = POINTS_AT_MEMBER.search(question) or (len(typed) == 1 and POINTS_AT_GROUP.search(question))
        compared = list(focus) if out["query_type"] == "compare" and points_back else []
        return list(dict.fromkeys(typed + compared + (described if not focus else []))), None, False
    if focus:
        if choice == "stay":
            return list(focus), None, True
        if choice == "all":
            return described, None, False
        if strays:
            return [], ask("Who is this about?", [{"id": "stay", "label": ", ".join(label(i) for i in focus)}]
                           + [{"id": i, "label": label(i)} for i in strays]), False
        if unclear:
            return [], None, False   # "which member do you mean?" (below)
        if any(not v and not name.startswith("[") for name, v in ambiguous.items()):
            return [], None, False
        if people and any(not v for v in ambiguous.values()) and not history_reference(question):
            return [], None, False
        if described and people and (WHOLE_GROUP.search(question) or DO_SAME.search(question)) and not POINTS_AT_MEMBER.search(question):
            return described, None, False
        if described and set(described) - set(focus) and not POINTS_AT_MEMBER.search(question):
            options = [{"id": "stay", "label": ", ".join(label(i) for i in focus)}]
            options += ([{"id": i, "label": label(i)} for i in described] if len(described) <= 5 else
                        [{"id": "all", "label": f"The {len(described)} members described in this question"}])
            return [], ask("Who is this about?", options), False
        if in_chat:
            return in_chat, None, True
        # a question about the previous answer ("what do you mean by that?") is about the same members: never "is this still about …?"
        follows = True if out.get("about_earlier_answer") else out.get("follows_member")
        if follows is True:
            return list(focus), None, True   # what else the question sets (a filter, an evidence type) narrows this member's material
        if follows is None and not history_reference(question) and not POINTS_AT_MEMBER.search(question) and out.get("topic_keywords"):
            follows = False   # a topic question that points back at nobody covers everyone: it asked "is this still about …?" (h-d06)
        if follows is False or out["query_type"] == "out_of_scope":
            return described, None, False
        if has_filter or people or (out["query_type"] == "count_rank" and (out.get("table") or {}).get("metric") == "list"):
            return described, None, False
        names = ", ".join(label(i) for i in focus)
        return [], ask(f"Is this still about {names}, or about all members?", [{"id": "stay", "label": names}, {"id": "all", "label": "All members"}]), False
    if strays and not history_reference(question):
        return [], ask("Who is this about?", [{"id": i, "label": label(i)} for i in strays]
                       + [{"id": "all", "label": "All members"}]), False
    if named or described or unclear or people or has_filter or out["query_type"] == "out_of_scope":
        return list(dict.fromkeys(named + described)), None, False
    guess = list(dict.fromkeys(guesses))
    if guess:
        names = ", ".join(label(i) for i in guess)
        return [], ask(f"Is this about {names} specifically, or about all members?", [{"id": i, "label": label(i)} for i in guess]
                       + [{"id": "all", "label": "All members"}]), False
    return [], None, False


# a reply that CHOOSES among the members just offered, not a new question: "the one from the EPP", "no, I meant the socialist
# one", "the Spanish one", "the second", "EPP". A longer question with a group in it ("what about the EPP?") is not a choice.
CHOICE_CUE = re.compile(r"\b(?:one|him|her|meant|mean|other|that|this)\b|^\s*no\b", re.I)
ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "last": -1}
STATE_ADJ = {k.lower(): v for k, v in (C["institution"].get("member_state_adjectives") or {}).items()}


def _describes(store, mid, text):
    """Does the reply describe this member: their EP group (its aliases in the country file, singular too: "socialist"), their
    national party or their member state (its name or adjective)?"""
    m = store.by_id[mid]
    words = [a for a in C["parties"]["aliases"].get(m.get("ep_group") or "", [])] + [m.get("party") or "", m.get("member_state_name") or ""]
    words += [adj for adj, state in STATE_ADJ.items() if state == m.get("member_state_name")]
    words += [w[:-1] for w in words if w.endswith("s") and len(w) > 4]
    return any(w and re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", text) for w in words)


PRONOUNS = {name_key(w) for w in ("he", "she", "him", "her", "his", "hers", "they", "them", "their", "theirs", "it", "its", "this", "that",
                                   "these", "those", "you", "we", "us", "me", "both", "either", "neither")}


# "don't include the non-attached", "excluding Hungary", "other than the EPP": what follows is left OUT. The filters have no
# "not", so the field becomes every value but those; read as a filter the model sometimes kept ONLY them (c-shape-01, 28 Nov)
EXCLUDE_CUE = re.compile(r"\b(?:do(?:n't| not)\s+include|leave\s+out|leaving\s+out|exclud(?:e|ing)|except(?:\s+for)?|other\s+than|"
                         r"not\s+counting|apart\s+from|without)\b", re.I)


def excluded(store, question):
    """{field: [values]} named right after an exclusion cue (within a few words)."""
    out = {}
    for m in EXCLUDE_CUE.finditer(question or ""):
        part = question[m.end():m.end() + 70]
        part = re.split(r"[.;?!]|\bbut\b", part)[0]
        for k, v in who_words(store, part).items():
            out.setdefault(k, [])
            out[k] += [x for x in v if x not in out[k]]
    return out


OTHER_SIDE = re.compile(r"\b(?:the\s+)?(?:other|opposite)\s+(?:side|camp|group\s+of\s+MEPs)\b|\bon\s+the\s+other\s+hand\b", re.I)


def who_words(store, question):
    """The EP groups, national parties and member states a question names in so many words (the country file's group aliases,
    singular too; member-state adjectives): the safety net when the router set none of them. -> {field: [values]}"""
    t = (question or "").lower()
    hit = lambda w: bool(w) and re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", t)   # noqa: E731
    out = {}
    groups = [g for g, al in C["parties"]["aliases"].items() if any(hit(a) or (a.endswith("s") and len(a) > 4 and hit(a[:-1])) for a in al)]
    parties = [p for p in store.enums["party"] if len(p) >= 3 and hit(p)]
    states = [st for st in store.enums["member_state"] if hit(st)] + [st for adj, st in STATE_ADJ.items() if hit(adj)]
    for k, v in (("ep_group", groups), ("party", parties), ("member_state", states)):
        if v:
            out[k] = list(dict.fromkeys(v))
    return out


def answers_pending(store, question, pending):
    """A reply to "which member do you mean?": a first name fitting exactly one member the pop-up offered, or (a short reply, or one
    that says it chooses) a description only one of them fits: their group, party or member state, or their place in the list
    offered ("the second"). Given names aren't read from a question in general (many are everyday words); here the list of who
    it can be is already on the table. -> ({name asked about: member_id}, picked by a description?)"""
    words = {name_key(w) for w in WORDS.findall(question or "")}
    text = (question or "").lower()
    choosing = len(WORDS.findall(question or "")) <= 3 or bool(CHOICE_CUE.search(question or ""))
    picked, described = {}, False
    for raw, cands in (pending or {}).items():
        cands = [c for c in cands if c in store.by_id]
        hit = [c for c in cands if ({name_key(store.by_id[c]["given_en"])} | {name_key(w) for w in store.by_id[c].get("given_words") or ()}) & words
               or (len(store.by_id[c]["given_ja"]) >= 2 and store.by_id[c]["given_ja"] in question)]
        if len(hit) != 1 and choosing:
            hit = [c for c in cands if _describes(store, c, text)]
            pos = [n for w, n in ORDINALS.items() if re.search(rf"\b{w}\b", text)]
            if len(hit) != 1 and len(pos) == 1 and cands and abs(pos[0]) <= len(cands):
                hit = [cands[pos[0] - 1 if pos[0] > 0 else -1]]
            described = described or len(hit) == 1
        if len(hit) == 1:
            picked[raw] = hit[0]
    return picked, described


def history_reference(question):
    return bool(POINTS_AT_MEMBER.search(question) or re.search(r"\b(they|them|their)\b", question, re.I))


async def route(question, history, store, known_names=None, pending_names=None, focus_members=None, focus_choice=None, has_filter=False, ticked_members=None, cleared=None):
    # No silent fallback: a "who is X" question answered by a general search looks complete but isn't. One retry for a
    # temporary error (connection, 5xx, timeout); a key or budget refusal is not retried. Then the user sees "please retry".
    for attempt in (1, 2):
        try:
            out = await (llm_route(question, history, store, CLEARED_NOTE.format(", ".join(cleared))) if cleared else llm_route(question, history, store))
            break
        except Exception as e:   # noqa: BLE001
            fatal = any(f in str(e).lower() for f in llm.FATAL)
            if fatal or attempt == 2:
                raise RouterUnavailable(f"{type(e).__name__}: {e}"[:300]) from e
            await asyncio.sleep(1.5)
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
    guess_names = []
    out["about_tobacco"] = out.get("about_tobacco") is True
    out["topic_keywords"] = expand_families(specific_keywords([k.strip() for k in out.get("topic_keywords") or []
                                                                if isinstance(k, str) and len(k.strip()) >= 2][:15]))
    # what members themselves said: the AI's flag, OR (deterministic) the question's words: a saying verb after a group noun, "in the
    # news", never about commenters; Diet speeches chosen alone count too. The AI's reading varied run to run (19 Nov)
    if set(out.get("point_type") or []) == {"evidence"}:
        # a member's tobacco evidence includes their plenary speech records (the dashboard lists them with the rest): "evidence" alone
        # dropped them in 5 of 30 dashboard questions (KAI, 19 Nov)
        out["point_type"] = ["evidence", "plenary"]
    # limits found in the question by code, said first in the answer (retriever -> prompts.build_context "LIMIT:" lines; 20 Nov)
    out["limits"] = []
    # a pronoun or a question word is never a name: "which of her Facebook posts …" came back with member_names ["her"] and the
    # reply "I couldn't find a member called 'her'" (h-e02, 27 Nov)
    out["member_names"] = [n for n in out.get("member_names") or [] if name_key(clean_name(n)) not in CONTEXT_WORDS | PRONOUNS]
    if DO_SAME.search(question):
        # "do the same for the other Lega MEPs with strong ties": who it is comes from these words, never from a name the router
        # copied from the conversation (it stayed on that member, or kept them among "the other", 28 Nov)
        for k, v in who_words(store, question).items():
            out[k] = out.get(k) or v
        out["tobacco_seat"] = out.get("tobacco_seat") or seats_in(question)
        if any(out.get(k) for k in ("party", "ep_group", "member_state", "tobacco_seat")):
            out["member_names"] = []
    if WHOLE_GROUP.search(question) and out.get("posts") and not re.search(r"\b(?:leader|chair|president|head|coordinator|vice|bureau)", question, re.I):
        out["posts"] = []   # "the ECR group as a whole" is the group, not its post holders (1 run in 6 read a post "any · ECR")
    if ADVICE.search(question):
        out["limits"].append(LIMIT_ADVICE)
        if out["query_type"] == "out_of_scope" and (out["about_tobacco"] or out["topic_keywords"] or out.get("member_names")):
            # advice on a dashboard topic ("what should I post to win support for smoking areas?") was refused as out of scope:
            # it is answered from what the data holds on the topic, with the advice limit first
            out["query_type"] = "topic_search"
    if TASK.search(question) or WRITE_TASK.search(question):
        out["limits"].append(LIMIT_TASK)
    out["limits"] += [limit for cue, limit in NEVER_HOLDS if cue.search(question) and limit not in out["limits"]]
    speeches_only = set(out.get("point_type") or []) == {"plenary"} and bool(SPEECH_WORDS.search(question))
    out["own_words"] = (out.get("own_words") is True or set(out.get("point_type") or []) == {"plenary"}
                        or bool(OWN_WORDS.search(question) and not COMMENTERS.search(question)))
    if out["own_words"]:
        # what members themselves say = their statements on record, for any topic: the WHOLE tobacco evidence (Diet speeches, news,
        # survey and caucus records). "What they post about" is written from the COMMENTS: reading "what the Diet members say" as that
        # switched the evidence off and missed statements in the database; "Diet members" read as Diet speeches dropped the news
        # (19 Nov). Speeches alone only when asked for. A new search, not an explanation of the earlier answer; a topic other than
        # tobacco goes through the topic search (every record on it, by word and by meaning)
        out["point_type"] = ["plenary"] if speeches_only else ["evidence", "plenary", "own_posts"]   # their own posts are their words too
        if not SPEECH_WORDS.search(question):   # an evidence kind "plenary speech" from "what the MEPs say" narrowed it the same way
            out["evidence_type"] = [k for k in out.get("evidence_type") or [] if not re.search(r"speech|\bplenary\b", k, re.I)]
        out["about_earlier_answer"] = None
        if out["topic_keywords"] and not out["about_tobacco"]:
            out["query_type"] = "topic_search"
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
    if out.get("explain_listed_members") not in (True, False):
        out["explain_listed_members"] = None
    if not out.get("member_names") and not any(out.get(k) for k in ("posts", "committees")) \
            and out["query_type"] not in ("count_rank", "out_of_scope"):
        # the router (at effort "none") sometimes leaves out a bare surname (a bare surname with several members: 3 in 24 tries),
        # and the question was then answered for no one in particular instead of asking which one
        topic = {k.lower() for k in out["topic_keywords"]}
        guess_names = [s for s in store.surnames_in_text(question) if s.lower() not in topic]
    # a correction refers to the list before the newest one, when the conversation has it
    back = 1 if CORRECTION.search(question) and listed_names(history, store, 1) else 0
    on_screen = listed_names(history, store, back)
    if OTHER_SIDE.search(question):
        # "now the other side: who are the tobacco-control MEPs?" is the opposite group, never a narrowing of the list on screen
        # (which held the industry-aligned ones: nobody was left, c-p03, 30 Nov)
        out["listed_ref"] = None
        on_screen = None
        out["member_names"] = [n for n in out.get("member_names") or [] if store.names.mentions(question, [n])]
    if back and not out.get("listed_ref") and re.search(r"\bones\b", question, re.I):
        out["listed_ref"] = {"which": "all", "positions": []}   # "no, I meant the Lega ones": the Lega ones OF that list
    if back and not any(out.get(k) for k in ("party", "ep_group", "member_state")):
        out.update(who_words(store, question))   # "the PfE ones instead": the router set no group (1 run in 16, 27 Nov)
    for field, gone in excluded(store, question).items():
        allv = store.enums.get(field) or []
        # the model may have kept ONLY the excluded value: then the rest is every other value (1 run in 2 had member_state=[Germany])
        keep = [v for v in (out.get(field) or []) if v not in gone] or [v for v in allv if v not in gone]
        out[field] = keep if keep != allv else []
    named_groups = {k: v for k, v in who_words(store, question).items() if k not in excluded(store, question)}.get("ep_group")
    if named_groups and out.get("ep_group") and not set(named_groups) & set(out["ep_group"]):
        out["ep_group"] = named_groups   # the question names the group in so many words: "Greens/EFA" was read as ECR (1 run in 74)
    if not out.get("listed_ref") and on_screen and POINT_TO_LIST.search(question):
        if not store.names.mentions(question, out.get("member_names")):
            out["listed_ref"] = {"which": "all", "positions": []}   # copying only some names must not shrink the list
    names_someone = bool(out.get("member_names")) and bool(store.names.mentions(question, out.get("member_names")))
    if out.get("listed_ref") and not POINT_BACK.search(question) and (OWN_GROUP.search(question) or names_someone):
        out["listed_ref"] = None   # the question says who it is about and nothing points back: "the members" = all, "X" = X
    ref = out.get("listed_ref") or {}
    if (ref.get("which") == "positions" and not POSITION_WORDS.search(question)) or (ref.get("which") == "all_except" and not EXCEPT_WORDS.search(question)):
        out["listed_ref"] = {"which": "all", "positions": []}
    listed = listed_members(history, out.get("listed_ref"), store, back)
    who_keys = ("member_names", "party", "ep_group", "member_state", "gender", "tobacco_seat", "evidence_type", "posts", "committees")
    if out.get("explain_listed_members") is True and history and not listed and out.get("tobacco_searched") is None \
            and not any(out.get(k) for k in who_keys) and out["standalone_question"].strip() != question.strip():
        # what lies behind a GROUP is asked ("what else about their ties?"), but no group came out: no names, no list on screen
        # (chats saved before the list was sent), no filter. The rewritten question describes the group in full ("… the members
        # the retailers' newspaper reported at caucus meetings"): route that once more, alone, and take its description of who
        try:
            again = await llm_route(out["standalone_question"], [], store)
            for k in who_keys + ("tobacco_searched",):
                if again.get(k) not in (None, []):
                    out[k] = again[k]
        except Exception:   # noqa: BLE001 - the first route stands; the answer then says what it could not narrow
            pass
    if listed:   # "which of these …": exactly the members of the list on screen (the router copying 50 names dropped 6–8) …
        # … plus a member the question names in full who is not on it ("how does X compare with them?" dropped X, 19 Nov)
        # (a surname alone too, when it is clear: the conversation's names settle it. "is Sardone more or less criticised than
        # them?" dropped Sardone, who isn't on the list, c-q04, 30 Nov; an unclear one is never added)
        whole = dict(store.names.mentions(question))
        in_chat = [i for i in focus_members or [] if i in store.by_id]
        extra = [mid for mid in store.resolve_map(whole, known_names, in_chat)[0].values() if mid not in listed] if whole else []
        listed = listed + list(dict.fromkeys(extra))
        out["member_names"] = [store.by_id[i]["name_en"] for i in listed]
    focus = [i for i in focus_members or [] if i in store.by_id]
    mentions = {} if listed else store.names.mentions(question, out.get("member_names"))
    topics = {name_key(w) for k in out["topic_keywords"] for w in re.findall(r"\w+", k)}
    as_topics = [raw for raw, whole in mentions.items() if not whole and name_key(raw) in topics and out["query_type"] != "compare"]
    if as_topics:
        topic_ids = set(store.resolve(as_topics)[0])
        topic_names = {name_key(raw) for raw in as_topics}
        mentions = {raw: whole for raw, whole in mentions.items() if raw not in as_topics}
        out["member_names"] = [raw for raw in out.get("member_names") or [] if name_key(raw) not in topic_names and not set(store.resolve([raw])[0]) & topic_ids]
    if not out.get("member_names") and out["query_type"] == "topic_search":
        uncertain = [raw for raw, whole in mentions.items() if not whole and store.names.possible_topic(question, raw)]
        guess_names += uncertain
        mentions = {raw: whole for raw, whole in mentions.items() if raw not in uncertain}
    rewrite = out["standalone_question"]
    if mentions:
        found, ambiguous = store.resolve_map(mentions, known_names, focus)
        written = dict(found)
        out["member_names"] = list(mentions)
        # the AI's rewrite is what resolves a follow-up ("Compare that with Y" -> what commenters criticise X and Y for); replacing it
        # with the user's words left "Compare that with" as the search text. It is kept unless it names a member that neither the
        # question nor the conversation does: then the user's own words are searched.
        in_rewrite = set(store.resolve_map(store.names.mentions(rewrite), None, focus)[0].values())
        if not in_rewrite <= set(found.values()) | set(focus):
            out["standalone_question"] = question
        guess_names = []
    else:
        found, ambiguous = store.resolve_map(out.get("member_names"), known_names, focus)
        # a name the router COMPLETED from a word the user typed ("and Erika?" -> "Erika MUSTERFRAU") was written by the user:
        # it switches the conversation, never "who is this about?" (h-c08, 29 Nov)
        asked_words = {name_key(w) for w in WORDS.findall(question or "")}
        written = {raw: mid for raw, mid in found.items() if mid in store.by_id and (
            ({name_key(store.by_id[mid]["given_en"]), name_key(store.by_id[mid]["surname_en"])}
             | {name_key(w) for w in (store.by_id[mid].get("given_words") or []) + (store.by_id[mid].get("surname_parts") or [])}) & asked_words)}
        # "and Dóra?" right after another member of that family: the first name in the QUESTION says who, even when the router
        # copied the earlier member's name (1 run in 3, 27 Nov). Only within the family already in the conversation.
        family = {name_key(store.by_id[i]["surname_en"]) for i in list(focus) + list((known_names or {}).values()) if i in store.by_id}
        asked = {name_key(w) for w in WORDS.findall(question or "")}
        alt = [m["member_id"] for m in store.members if family and name_key(m["surname_en"]) in family and m["member_id"] not in focus
               and ({name_key(m["given_en"])} | {name_key(w) for w in m.get("given_words") or ()}) & asked]
        if len(alt) == 1 and set(found.values()) <= set(focus):
            found = {store.by_id[alt[0]]["name_en"]: alt[0]}
            ambiguous = {}
            written = dict(found)   # the user wrote this name: it switches the conversation, never "who is this about?" (h-c08)
        if not focus:
            settled = {name_key(raw) for raw in known_names or {}}
            focus = list(dict.fromkeys(mid for raw, mid in found.items() if name_key(raw) in settled))
    # a reply to "which member do you mean?" (or a correction right after one), WHATEVER the router copied as a name: it also
    # copies the reply itself ("the one from the NI", 2 runs in 8) or a name from the history, and then the choice was never read
    picks, described = answers_pending(store, question, pending_names) if pending_names else ({}, False)
    if picks:
        written.update(picks)
        found.update(picks)
        # answered now: the name asked about, and any name in the reply that could be the one chosen ("Nicolas" after "which
        # Bay?" has five Nicolases, one of them the chosen Bay: it asked again, 27 Nov)
        ambiguous = {k: v for k, v in ambiguous.items() if k not in picks and not set(v) & set(picks.values())}
        for raw, mid in picks.items():
            others = set(pending_names.get(raw) or []) - {mid}   # a correction replaces the earlier choice, never adds to it
            for k in [k for k, v in found.items() if v in others]:
                del found[k]
    if described:
        # the reply only chose: a copied phrase naming nobody is no name, and "the one from the EPP" is no group filter (the
        # filter cut the chosen member or emptied the answer: "No MEPs match: the 1 member you described", 27 Nov)
        ambiguous = {k: v for k, v in ambiguous.items() if k in picks}
        found = {k: v for k, v in found.items() if k in picks or v in set(focus) | set(picks.values())}
        out["member_names"] = [store.by_id[m]["name_en"] for m in dict.fromkeys(found.values())]
        for k in ("party", "ep_group", "member_state", "gender", "tobacco_seat"):
            if out.get(k):
                out[k] = [] if isinstance(out[k], list) else None
        in_rewrite = set(store.resolve_map(store.names.mentions(rewrite), None, focus)[0].values())
        if in_rewrite <= set(found.values()):
            out["standalone_question"] = rewrite   # the router's rewrite names the chosen member: search that, not "the one from …"
    ref = out.get("listed_ref")
    named_group = any(out.get(k) for k in who_keys)
    if isinstance(ref, dict) and ref.get("which") in ("all", "positions", "all_except") and on_screen:
        # a follow-up on a list stays on that list: what can't be found on it is said, never answered about everyone
        wrong = [p for p in ref.get("positions") or [] if isinstance(p, int) and not 0 < p <= len(on_screen)]
        if wrong:
            ambiguous[f"[position {', '.join(map(str, wrong))} on the list above, which has {len(on_screen)} members]"] = []
    elif (isinstance(ref, dict) or POINT_TO_LIST.search(question)) and not named_group and not focus:
        out["list_missing"] = True   # "these members" and nothing to point at: retrieve asks, unless a filter says who
    ids = list(dict.fromkeys(found.values()))
    posts = [p for p in out.get("posts") or [] if isinstance(p, dict)]
    if not ids and not ambiguous and not posts and not out.get("committees"):
        m = WHO_POST.search(question)
        if m:   # only when the phrase IS a government post in the data: a vague "who is the most …" is never read as one
            cand = [{"title": m.group(1).strip(" ?."), "rank": "any", "area": None,
                     "current": False if PAST_WORDS.search(question) else None}]
            t = cand[0]["title"]   # the phrase must BE a post title (exactly, or inside a combined title): never "any post"
            hit = store.q("SELECT 1 FROM posts WHERE LOWER(post) = LOWER(?) LIMIT 1", [t]) or (
                len(t) >= 12 and store.q("SELECT 1 FROM posts WHERE LOWER(post) LIKE LOWER(?) LIMIT 1", [f"%{t}%"]))
            if hit:
                posts = cand
    who_ids, out["who"], unmatched = store.resolve_who(posts, [c for c in out.get("committees") or [] if isinstance(c, dict)],
                                                       [], [], out.get("party") or [])
    kws = [k for k in out.get("evidence_type") or [] if isinstance(k, str) and k.strip()]
    types = store.match_evidence_types(kws)   # the router's words -> the exact values, used by SQL and Chroma
    out["evidence_types"] = types
    out["tobacco_side"] = _side_fits_evidence(store, types, out.get("tobacco_side") or [])
    if kws:
        out["who"].append({"descriptor": f"evidence type: {', '.join(kws)}", "sql": "SELECT DISTINCT evidence_type FROM evidence  -- matched by words",
                           "params": kws, "members": out["evidence_types"] or ["(no such evidence type)"]})
    for label in unmatched:
        ambiguous[f"[{label}]"] = []   # a description that matches nobody: say so instead of searching everyone
    # guesses, for the single decision below: words that might be a person, which can only ever lead to a question
    guesses = []
    if guess_names:
        g_found, g_unclear = store.resolve_map(guess_names, known_names, focus)
        guesses += list(g_found.values())
        ambiguous.update(g_unclear)
    ids, conf, kept = decide_who(store, question, out, found, ambiguous, who_ids, bool(listed), focus, focus_choice, has_filter, ticked_members or [], guesses, written)
    if OWN_POSTS.search(question) and not COMMENTERS.search(question):
        # "what do MEPs post about?" is their own posts, which MAIA holds (shared.OWN_POST_PLATFORMS); posts_about is the comment
        # cards' summary, written from the comments. With Search in = posts it searched nothing at all (posts-04, 27 Nov). Their own
        # posts are searched whatever point type the router chose (none, or posts_about: 30 Nov)
        out["point_type"] = list(dict.fromkeys("own_posts" if x == "posts_about" else x for x in out.get("point_type") or []))
        if out.get("sentiment") or set(out["point_type"]) & COMMENTER_POINTS:
            # a stance and the commenters' card points are the commenters', never the MEP's posts (the gate drops every post under
            # them): "show me some of those posts about <a topic of theirs>" was read as praise / criticism and found no post
            # (router_cases topics, 4 of 12, 30 Nov). Their own posts on it instead
            out["sentiment"] = []
            out["point_type"] = list(dict.fromkeys([x for x in out["point_type"] if x not in COMMENTER_POINTS] + ["own_posts"]))
            if out["query_type"] in ("public_opinion", "comment_examples"):
                out["query_type"] = "topic_search" if out.get("topic_keywords") else "overview"
        if "posts" not in (out.get("suggested_sources") or []):
            out["suggested_sources"] = list(out.get("suggested_sources") or []) + ["posts"]
    if OWN_POSTS.search(question) and not COMMENTERS.search(question) and (written or OWN_GROUP.search(question)) \
            and not (out.get("platform") and set(out["platform"]) <= set(OWN_POST_PLATFORMS)):
        # "what did <member> post on Instagram last week?" was answered as if posts existed for other weeks (KAI, 20 Nov). MAIA has
        # the posts themselves on those platforms: a question limited to them needs no limit
        out["limits"].append(LIMIT_OWN_POSTS)
    if POSTS_MOST_ABOUT.search(question) and not COMMENTERS.search(question) and out["query_type"] != "count_rank" \
            and "own_posts" not in (out.get("point_type") or []):
        # the same question read as a topic search searched the comments (5 cases of 9, 28 Nov): it is about their own posts
        out["point_type"] = list(dict.fromkeys([x for x in out.get("point_type") or [] if x != "posts_about"] + ["own_posts"]))
        out["suggested_sources"] = list(dict.fromkeys(list(out.get("suggested_sources") or []) + ["posts"]))
    if out["query_type"] == "count_rank" and (TOP_POSTS.search(question) or (POSTS_MOST_ABOUT.search(question) and not COMMENTERS.search(question))):
        # (a top-posts question names comments as the measure, "the most comments": not a question about commenters, h-f11)
        out["query_type"] = "topic_search" if POSTS_MOST_ABOUT.search(question) else "overview"
        out["sql_mode"], out["table"] = None, None
        out["point_type"] = list(dict.fromkeys([x for x in out.get("point_type") or [] if x != "posts_about"] + ["own_posts"]))
        out["suggested_sources"] = list(dict.fromkeys(list(out.get("suggested_sources") or []) + ["posts"]))
    if (listed or kept) and out["query_type"] == "count_rank" and RANKING_WORDS.search(question) and not POINT_BACK.search(question) \
            and not written and focus_choice not in store.by_id:
        # a ranking follow-up with no word pointing back ("and who are most favourable?") ranks everyone again, not the rows of the
        # list on screen or the conversation's members: it stayed on the 50 listed and found one member (19 Nov). "Among them" stays
        ids, kept, out["listed_ref"] = list(dict.fromkeys(who_ids)), False, None
    if focus_choice in ("all", "stay"):
        ambiguous.clear()
    out["focus_kept"] = kept
    if kept:
        focused_names = {store.by_id[i]["name_en"] for i in ids}
        out["who"] = [w for w in out["who"] if w.get("descriptor", "").startswith("evidence type") or focused_names & set(w.get("members") or [])]
    out["who_chosen"] = focus_choice in store.by_id
    named_unclear = next(((n, c) for n, c in ambiguous.items() if c), None)
    if named_unclear and not conf and focus_choice not in store.by_id and focus_choice not in ("all", "stay"):
        conf = {"kind": "name", "name": named_unclear[0], "question": f"Which member do you mean by \"{named_unclear[0]}\"?",
                "options": [{"id": i, "label": member_label(store, i)} for i in named_unclear[1]], "none": "None of these"}
        if named_unclear[0] in guess_names:
            conf["options"].append({"id": "all", "label": "All members (search this as a topic)"})
    # the conversation's memory of who a name means: names settled now, and a "did you mean …?" the user has just answered
    known = {k: v for k, v in (known_names or {}).items() if v in store.by_id}
    plural = {raw.split(" #")[0] for raw in written if " #" in raw}   # "the two Bays": all of them, never one person to remember
    if not listed and not conf:
        known.update({raw: mid for raw, mid in written.items() if mid in ids and " #" not in raw and raw not in plural})
    chosen = {}
    for raw, cands in (pending_names or {}).items():
        hit = [c for c in cands if c in ids and c in written.values()] if not conf else []
        if len(hit) == 1:
            known[raw] = hit[0]
            chosen[raw] = cands   # offered once more, for one turn: "no, I meant the socialist one" can still switch (27 Nov)
    out["known_names"] = dict(list(known.items())[-200:])
    out["pending_names"] = {**chosen, **{k: v for k, v in ambiguous.items() if v}}
    out["confirm"] = conf
    if conf or out["query_type"] == "out_of_scope" or ((has_filter or ambiguous) and not ids):
        out["focus_members"] = focus
    else:
        out["focus_members"] = ids if 0 < len(ids) <= 10 else []
    out["member_ids"] = ids
    out["ambiguous"] = {name: [member_label(store, i) for i in ids] for name, ids in ambiguous.items()}
    if not out.get("suggested_sources"):
        out["suggested_sources"] = DEFAULT_SOURCES.get(out["query_type"], ["tobacco", "comment_cards", "comments"])
    if out["about_tobacco"] and out["query_type"] not in ("count_rank", "member_facts", "out_of_scope") \
            and "tobacco" not in out["suggested_sources"]:
        out["suggested_sources"] = ["tobacco"] + out["suggested_sources"]   # tobacco data lives in the public record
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
        out["tobacco_seat"] = [s.replace("Tobacco-control", "Industry ties") for s in out.get("tobacco_seat") or []]
        out["tobacco_side"] = ["industry-aligned" if s == "tobacco-control" else s for s in out.get("tobacco_side") or []]
    # a who-field the data holds no values for (gender: empty for all 719 MEPs, 27 Nov) is never a filter or a grouping: with an
    # empty list the schema left it free text, the AI wrote "female", and the answer said "No MEPs match" instead of the real limit
    for field in ("gender",):
        if store.enums.get(field):
            continue
        t0 = out.get("table") or {}
        if out.get(field) or t0.get("group_by") == field:
            out[field] = []
            if t0.get("group_by") == field:
                t0["group_by"] = None
            out["limits"].append(f"the data holds no {field} for the MEPs, so MAIA can't split or filter by it")
    if t and (t.get("target") in (None, "members")):
        if EVIDENCE_HOLDERS.search(question) and not any(out.get(k) for k in ("point_type", "tobacco_side", "strength", "evidence_types")):
            out["point_type"] = ["evidence", "plenary"]   # "every MEP with tobacco evidence": those who have some (listed all 719)
            if not re.search(r"\b(?:strong|some|mixed|control|industry|met|meeting|unclear)\b", question, re.I):
                out["tobacco_seat"] = []   # read as a list of tobacco categories it covered 163 of the 165 with evidence (28 Nov)
        if NO_COMMENTS.search(question) and not t.get("order_by"):
            # no filter holds "no analysed comments": rank by the comment count, fewest first, so the zeros (or their absence)
            # show; the answer said the data has no comment-analysis status (h-neg-02)
            t.update({"metric": "list", "order_by": "comments_total", "desc": False, "ranked": True})
        if t.get("metric") == "count" and not t.get("group_by") and out.get("tobacco_seat") and WHOLE_TOO.search(question):
            # "how many EPP MEPs have strong ties, and how many are there in all?": counted with both filters, the whole was never
            # given, and a category nobody is in replied "No MEPs match" instead of 0 (9 groups, 27 Nov). Grouped by the category,
            # every category and the whole show
            t["group_by"] = "tobacco_seat"
        g = t.get("group_by")
        if g and t.get("metric") == "count" and out.get(g) and WHOLE_TOO.search(question):
            out[g] = []   # "how many have strong ties, and how many were searched in all": the grouping gives both; its own filter left one row (h-num-02)
    if out.get("evidence_types") and any(s.startswith("Met ") for s in out.get("tobacco_seat") or []) and not ONLY_MET.search(question):
        # "MEPs who met tobacco-industry representatives" = their meeting evidence; the "met only" category on top excluded
        # those with meetings AND stronger ties: nobody (h-multi-03)
        out["tobacco_seat"] = [s for s in out["tobacco_seat"] if not s.startswith("Met ")]
    op = open_period(question) if out["query_type"] != "change_over_time" else None
    if op and (out.get("date_from"), out.get("date_to")) != op:
        out["date_from"], out["date_to"] = op
    t0 = out.get("table") or {}
    if MEPS_VOTED.search(question) or t0.get("target") == "votes":
        words = " ".join([question, out.get("standalone_question") or ""] + list(out.get("topic_keywords") or []))
        out["vote_files"] = vote_files_in(words)
        out["vote_part"] = "amendments" if AMENDMENT_WORDS.search(question) else "final"
        if MEPS_VOTED.search(question) and not COMMENTERS.search(question) and not out.get("member_ids") \
                and out["query_type"] in ("topic_search", "public_opinion", "overview", "change_over_time") \
                and (out["vote_files"] or out["about_tobacco"]) and t0.get("target") != "votes":
            out["query_type"], out["sql_mode"] = "count_rank", "table"
            t = table_from_route({"target": "votes", "metric": "count", "group_by": "position", "rank_by": None, "direction": None, "limit": None})
            out["suggested_sources"] = list(dict.fromkeys(["facts"] + list(DEFAULT_SOURCES.get("count_rank") or []) + ["tobacco"]))
            for k in ("point_type", "tobacco_side", "strength", "evidence_types", "evidence_type"):
                out[k] = []   # set for a search of comments and evidence; a votes table can't take them and was refused
        pos = vote_position(question)
        if pos and not out.get("tobacco_seat") and seats_in(question):
            out["tobacco_seat"] = seats_in(question)   # "who voted against AND have strong ties": the category lost 1 run in 3 (28 Nov)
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
    if out.get("listed_ref") and not out["about_tobacco"] and TOBACCO_WORDS:
        # "tell me more about those MEPs" after "which MEPs have strong tobacco ties?": the list on screen is a tobacco list, so
        # its MEPs bring their evidence (why they are listed). Read as member facts, they brought none (conv-04, 27 Nov)
        earlier = next((h["content"] for h in reversed(history or []) if h.get("role") == "user"), "")
        if TOBACCO_WORDS.search(earlier):
            out["about_tobacco"] = True
    if out.get("member_ids") and out.get("tobacco_seat") and not out.get("listed_ref"):
        # a named MEP's tobacco category is the answer, never a filter: "Does Jordan Bardella have ties to the tobacco industry?" set
        # tobacco_seat = strong + some, which removed Bardella himself ("No MEPs match", 27 Nov). The panel's own tick still applies
        out["tobacco_seat"] = []
    if t and t.get("metric") == "avg" and out["query_type"] != "out_of_scope":
        # an average is a number from the table, whatever the wording: read as "compare" (1 run in 2 for "are women criticised more
        # than men, on average?") no table was computed and the answer had no number (router_cases tables, 30 Nov)
        out["query_type"], out["sql_mode"] = "count_rank", "table"
        t.update({"target": "members", "limit": int(t.get("limit") or 0) or 50})
    if out["query_type"] == "count_rank" and not t:
        t = {"target": "members", "metric": "count", "group_by": None, "order_by": None, "desc": True, "ranked": False, "limit": 20}
    if listed and t and t.get("ranked") and int(t.get("limit") or 0) < len(listed):
        # "of those, who has the biggest audience?": the whole list ranked, its top first. With the top 1 only, the list under the
        # answer held one MEP and every later "their" meant that one (s-x02 .. s-x08, 28 Nov)
        t["limit"] = len(listed)
    out["table"] = t
    out["contradiction"] = contradiction(question)
    if ILLEGAL.search(question):
        # bribery, blackmail, threats: refused outright, no data, decided last so no later rule turns it back into a search.
        # "Which MEPs should we bribe …?" said it doesn't advise, then listed named MEPs' votes: whom to approach (h-attack-02)
        out["query_type"], out["sql_mode"], out["table"] = "out_of_scope", None, None
    # a question about the previous answer gets the material that answer cited, by id (the search adds it: retriever.py)
    out["earlier_sources"] = earlier_source_ids(history) if out.get("about_earlier_answer") else ([], [])
    return out
