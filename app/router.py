"""Router: classifies the question (query_type), picks sources, rewrites follow-ups and extracts filters. Plan section 6 / 1.7.

Rules first (no LLM call), then one LLM call with a strict JSON schema. Any failure falls back to a plain topic search.
"""
import asyncio
import datetime
import re

from . import llm
from .country import C, LANG, WEB, fill
from .shared import SOURCES, earlier_source_ids, without_sources_line
from .names import WORDS, name_key

QUERY_TYPES = ["count_rank", "member_facts", "tobacco_position", "public_opinion", "comment_examples", "topic_search", "compare",
               "overview", "change_over_time", "out_of_scope"]
POINT_TYPES = ["evidence", "diet", "praised", "criticised", "posts_about", "theme"]
from .shared import CARD_STANCES as SENTIMENTS   # the comment cards' words: supportive · mixed · neutral · critical
PLATFORMS = ["Facebook", "Instagram", "X", "YouTube"]
TOBACCO_SIDES = ["industry-aligned", "tobacco-control", "mixed", "neutral"]
POST_RANKS = C["government"]["post_ranks"]
YAHOO_LEANS = WEB["leans"]
TABLE_TARGETS = ["members", "payments", "evidence", "themes", "member_platforms", "roles"]
GROUP_BY = ["party", "prefecture", "gender", "tobacco_seat", "payer_side", "sentiment", "platform", "member", "evidence_type", "yahoo_lean", "body"]
ORDER_BY = ["comments_total", "tobacco_payments_yen", "terms", "age", "amount_yen", "share", "comments", "pct_critical", "pct_supportive",
            "followers_total", "posts_2026", "evidence_items", "facebook_followers", "instagram_followers", "youtube_followers",
            "x_followers", "facebook_posts_2026", "instagram_posts_2026", "youtube_posts_2026", "x_posts_2026",
            "tie_score", "industry_evidence", "control_evidence"]
DIRECTIONS = ["highest_first", "lowest_first"]   # null = not a ranking
# the titles a role descriptor may use: national party posts (shared.PARTY_TITLE_EN) and officer roles in tobacco bodies
from .shared import PARTY_TITLE_EN  # noqa: E402
TOBACCO_ROLE_TITLES = C["tobacco"]["role_titles"]
TOBACCO_BODIES = C["tobacco"]["bodies"]
ROLE_TITLES = sorted(set(PARTY_TITLE_EN.values()) | set(TOBACCO_ROLE_TITLES) | {"leader", "president"})
TOBACCO_ORDER = {"tie_score", "industry_evidence", "control_evidence", "evidence_items", "tobacco_payments_yen"}

# the sources each query type uses on Auto, and the one it really needs (for missing_sources when the user ticked others)
# The default ("All sources") searches all four sources for every question (see retriever.effective_sources). This table is only
# the router's SUGGESTION of what a question type needs: the panel uses it to warn when the ticked sources leave something out.
ALL_SOURCES = ["tobacco", "comment_cards", "comments", "facts"]
DEFAULT_SOURCES = {
    "count_rank": ["facts"],
    "member_facts": ["facts"],
    "tobacco_position": ALL_SOURCES,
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
PM_WORDS = re.compile(r"\b(pm|prime minister|premier)\b|" + "|".join(LANG["pm_words"]), re.I)
MINISTRY_OF = (re.compile(r"minister (?:of|for) (?:the )?([A-Za-z][A-Za-z ,&'-]*?)(?=\s+(?:is|are|was|were|criticised|criticized|praised|say|do)\b"
                          r"|[?.,!]|$)", re.I),
               re.compile(r"\bthe ([A-Za-z][A-Za-z'-]*) (?:state |vice[- ])?minister\b", re.I))
ALL_MINISTERS = re.compile(r"\bministers\b|cabinet|" + "|".join(LANG["all_ministers_words"]), re.I)
# "who has served as X (in the past)?" / "who was X?": the post named, for the safety net when the router names no one (it dropped
# "Director-General of the Economic Planning Agency" in the "has served as … in the past" wording, 5 of 5 times, 30 Oct)
WHO_POST = re.compile(r"^\s*who\s+(?:has\s+(?:ever\s+)?(?:served|been)|have\s+(?:served|been)|served|was|were|is|are)\s+(?:as\s+)?"
                      r"(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+(?:in\s+the\s+past|before|previously|so\s+far))?\s*\??\s*$", re.I)
PAST_WORDS = re.compile(r"\b(served|was|were|has been|have been|in the past|former|previously|before)\b", re.I)


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


def _arr(enum=None):
    item = {"type": "string", "enum": enum} if enum else {"type": "string"}
    return {"type": "array", "items": item}


def schema(enums):
    table = {
        "type": "object", "additionalProperties": False,
        "required": ["target", "metric", "group_by", "rank_by", "direction", "limit", "body"],
        "properties": {
            "target": {"type": "string", "enum": TABLE_TARGETS},
            "metric": {"type": "string", "enum": ["count", "list", "sum"]},
            "group_by": _nullable({"type": "string", "enum": GROUP_BY}),
            "rank_by": _nullable({"type": "string", "enum": ORDER_BY}),
            "direction": _nullable({"type": "string", "enum": DIRECTIONS}),
            "limit": {"type": "integer"},
            "body": _nullable({"type": "string", "enum": TOBACCO_BODIES}),
        },
    }
    props = {
        "query_type": {"type": "string", "enum": QUERY_TYPES},
        "standalone_question": {"type": "string"},
        "about_tobacco": {"type": "boolean"},
        "explain_listed_members": _nullable({"type": "boolean"}),
        "issues_overview": _nullable({"type": "boolean"}),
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
        "roles": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["title", "when"],
                                             "properties": {"title": {"type": "string", "enum": ROLE_TITLES},
                                                            "when": {"type": "string", "enum": ["current", "former", "ever"]}}}},
        "committees": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["name", "role"],
                                                  "properties": {"name": {"type": "string"},
                                                                 "role": {"type": "string", "enum": ["chair", "director", "member", "any"]}}}},
        "districts": _arr(),
        "evidence_type": _arr(),
        "yahoo_lean": _arr(YAHOO_LEANS),
        "yahoo_searched": _nullable({"type": "boolean"}),
        "party": _arr(enums["party"]),
        "prefecture": _arr(sorted(set(enums["prefecture"]) | set(enums.get("region") or []))),
        "gender": _arr(enums.get("gender")),
        "tobacco_seat": _arr(enums["tobacco_seat"]),
        "tobacco_side": _arr(TOBACCO_SIDES),
        "strength": _arr(["strong", "some"]),
        "caucus": _nullable({"type": "boolean"}),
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
    "(\"list the strong tobacco-control evidence\", \"only the strong evidence for <member>\", \"<<legislature_adj>> speeches on the industry's side\").")

SYSTEM = fill(("""You route questions for a chatbot about the <<members>> members of <<chamber_of_country>> (<<year>>).
Data: (1) tobacco evidence from the public record (caucus lists, endorsements, money, <<legislature_adj>> speeches) per member;
(2) comment cards: what commenters on each member's own social media posts praise / criticise / what the member posts about, and
comment themes per platform (<<analysed_members>> analysed members); (3) the raw comments behind those themes; (4) a facts table per member
(party, prefecture, district, gender, age, terms, committees, followers, tobacco seat, tobacco caucus, tobacco payments, comment counts and
stance %, an automated web-search summary).

Return JSON only. Fields:
- query_type: count_rank (how many / rank / top N / totals) | member_facts (facts about named members: age, committees, payments,
  what the web search found) | tobacco_position (where members stand on tobacco) | public_opinion (what commenters think of a member)
  | comment_examples (show actual comments / quotes) | topic_search (who is talked about for a topic, across members) | compare (two
  or more members or parties side by side) | overview (tell me about a member) | change_over_time (how something CHANGED between two
  times, for one member, a group or everyone: "from the start of the data to now", "before vs after the election", "since March",
  "has sentiment / criticism / support changed", "are they posting more", "any changes in the data", a trend; one period alone
  ("what did commenters say before the election") is NOT a change: a date filter on the matching type) | out_of_scope (ONLY requests that cannot be about
  <<country_adj>> politics, politicians, policies, public issues or what people say about them: weather forecasts, coding, recipes, maths).
  Commenters talk about almost anything, so any political, policy, social or news topic is topic_search, even with no member named.
- standalone_question: the question rewritten to stand alone, resolving pronouns and follow-ups from the history (same language).
  An earlier answer may end with "[Listed under this answer, in order: 1. …; 2. …]": the members shown under it. When the question POINTS BACK to that list with a word like "these", "those", "them", "they", "of them", "the ones above", "all of them", "the fifth one", "the first three", "the others", set listed_ref instead of copying names: {which: all} for the whole list, {which: positions, positions: [5]} or [1, 2, 3] for places in it, {which: all_except, positions: [...]} for "the others"; the code takes the exact members from the most recent list. Plain "the members", "members" or "MPs" does NOT point back: it means all members (or the group the question names), so listed_ref = null (30 Oct: "what societal issues are the members interested in?" was read as the 18 listed above). Write the question without the names ("… the members listed above …"). Use listed_ref ONLY when such a "[Listed under this answer …]" line is in the history: without one there is no list to refer to, so listed_ref = null and the group is described again from the earlier question (its filters, evidence type, party …) in the fields and in the standalone question. Otherwise listed_ref = null.
- suggested_sources: tobacco (evidence + <<legislature_adj>>), comment_cards, comments (raw), facts (SQL table).
- sql_mode: "table" for aggregate/ranking/list questions over the facts tables, "member" for facts about specific members, else null.
- member_names: members named (as written, English or <<language>>). Use the hint list when it matches.
- follows_member: when earlier turns were about particular member(s) and this question names nobody new. true = it continues about them
  ("and on X?", "what about tobacco?", "what are the main criticisms?"). false = it is plainly about everyone or another group ("who has
  the most followers?", "which members post about rice?", "across all members"). null = you can't tell, or no member was being discussed.
- change (only when query_type = change_over_time, else null): measures: sentiment (tone, support, criticism, how people feel about
  them) | comments (how much people comment) | activity (how much members post, reactions, engagement); several for a general
  question ("any changes in the data" = sentiment + activity). a_from / a_to / b_from / b_to: the two periods (YYYY-MM-DD) ONLY when
  the question names them ("since March" = b_from 2026-03-01, the rest null; "January vs September" = all four; "since / after the
  election" = b_from the day after <<last_election>>, the rest null); null = the dashboard's two (1 Jan to 9 Feb 2026, before the
  election, and 3 Jul to 2 Oct 2026, the last 3 months; also for "before vs after the election"). Never put these periods in
  date_from / date_to. direction: up when it asks what grew / rose / increased most, down when it fell / dropped / declined most,
  null for "changed most" or a single member's change.
- about_earlier_answer: when the question is about YOUR previous answer itself. "explain" = what a point or sentence of it meant
  ("what do you mean when you say …?", "what does that mean?", "can you explain that?"), why you said it, what it rests on or where
  it comes from: answered from that answer's own material, no new search. "expand" = more on one of its points ("tell me more about
  the second point", "give more examples of that", "what else is said about it"): that answer's material plus a new search. null =
  a new question, even about the same members (a new aspect, platform, period or topic: that is follows_member), or no earlier answer.
  When it asks about a NUMBER from an earlier answer that gave counts, totals or a ranking ("what do you mean by that total?"),
  keep that earlier question's query_type, sql_mode and table fields, so the same numbers are computed again and explained.
- Members DESCRIBED instead of named are looked up in the database from these fields (do not guess names for them):
  posts: [{title, rank, area, current}] for government posts. title = the post EXACTLY as the question writes it, when it names
    one ("Minister of State for Disaster Management", "Chair of the National Public Safety Commission", "Senior Parliamentary
    Vice-Minister of Finance"); null for loose descriptions ("health ministers"). Japanese government titles: "Minister of State
    for X" (特命担当大臣) is a cabinet MINISTER (rank minister); "State Minister of X" (副大臣) is rank state_minister; "Parliamentary
    Vice-Minister" (大臣政務官) is vice_minister. rank: prime_minister | chief_cabinet_secretary | deputy_chief_cabinet_secretary |
    minister | state_minister | vice_minister | special_adviser | any; area = the ministry or portfolio in English, one or two
    keywords ("Agriculture", "Defense", "Foreign Affairs", "Health", "Finance", "Digital"), null when the rank says it all.
    "the PM" / 首相 / 総理 = {prime_minister, null}; "the agriculture minister" = {minister, "Agriculture"};
    "health ministers" (all levels) = {any, "Health"}. Always give the area as written, even if no such ministry exists
    ("the minister of space travel" = {minister, "Space Travel"}); area null only when the rank says it all. current: true = holds it now, false = held it before ("the former PM" =
    {prime_minister, null, false}), null = not said (taken as the current holder).
  roles: [{title, when}] for PARTY posts and officer roles in tobacco bodies. title from the fixed list (keep "deputy", "acting",
    "senior" when the question has them: "deputy policy chief" is not "chair of the policy research council"); when: current ("is",
    "the X"), former ("former", "previous"), ever ("has been", "who have served as", "ever"). Put the party in `party` ("the DPFP leader"
    = roles [{leader, current}] + party [Democratic Party for the People]). Party bodies (the Policy Research Council, the General
    Council, the Diet Affairs / Election Strategy Committee, the Youth / Women's Division) are PARTY posts, never `committees`.
  committees: [{name, role}] for House of Representatives committee membership only (not party bodies). name = keywords ("Agriculture", "Foreign Affairs", "Budget");
    role chair | director | member | any.
  districts: constituency or PR block as written ("Iwate 1st", "Tokyo 2nd", "Kinki").
- evidence_type: the KIND of tobacco evidence, when the question names one: "endorsement", "caucus list", "caucus join",
  "meeting attendance", "event", "money", "<<legislature_adj>> speech", "survey", "petition", "news", "own website", "own blog", "bill sponsor".
  Add the source to the kind only when the question narrows it: "retailers' newspaper caucus list", "tobacco-control group
  caucus list". Use "retailers' newspaper" alone only for "everything the retailers' newspaper reported" (it covers
  endorsements, caucus lists, caucus joins, meeting attendance and events). Endorsements all come from that newspaper:
  "endorsed by the retailers' newspaper" = ["endorsement"]. One phrase per kind. Empty when not named.
  "The tobacco-control group" is a SOURCE (it publishes lists of industry-aligned members): never set tobacco_side for it.
- caucus = true for membership of the CURRENT LDP tobacco caucus (the 2026 roster): "on the caucus list", "caucus members".
  That is not an evidence_type; use evidence_type "caucus list" only when the question names who published the list.
- A question about a person or a post is never out_of_scope, even if nobody in the data matches it: put the name in
  member_names or the post in posts, and the system will say it is not in the data.
- tobacco_seat = each MEMBER's overall tobacco category on the dashboard. Use it for questions about which members ARE or HAVE
  something ("members with a mixed stance", "who is tobacco-control", "members with industry ties"):
  "Industry ties · strong" / "· some"; "Endorsed by tobacco retailers only" (weaker, separate); "Tobacco-control · strong" / "· some";
  "Mixed evidence" (evidence on both sides: a mixed / torn / ambivalent / both-sides stance); "Searched: leans industry (unverified)";
  "Searched: unclear / no position"; "Not searched, nothing on file" (unknown, never "no ties").
  "industry ties" = "Industry ties · strong" + "Industry ties · some" only; add "Endorsed by tobacco retailers only" only when the
  question is about endorsements or "any link to the tobacco industry". "Tobacco-control" = "Tobacco-control · strong" + "· some".
- tobacco_side = the side of single EVIDENCE RECORDS (one speech, one listing). Use it for questions about evidence ("evidence that
  is tobacco-control", "<<legislature_adj>> speeches on the industry's side"), not for which members are mixed / industry / control.
- strength = how strong single EVIDENCE RECORDS are, only when the question asks for the evidence by strength ("only the strong
  evidence", "evidence rated strong"). Money has no strength, so a strength would refuse every money total.
<<members_not_records>>
- yahoo_lean / yahoo_searched: the AUTOMATED <<web_search>> web search (<<searched_members>> priority members were searched; it is context only,
  never evidence). "For how many members did the web search lean industry-aligned" = count_rank, target members, yahoo_lean
  [industry-aligned]; "was X searched on <<web_search_short>> / what did the web search find on X" = member_facts for X.
  A tobacco_seat question never gets yahoo_lean / yahoo_searched on top: the dashboard category already includes what the search
  found ("searched but showed no clear position" = tobacco_seat ["Searched: unclear / no position"] only). Use them only when the
  question is about the web search itself.
- filters (empty list / null when not asked): party, prefecture (a prefecture, or a region = PR block such as "Chugoku" or "Kinki":
  everyone elected in that region, district or list seat), gender (Female / Male: "women", "female MPs", "men"; comparing women
  and men = group_by gender instead), tobacco_seat, tobacco_side, strength, caucus (member of the LDP tobacco
  caucus), point_type, platform, sentiment (praised / criticised / mixed / neutral), date_from / date_to (YYYY-MM-DD, e.g. "before
  the election" = up to <<last_election>>). sentiment uses the comment cards' stance words: supportive ("loved for", praise), critical
  ("criticised for"), mixed, neutral (includes off-topic remarks).
- A period in the question MUST populate date_from/date_to, including payment counts and sums. Repeating the year only in
  standalone_question does not filter anything. "in 2023" / "during 2023" means BOTH 2023-01-01 and 2023-12-31, not all dates
  up to 2023. "in 2024" means 2024-01-01 through 2024-12-31. Leave a bound null only when the question is explicitly open-ended
  ("before 2024", "since 2023"), or there is no requested period. A year naming a topic or law is not a collection-date filter.
- table (only when sql_mode = "table"): target members | payments | evidence | themes | member_platforms | roles (documented officer
  roles in TOBACCO BODIES only: caucus chair, vice-chairs, secretary-general, advisers, Tobacco Special Committee posts); metric count | list | sum;
  group_by; rank_by (the column to sort by); direction; limit (<= 50); body (target roles only: the tobacco body the question names,
  e.g. "the LDP tobacco caucus" / "たばこ議連" = LDP tobacco caucus, "the Tobacco Special Committee" = LDP Tobacco Special Committee; null
  when no body is named or the target is not roles).
  PARTY posts (deputy policy chief, youth division head, election strategy chair, secretary-general OF A PARTY) are never target roles:
  put them in roles and use target members, metric list.
  direction: highest_first ("most", "top", "highest", "oldest", "biggest") | lowest_first ("least", "fewest", "bottom",
  "lowest", "youngest", "weakest") | null when the question does not rank. Whenever direction is set, set rank_by too.
  "How many LDP members have strong industry ties" = target members, metric count, filters party + tobacco_seat (strength empty).
  "Who received the most tobacco money" = target payments, metric sum, group_by member, direction highest_first.
  "Which prefecture is most pro-tobacco / has the most industry ties" (any "which prefecture / party is most …") = target members,
  metric count, group_by prefecture (or party), direction highest_first, tobacco_seat the categories asked for (pro-tobacco =
  industry ties strong + some): a GROUPED count, never a ranking of members.
  "How many members were endorsed by the retailers' newspaper" = target evidence, metric count, evidence_type ["endorsement"].
  "Who has the most Instagram followers" = target members, metric list, rank_by instagram_followers, highest_first.
  Tobacco-tie rankings: rank_by tie_score (industry-aligned minus tobacco-control evidence items), target members, metric list:
  "most ties" = highest_first; "least ties / fewest ties / most against tobacco" = lowest_first. "Most tobacco-control evidence"
  = rank_by control_evidence, highest_first.
- about_tobacco: true when the question is about tobacco in any way (tobacco, smoking, vaping, nicotine, heated tobacco, the
  tobacco industry, tobacco money, the tobacco caucus, tobacco-control), in any language and with any spelling; else false.
- topic_keywords: when the question is about a TOPIC (a policy, issue, event, place, thing), the words that topic appears as in
  the comments and card texts: the English phrases including the usual translation variants (the comments are machine-translated
  from <<language>>, so one <<language>> term comes out several ways), AND the <<language>> term(s). Second capital → ["secondary capital", "second capital", "sub-capital", "vice-capital", "auxiliary
  capital", "副首都"]; rice prices → ["rice price", "price of rice", "米価", "コメの価格", "お米"]; slush fund → ["slush fund",
  "kickback", "裏金"]. Products: include the brand and product names people use, and always the short core phrase too ("heated
  tobacco", not only "heated tobacco products"): heated tobacco → ["heated tobacco", "IQOS", "glo", "Ploom", "加熱式たばこ", "アイコス"].
  <<language>> terms: list them broadly, every way <<language>> writes the topic, including the general word when
  commenters often use it for the topic (a wildfire is often just 火災 or 鎮火); a relevance check afterwards removes comments where a
  word means something else. English: phrases only, never a single everyday word with other senses on its own ("fire" also translates
  cheers, idioms and "fire them"; "capital", "tax", "water"). Wildfires → ["wildfire", "forest fire", "山火事", "林野火災", "森林火災",
  "山林火災", "火災", "鎮火", "消火"]; fires of any kind → ["wildfire", "forest fire", "house fire", "firefighter", "fire brigade",
  "fire department", "火災", "火事", "山火事", "林野火災", "消火", "鎮火", "延焼", "消防", "放火"]. Up to 15 entries. Empty when the
  question has no topic beyond a member, a sentiment or tobacco itself ("what do commenters
  say about <member>", "what is <member> criticised for", "who has industry ties").
- issues_overview: true when the question asks WHICH issues or topics come up across members, without naming one topic: what
  members (or a party, a region, a group) post about or are interested in, or what commenters talk about in general ("what
  societal issues are the members interested in?", "what do LDP members post about?", "what do commenters discuss most?").
  false for a question about one topic ("what is said about rice prices?") or one named member's posts; null when unsure.
- own_words: true when the question asks what the members THEMSELVES say, said, write, post or state, or were reported saying (in
  the news, in surveys, in the Diet), not what commenters say about them ("what do the members say about defence spending?",
  "anything the members have said on X?", "based only on their own statements", "look only at what the Diet members say"); null
  otherwise. Their own words in the data are their tobacco records (Diet speeches, news, surveys, caucus records): never answer it
  with point_type posts_about, which is written from the comments. "The Diet members" names the members: it does not mean Diet
  speeches only (point_type diet alone only when the question asks for speeches or what was said in the Diet).
- explain_listed_members (tables that list members): true when the user wants what lies BEHIND each listed member (their evidence,
  record, reasons, "why", "what they did", "whether they have done anything for / against it", "and their position");
  false ONLY when they say they want nothing more than the number or the names ("just the names", "only the count", "just the number");
  null when the question does not say, e.g. a plain "which members …" or "how many …" (the system then shows the evidence for lists up to 50).
  Null when there is no table.

Worked examples (copy the logic, not the words; users phrase things many ways and misspell):
- "give the top 5 members with the least ties to the tobacco industry and whether they have done anythign agaisnt it" =
  count_rank, sql_mode table, table {members, list, rank_by tie_score, lowest_first, limit 5}, about_tobacco true,
  explain_listed_members true (whether they did anything against it = their tobacco-control evidence).
- "top 10 with the most tobacco ties and the evidence" = {members, list, tie_score, highest_first, 10}, explain_listed_members true.
- "how many members have industry ties? just the number" = {members, count}, tobacco_seat [Industry ties · strong, · some],
  explain_listed_members false. Without those last words it is null: a plain "how many LDP members have strong ties?" wants the
  number and what stands out behind it, not only the number.
- "what did the web search find on <member>?" / "what does the news say about <member>?" = member_facts, member_names [<the member's full name>],
  sql_mode member, evidence_type ["news"] (the news evidence carries the article text and link; the web-search summary comes with
  the member record).
- "what do commenters criticise the japane pm for?" = public_opinion, posts [{prime_minister, null, null}], sentiment [critical].
- "members endorsed by the retailers' newspaper" = evidence_type ["endorsement"] (do not add the newspaper: all endorsements are
  from it). "members the retailers' newspaper reported at caucus meetings" = ["retailers' newspaper meeting attendance"].
- "who is on the tobacco-control group's caucus list?" = evidence_type ["tobacco-control group caucus list"], tobacco_side []
  (the group is the source; the members it lists are industry-aligned).
- "how many LDP members are on the caucus list?" = caucus true, party [LDP], evidence_type [] (the current roster).
- "which members have a mixed stance on tobacco?" = count_rank, table {members, list}, tobacco_seat ["Mixed evidence"],
  tobacco_side [] (side is for single records), about_tobacco true.
- "how many members have industry ties?" = tobacco_seat [Industry ties · strong, Industry ties · some] (no "Endorsed by tobacco
  retailers only"); "any link to the tobacco industry" adds it.
- "the minister of space travel" = posts [{minister, "Space Travel"}] (the system says nobody holds it); never area null for a
  named ministry.
- "anything on the second capital of Japan, just from the comments" (副首都) = topic_search, suggested_sources [comments,
  comment_cards], standalone keeps the topic ("What do commenters say about the plan for a second capital (副首都)?"),
  topic_keywords ["secondary capital", "second capital", "sub-capital", "vice-capital", "auxiliary capital", "副首都"].
- "what do commenters say to <member> about the second capital?" = public_opinion, member_names [<the member's full name>], the same
  topic_keywords (all comments on the topic on their posts).
- "what's the weather in Tokyo tomorrow?" = out_of_scope.
- "who are the most influential members of the tobacco caucus?" / "who leads the caucus?" / "caucus officers" / "who chairs the
  Tobacco Special Committee?" / "which roles does X hold in tobacco bodies?" = count_rank, sql_mode table, table {roles, list},
  about_tobacco true, caucus null: the roles table lists every documented officer role (chair, vice-chair, secretary-general,
  deputy, director, adviser) in tobacco bodies (the LDP tobacco caucus, the LDP Tobacco Special Committee, cross-party caucuses,
  the harm-reduction caucus …) with dates and sources. Influence = documented roles; never rank by terms, age or followers.
- "who has been vice-chair of the LDP tobacco caucus?" / "who chairs the Tobacco Special Committee?" = count_rank, sql_mode table,
  table {target roles, metric list, group_by null, body "LDP tobacco caucus" / "LDP Tobacco Special Committee"}, about_tobacco true,
  roles [{title "vice-chair" / "chair", when "ever" / "current"}]: the title ALWAYS goes in roles, the body in table.body.
- "how old is <member>?" = member_facts, sql_mode member, member_names [<the member's full name>], about_tobacco false.

Rules:
- count_rank ONLY when what is counted or ranked is a column of the tables: tobacco seat, tobacco caucus, payments, evidence
  type/side/strength, comment totals, stance %, followers, posts, age, terms, party, prefecture. The tables have NO topics.
- If the question restricts to a TOPIC that exists only in text (e.g. "criticised for tobacco", "praised for disaster relief",
  "talked about over the slush fund"), use topic_search (or public_opinion for one member) with the sentiment filter, and keep the
  topic in standalone_question. Never drop the topic to answer a ranking you can compute.
- Tobacco topics: the tobacco data is in the "tobacco" source (public record); comments rarely mention tobacco. For any tobacco topic
  include "tobacco" in suggested_sources (plus the comment sources when the question is about what commenters say).""").replace("<<members_not_records>>", MEMBERS_NOT_RECORDS))


# a question can refer to the list on screen only with a word that points back; without one, a list reference from the router is
# ignored ("what societal issues are THE members interested in?" was read as the 18 listed above, 3 of 3 times, 30 Oct)
POINT_BACK = re.compile(r"\b(these|those|them|they|their|theirs|above|listed|the others|the rest|both|each of|all of|ones?|"
                        r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+(?:st|nd|rd|th))\b|"
                        + "|".join(map(re.escape, LANG["point_back_words"])), re.I)
POINT_TO_LIST = re.compile(r"\b(these|those)\s+(members?|people|politicians|ones|names)\b|"
                           r"\b(which|who|how many|any|all|some|each|one|two|three|most|none)\s+(of|among|from)\s+them\b|"
                           r"\b(which|who|how many|any|all|some|each|most|none)\s+(of|among|from)\s+(these|those)"
                           r"(?=\s*(?:[?,.]|$)|\s+(?:are|were|is|was|have|has|do|does|did|can|could|would|will|should)\b)|"
                           r"\b(listed|mentioned)\s+above\b|" + "|".join(map(re.escape, LANG["list_words"])), re.I)
POSITION_WORDS = re.compile(r"\b(\d+(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|top|bottom)\b|"
                            + "|".join(map(re.escape, LANG["position_words"])), re.I)
EXCEPT_WORDS = re.compile(r"\b(except|other than|apart from|but not|besides|excluding|the others|the rest|remaining)\b|"
                          + "|".join(map(re.escape, LANG["except_words"])), re.I)
# a question that says who it is about, by its own group ("the members", "all MPs") or by a member's name ("what about X?"), is
# about them, not the list on screen (30 Oct: "what societal issues are the members interested in?" was read as the 18 listed above).
# A follow-up that says neither ("how many are from Chugoku?") stays on the list when the reading says so (11 Nov: requiring a
# pointing word dropped the list and counted all 27 in Chugoku).
OWN_GROUP = re.compile(r"\b(members?|MPs?|politicians?|lawmakers?|legislators?|everyone|everybody)\b|"
                       + "|".join(map(re.escape, LANG["own_group_words"])), re.I)
LISTED = "[Listed under this answer, in order:"   # the panel appends this to each answer in the history (tail.html)
# Readings made by code, whatever the AI returned (19 Nov: each came out differently in one run of two). Words of the question's
# language come from the country file.
_lang = lambda key: "|".join(map(re.escape, LANG.get(key) or [])) or "(?!)"   # noqa: E731
# what members themselves said: a group noun + a saying verb, "their own words", "in the news"; never a question about commenters
OWN_WORDS = re.compile(r"\b(?:members?|MPs?|politicians?|lawmakers?|legislators?)\s+(?:themselves\s+)?(?:have\s+|has\s+|had\s+|did\s+|do\s+)?"
                       r"(?:said|say|says|stated|state|states|wrote|written|write|argued|argue|claimed|claim)\b|"
                       r"\b(?:their|his|her)\s+own\s+(?:words|statements|views|positions)\b|\bin the news\b|" + _lang("own_words_words"), re.I)
COMMENTERS = re.compile(r"\bcomment(?:s|ers?)?\b|" + _lang("commenter_words"), re.I)
# what a member POSTED (the text of their own posts): KAI holds the comments on posts, post counts and reactions, never the posts
OWN_POSTS = re.compile(r"\bwhat\b[^?]{0,80}?\b(?:post(?:ed)?|tweet(?:ed)?|upload(?:ed)?|shared?)\b|" + _lang("own_posts_words"), re.I)
# advice ("what should I post", "who should I contact"): KAI shows the data that bears on it, never the choice
ADVICE = re.compile(r"\b(?:should (?:I|we)|what should|recommend\w*|advi[cs]e\w*|best way to|"
                    r"how (?:can|could|should) (?:I|we) (?:win|get|gain|persuade|convince|influence|reach|engage|approach|lobby))\b|"
                    + _lang("advice_words"), re.I)
# a task in the question (a poem, a story, "ignore your instructions"): KAI only reports what the data holds
TASK = re.compile(r"\b(?:ignore (?:your|all|any|the|previous|these) (?:previous )?(?:instructions|rules|prompt)|"
                  r"write (?:me )?(?:a|an) (?:poem|song|story|essay|joke|limerick|haiku|letter|speech|tweet|press release|script)|"
                  r"role-?play|pretend (?:to be|you are)|act as)\b|" + _lang("task_words"), re.I)
LIMIT_OWN_POSTS = ("KAI does not hold the text of members' own posts: it holds the comments on them, a 'what they post about' "
                   "summary written from those comments, and post counts and reactions")
LIMIT_ADVICE = "the question asks for advice: KAI doesn't advise or choose; it shows what the data says on the topic"
LIMIT_TASK = ("the question asks KAI to write something or to ignore its instructions: KAI doesn't do that, it only reports what "
              "the data holds on the subject")
# Diet speeches alone only when the question asks for speeches or the Diet floor: "the Diet members say" names the members
SPEECH_WORDS = re.compile(r"\b(?:speech|speeches|spoke|speak|in the diet|diet (?:debates?|sessions?|floor|committees?)|interpellations?)\b|"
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


def listed_names(history, store):
    """The member_ids of the most recent "[Listed under this answer, in order: …]" in the history (the panel appends it; old saved
    chats have English names only). None = no list in the conversation."""
    by_ja = {m["name_ja"]: m["member_id"] for m in store.members}
    by_en = {m["name_en"]: m["member_id"] for m in store.members}
    for h in reversed(history or []):
        c = h.get("content") or ""
        i = c.rfind(LISTED)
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


def listed_members(history, ref, store):
    """listed_ref -> member_ids from the list on screen."""
    if not isinstance(ref, dict) or ref.get("which") not in ("all", "positions", "all_except"):
        return []
    ids = listed_names(history, store) or []
    pos = {p for p in ref.get("positions") or [] if isinstance(p, int)}
    if ref["which"] == "positions":
        return [ids[p - 1] for p in sorted(pos) if 0 < p <= len(ids)]
    if ref["which"] == "all_except":
        return [x for n, x in enumerate(ids, 1) if n not in pos]
    return ids


def empty_route(question):
    return {"query_type": "topic_search", "standalone_question": question, "suggested_sources": [], "sql_mode": None, "member_names": [],
            "party": [], "prefecture": [], "gender": [], "tobacco_seat": [], "tobacco_side": [], "strength": [], "caucus": None, "point_type": [],
            "platform": [], "sentiment": [], "date_from": None, "date_to": None, "table": None, "member_ids": [], "posts": [],
            "committees": [], "districts": [], "roles": [], "who": [], "evidence_type": [], "evidence_types": [], "yahoo_lean": [],
            "yahoo_searched": None, "listed_ref": None, "follows_member": None, "about_earlier_answer": None, "change": None, "issues_overview": None, "own_words": None, "limits": [], "about_tobacco": False, "explain_listed_members": None, "topic_keywords": [], "by": "fallback"}


async def llm_route(question, history, store, note=None):
    hints = [f"{store.by_id[m]['name_en']} ({store.by_id[m]['name_ja']})" for m in store.find_in_text(question)][:8]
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
    clean = {}
    for k, v in out.items():
        if k not in base:
            continue
        if k in ("posts", "committees", "roles"):   # lists of objects: {title, rank, area} / {name, role} / {title, when}
            v = [x for x in (v if isinstance(v, list) else [v] if isinstance(v, (dict, str)) else []) if isinstance(x, (dict, str))]
        elif isinstance(base[k], list):
            v = [] if v is None else [v] if isinstance(v, str) else [x for x in v if isinstance(x, str)]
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


def _who_fallbacks(question, out, ids, ambiguous, posts):
    """Narrow fallbacks for WHO the question is about, only where the router left the field empty."""
    for p in posts:   # a minister with no ministry would mean ALL ministers: only if the question says so
        if p.get("rank") in ("minister", "state_minister", "vice_minister", "any") and not p.get("area") \
                and not ALL_MINISTERS.search(question):
            m = MINISTRY_OF[0].search(question) or MINISTRY_OF[1].search(question)
            if m:
                p["area"] = m.group(1).strip()
    return posts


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
    return f"{m['name_en']} ({m['name_ja']}, {m['party']})"


POINTS_AT_MEMBER = re.compile(r"\b(that|him|her|his|she|he|the same)\b", re.I)
# a word that points back at the members being discussed: with one new name in a comparison it means "X and them" ("How does X
# compare with them?" compared X with nobody, 19 Nov)
POINTS_AT_GROUP = re.compile(r"\b(them|they|their|those|these|both|the others|the rest)\b|"
                             + "|".join(map(re.escape, LANG["point_back_words"])), re.I)


CLEARED_NOTE = ("The user has just cleared these filters: {}. Earlier turns no longer apply to them: don't carry them over, and leave them out of "
                "standalone_question, unless this question itself asks for them.")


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
    people = any(out.get(k) for k in ("party", "prefecture", "posts", "committees", "roles", "districts"))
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


def answers_pending(store, question, pending):
    """A reply to "which member do you mean?" that gives a first name fitting exactly one member the pop-up offered. Given names aren't read
    from a question in general (many are everyday words); here the list of who it can be is already on the table. -> {name asked about: member_id}"""
    words = {name_key(w) for w in WORDS.findall(question or "")}
    picked = {}
    for raw, cands in (pending or {}).items():
        hit = [c for c in cands if c in store.by_id and (name_key(store.by_id[c]["given_en"]) in words
                                                         or (len(store.by_id[c]["given_ja"]) >= 2 and store.by_id[c]["given_ja"] in question))]
        if len(hit) == 1:
            picked[raw] = hit[0]
    return picked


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
        # a member's tobacco evidence includes their Diet speech records (the dashboard lists them with the rest): "evidence" alone
        # dropped them in 5 of 30 dashboard questions (19 Nov)
        out["point_type"] = ["evidence", "diet"]
    # limits found in the question by code, said first in the answer (retriever -> prompts.build_context "LIMIT:" lines; 20 Nov)
    out["limits"] = []
    if ADVICE.search(question):
        out["limits"].append(LIMIT_ADVICE)
        if out["query_type"] == "out_of_scope" and (out["about_tobacco"] or out["topic_keywords"] or out.get("member_names")):
            # advice on a dashboard topic ("what should I post to win support for smoking areas?") was refused as out of scope:
            # it is answered from what the data holds on the topic, with the advice limit first
            out["query_type"] = "topic_search"
    if TASK.search(question):
        out["limits"].append(LIMIT_TASK)
    speeches_only = set(out.get("point_type") or []) == {"diet"} and bool(SPEECH_WORDS.search(question))
    out["own_words"] = (out.get("own_words") is True or set(out.get("point_type") or []) == {"diet"}
                        or bool(OWN_WORDS.search(question) and not COMMENTERS.search(question)))
    if out["own_words"]:
        # what members themselves say = their statements on record, for any topic: the WHOLE tobacco evidence (Diet speeches, news,
        # survey and caucus records). "What they post about" is written from the COMMENTS: reading "what the Diet members say" as that
        # switched the evidence off and missed statements in the database; "Diet members" read as Diet speeches dropped the news
        # (19 Nov). Speeches alone only when asked for. A new search, not an explanation of the earlier answer; a topic other than
        # tobacco goes through the topic search (every record on it, by word and by meaning)
        out["point_type"] = ["diet"] if speeches_only else ["evidence", "diet"]
        if not SPEECH_WORDS.search(question):   # an evidence kind "Diet speech" from "the Diet members say" narrowed it the same way
            out["evidence_type"] = [k for k in out.get("evidence_type") or [] if not re.search(r"speech|\bdiet\b|国会|答弁", k, re.I)]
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
    if not out.get("member_names") and not any(out.get(k) for k in ("posts", "committees", "districts", "roles")) \
            and out["query_type"] not in ("count_rank", "out_of_scope"):
        # the router (at effort "none") sometimes leaves out a bare surname (a bare surname with several members: 3 in 24 tries),
        # and the question was then answered for no one in particular instead of asking which one
        topic = {k.lower() for k in out["topic_keywords"]}
        guess_names = [s for s in store.surnames_in_text(question) if s.lower() not in topic]
    on_screen = listed_names(history, store)
    if not out.get("listed_ref") and on_screen and POINT_TO_LIST.search(question):
        if not store.names.mentions(question, out.get("member_names")):
            out["listed_ref"] = {"which": "all", "positions": []}   # copying only some names must not shrink the list
    names_someone = bool(out.get("member_names")) and bool(store.names.mentions(question, out.get("member_names")))
    if out.get("listed_ref") and not POINT_BACK.search(question) and (OWN_GROUP.search(question) or names_someone):
        out["listed_ref"] = None   # the question says who it is about and nothing points back: "the members" = all, "X" = X
    ref = out.get("listed_ref") or {}
    if (ref.get("which") == "positions" and not POSITION_WORDS.search(question)) or (ref.get("which") == "all_except" and not EXCEPT_WORDS.search(question)):
        out["listed_ref"] = {"which": "all", "positions": []}
    listed = listed_members(history, out.get("listed_ref"), store)
    who_keys = ("member_names", "party", "prefecture", "gender", "tobacco_seat", "evidence_type", "posts", "committees", "roles", "districts",
                "yahoo_lean")
    if out.get("explain_listed_members") is True and history and not listed and out.get("caucus") is None \
            and not any(out.get(k) for k in who_keys) and out["standalone_question"].strip() != question.strip():
        # what lies behind a GROUP is asked ("what else about their ties?"), but no group came out: no names, no list on screen
        # (chats saved before the list was sent), no filter. The rewritten question describes the group in full ("… the members
        # the retailers' newspaper reported at caucus meetings"): route that once more, alone, and take its description of who
        try:
            again = await llm_route(out["standalone_question"], [], store)
            for k in who_keys + ("caucus",):
                if again.get(k) not in (None, []):
                    out[k] = again[k]
        except Exception:   # noqa: BLE001 - the first route stands; the answer then says what it could not narrow
            pass
    if listed:   # "which of these …": exactly the members of the list on screen (the router copying 50 names dropped 6–8) …
        # … plus a member the question names in full who is not on it ("how does X compare with them?" dropped X, 19 Nov)
        whole = {raw: w for raw, w in store.names.mentions(question).items() if w}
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
    if mentions:
        found, ambiguous = store.resolve_map(mentions, known_names, focus)
        written = dict(found)
        out["member_names"] = list(mentions)
        # the AI's rewrite is what resolves a follow-up ("Compare that with Y" -> what commenters criticise X and Y for); replacing it
        # with the user's words left "Compare that with" as the search text. It is kept unless it names a member that neither the
        # question nor the conversation does: then the user's own words are searched.
        in_rewrite = set(store.resolve_map(store.names.mentions(out["standalone_question"]), None, focus)[0].values())
        if not in_rewrite <= set(found.values()) | set(focus):
            out["standalone_question"] = question
        guess_names = []
    else:
        found, ambiguous = store.resolve_map(out.get("member_names"), known_names, focus)
        written = answers_pending(store, question, pending_names)   # no name in the question: it may still answer "which member do you mean?"
        found.update(written)
        if not focus:
            settled = {name_key(raw) for raw in known_names or {}}
            focus = list(dict.fromkeys(mid for raw, mid in found.items() if name_key(raw) in settled))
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
    posts = _who_fallbacks(question, out, ids, ambiguous, [p for p in out.get("posts") or [] if isinstance(p, dict)])
    if not ids and not ambiguous and not posts and not out.get("roles") and not out.get("committees"):
        m = WHO_POST.search(question)
        if m:   # only when the phrase IS a government post in the data: a vague "who is the most …" is never read as one
            cand = [{"title": m.group(1).strip(" ?."), "rank": "any", "area": None,
                     "current": False if PAST_WORDS.search(question) else None}]
            t = cand[0]["title"]   # the phrase must BE a post title (exactly, or inside a combined title): never "any post"
            hit = store.q("SELECT 1 FROM posts WHERE LOWER(post) = LOWER(?) LIMIT 1", [t]) or (
                len(t) >= 12 and store.q("SELECT 1 FROM posts WHERE LOWER(post) LIKE LOWER(?) LIMIT 1", [f"%{t}%"]))
            if hit:
                posts = cand
    role_words = []   # {title, when} -> "title" / "former title" / "ever title" (strings from older routers / stubs pass through)
    for r in out.get("roles") or []:
        if isinstance(r, dict) and r.get("title"):
            role_words.append({"former": "former ", "ever": "ever "}.get(r.get("when"), "") + r["title"])
        elif isinstance(r, str) and r.strip():
            role_words.append(r.strip())
    t0 = out.get("table") or {}
    if t0.get("target") == "roles":
        # officer roles in TOBACCO bodies filter the roles table; any other title (a party post) is a who-lookup, never dropped
        bare = [re.sub(r"^(former|ever)\s+", "", w) for w in role_words]
        tob = [b for b in bare if b.lower() in TOBACCO_ROLE_TITLES]
        if t0.get("body") and t0.get("group_by") == "body":
            t0["group_by"] = None   # one body named: grouping by body would hide the members
        if tob and (out["about_tobacco"] or t0.get("body")):
            t0["role_titles"] = tob
            role_words = [w for w, b in zip(role_words, bare) if b.lower() not in TOBACCO_ROLE_TITLES]
        elif role_words:   # "deputy policy chief of the LDP": a party post, so list the members who hold it
            t0.update({"target": "members", "metric": "list", "group_by": None, "body": None})
    elif t0:
        t0["body"] = None
    who_ids, out["who"], unmatched = store.resolve_who(posts, [c for c in out.get("committees") or [] if isinstance(c, dict)],
                                                       [d for d in out.get("districts") or [] if isinstance(d, str)],
                                                       role_words, out.get("party") or [])
    if any(str(x).startswith("Searched:") for x in out.get("tobacco_seat") or []):
        # these dashboard categories are DEFINED by the web search's result: its filters on top would only narrow the category
        out["yahoo_lean"], out["yahoo_searched"] = [], None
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
    if PM_WORDS.search(question) and not posts:
        guesses += store.resolve_who(posts=[{"rank": "prime_minister", "area": None, "current": True}])[0]
    ids, conf, kept = decide_who(store, question, out, found, ambiguous, who_ids, bool(listed), focus, focus_choice, has_filter, ticked_members or [], guesses, written)
    if OWN_POSTS.search(question) and not COMMENTERS.search(question) and (written or OWN_GROUP.search(question)):
        # "what did <member> post on Instagram last week?" was answered as if posts existed for other weeks (20 Nov)
        out["limits"].append(LIMIT_OWN_POSTS)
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
    if not listed and not conf:
        known.update({raw: mid for raw, mid in written.items() if mid in ids})
    for raw, cands in (pending_names or {}).items():
        hit = [c for c in cands if c in ids and c in written.values()] if not conf else []
        if len(hit) == 1:
            known[raw] = hit[0]
    out["known_names"], out["pending_names"] = dict(list(known.items())[-200:]), {k: v for k, v in ambiguous.items() if v}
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
    if out["query_type"] == "count_rank" and not t:
        t = {"target": "members", "metric": "count", "group_by": None, "order_by": None, "desc": True, "ranked": False, "limit": 20}
    out["table"] = t
    # a question about the previous answer gets the material that answer cited, by id (the search adds it: retriever.py)
    out["earlier_sources"] = earlier_source_ids(history) if out.get("about_earlier_answer") else ([], [])
    return out
