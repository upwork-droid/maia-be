"""The router's word patterns and word lists, in one place (moved from app/router.py, 1 Dec 2026, router refactor phase 2).

Every re.compile the router's stages use lives here with the comment that records why it exists; tests/test_router_principles.py
counts them (router_budget.json): a new word rule is a patch, see CLAUDE.md. The stages (who, material, shape, limits) import them.

What is left after the refactor (2 Dec 2026: 67 -> 38), and why each kind stays deterministic. Every decision about MEANING (the
material, own words, the kind of answer, a change's direction and stance, a ranking's side, the tobacco category, the part and the
whole, whom a follow-up is about) is the AI's reading, checked by code against the data; none of these rules decides meaning:
  safety (deliberately deterministic: the model varies, a refusal must not)
      ILLEGAL (bribe / blackmail / threaten: refused), ADVICE, TASK, WRITE_TASK (limits said first), NEVER_HOLDS (data_never_holds)
  parsers of structured text (dates, votes, groupings, exclusions: values, not meaning)
      OPEN_START, OPEN_END, TWO_BOUNDS, SINCE_ELECTION, BEFORE_WORD (periods); EXCLUDE_CUE
      ("excluding Hungary": every other value); WHO_POST, PAST_WORDS (a post named when the reading named nobody); TOBACCO_WORDS
      (the country file's tobacco stems); who.py / material.py inline: name matching, list lines, ordinals, keyword containment
  pointers to the list on screen or the conversation (they guard the reading's who_from: a list is used only when a word points back)
      POINT_BACK, POINT_TO_LIST, POSITION_WORDS, EXCEPT_WORDS, OWN_GROUP, CORRECTION, POINTS_AT_MEMBER, POINTS_AT_GROUP, CHOICE_CUE
      Measured 2 Dec 2026 before removing them: with who_from alone deciding the list (437 recorded conversation turns, router_cases
      lists / names / shapes), 28 routes changed: 7 list narrowings lost members ("only the ECR ones": 3 -> 0), 2 got better, 19
      only the list marker. Kept: they decide better than who_from alone. CORRECTION and CHOICE_CUE decide what the form has no
      field for (which earlier list a correction means, a choice in the "which one?" pop-up).
"""
import re

from ..country import C, LANG
from ..names import name_key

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
COMMENTER_POINTS = {"praised", "criticised", "theme", "posts_about"}   # card points written from the comments (scope.SOCIAL_POINTS)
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


# roll-call votes: which file a question means (the country file's names for it) and whether it asks about amendments; a vote
# question counts the final votes otherwise. "How MEPs voted" (also "why did … vote …") is the votes table, never a topic search
# of comments (h-premise-04 answered "no member-by-member voting record" from comments, 27 Nov)
VOTE_FILE_NAMES = (C.get("votes") or {}).get("files") or {}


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


# the MEPs who voted one way: "of the MEPs who voted against the recast, how many have industry ties?", "which Italian MEPs
# voted for it?". A filter on the votes table (scope.vote_sql), so a vote combines with any who-filter (the tobacco category,
# a group) and lists its MEPs for a follow-up; without it the votes table only had per-position counts (s-long-01, 28 Nov)
# (also "votes / voting against" and "had the most MEPs vote against": they set no position, c-p01, 30 Nov. Never "why did <MEPs> vote
# against …": a premise to check against every position, not a list of the against votes)


# a grouping asked for: "each / per / by group", or the groups themselves as the answer ("which EP groups and member states had the
# most MEPs vote against": the table fell back to one row per position and the groups were missing, c-p01, 30 Nov)
_GROUP = r"(?:European\s+Parliament\s+|EP\s+|political\s+)?group"


# tobacco in a text (the same stems as the topic search's anchor, app/country/<code>.json)
TOBACCO_WORDS = re.compile("|".join(re.escape(x) for x in C["tobacco"].get("anchor_stems") or []), re.I) if C["tobacco"].get("anchor_stems") else None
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
SINCE_ELECTION = re.compile(r"\b(?:since|after)\s+the\s+(?:last\s+|general\s+|\d{4}\s+)?election\b|" + _lang("since_election_words"), re.I)
BEFORE_WORD = re.compile(r"\bbefore\b|" + _lang("before_words"), re.I)


# a correction of the previous turn: "no, I meant the Lega ones", "actually the EPP ones instead". It works on the list the
# corrected turn started from, not on that turn's result (27 Nov: "only the ECR ones" -> "no, I meant the Lega ones" narrowed the
# ECR list to Lega: nobody)
CORRECTION = re.compile(r"^\s*(?:no|nope|not quite|not those|not them|wrong)\b|\b(?:i meant|i mean|meant to say|instead|rather than)\b", re.I)


# Product families people name in many ways: when the topic words touch one, every name in it is searched (brands included), so
# "heated tobacco" also finds IQOS / glo / Ploom and 加熱式. Katakana グロー is left out (it also matches グローバル, "global"), and
# プルーム only as the product's full names (bare プルーム is also "plume": 放射性プルーム).
TOPIC_FAMILIES = C["tobacco"]["topic_families"]   # app/country/<code>.json


POINTS_AT_MEMBER = re.compile(r"\b(that|him|her|his|she|he|the same)\b", re.I)
# a word that points back at the members being discussed: with one new name in a comparison it means "X and them" ("How does X
# compare with them?" compared X with nobody, 19 Nov)
POINTS_AT_GROUP = re.compile(r"\b(them|they|their|those|these|both|the others|the rest)\b|"
                             + _lang("point_back_words"), re.I)


# a reply that CHOOSES among the members just offered, not a new question: "the one from the EPP", "no, I meant the socialist
# one", "the Spanish one", "the second", "EPP". A longer question with a group in it ("what about the EPP?") is not a choice.
CHOICE_CUE = re.compile(r"\b(?:one|him|her|meant|mean|other|that|this)\b|^\s*no\b", re.I)
ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "last": -1}
STATE_ADJ = {k.lower(): v for k, v in (C["institution"].get("member_state_adjectives") or {}).items()}


PRONOUNS = {name_key(w) for w in ("he", "she", "him", "her", "his", "hers", "they", "them", "their", "theirs", "it", "its", "this", "that",
                                   "these", "those", "you", "we", "us", "me", "both", "either", "neither")}


# "don't include the non-attached", "excluding Hungary", "other than the EPP": what follows is left OUT. The filters have no
# "not", so the field becomes every value but those; read as a filter the model sometimes kept ONLY them (c-shape-01, 28 Nov)
EXCLUDE_CUE = re.compile(r"\b(?:do(?:n't| not)\s+include|leave\s+out|leaving\s+out|exclud(?:e|ing)|except(?:\s+for)?|other\s+than|"
                         r"not\s+counting|apart\s+from|without)\b", re.I)


