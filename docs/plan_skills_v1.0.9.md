# Post deep dive: plan (MAIA v1.0.9)

16 Dec 2026, rewritten 17 Dec 2026 in plain language. **Status: built 17 Dec (steps 1–7, offline tests pass); the paid check and the release are next. Where the build differs from this plan, section 0 says so; the appendix matches the code.**
It ships in MAIA v1.0.9 with the accuracy fixes of 17 Dec, together with dashboard v1.5.9 for the panel changes. The
Commissioners are not in v1.0.9, because their data hasn't arrived yet.

## 0. What the build changed (17 Dec 2026)

| Planned | Built | Why |
|---|---|---|
| Comments filtered and counted by their own stance and kind tags | Filtered and counted by **reception**: the stance of the comment's theme (supportive / neutral / mixed / critical). Kind only puts specific comments first among the quotes | MAIA's standing rule: a comment's tags are "ordering only, never counted" (`config.py`, maia-db 005). Reception is what the dashboard counts, so a post's split and the MEP's usual split are counted the same way (checked: 57.5% / 37.2% / 5.3% for one MEP) |
| Summary section 4: kinds of comment | Dropped; the summary has 5 sections | The same rule |
| The MEP's usual split on that platform | Their usual split across all platforms, the dashboard's (`api.members.pct_*`) | Per-platform splits aren't stored (`platform_stats` has no stance); computing them would be a second, unchecked version of a dashboard number |
| Timing on every platform | Not for Facebook: the answer says Facebook keeps no comment times | Every Facebook comment is dated with its post's date (33,267 of 33,267 in the test data) |
| `about_one_post` yes / no | `overview` / `specific` / `both` / null, and each ask gets `about_post` | The router reads which asks are about the post, so decision 6 (the rest needs its own question) is decided by meaning, never by words |
| `CREATE INDEX CONCURRENTLY` | A plain `CREATE INDEX` (94 MB + 14 MB, 13.6 s on the full local copy) | migrate.py runs each migration in a transaction, where CONCURRENTLY can't run. Reads go on while it builds; writes to comments wait, so it must not run during a load |
| — | Each source from a post carries `post_ref`, for the "Dig into this post" button | The button needs the post's id |
| — | The answer cache keys on the post only when one is set | Answers kept before 17 Dec keep their keys |
| — | Post links in answers come from the data (18 Dec, after the local test): the answer marks a post it names with `[post n]`; `answer.check_links` keeps the mark only when source n has a post link and removes every web address the model writes; the panel shows the mark as "Open post ↗" to that link. No embeds, no post cards | The answer copied the t.co short links inside post texts as "[Open post](https://t.co/…)": they lead elsewhere, and the panel showed them as plain text |
| — | Each answer carries a trace of the posts it linked (18 Dec): the panel sends it back with the answer in the history (`main.PostTrace`: mark, platform, id, member, date, first words). The router sees the conversation's posts as P1, P2 … (newest answer first; the answers' marks rewritten to those labels) and returns `earlier_post`; `route/material` keeps only a label on the list, and the post skill opens that post by its id (`shared.earlier_posts`). No label: the pop-up lists the conversation's posts first, then the search | "i wanna look into the cut fuel one" was searched among all 4,180 of the MEP's posts and the post the answer had linked wasn't among the 5 offered (local test) |
| sql tool: an in-memory copy of ONE post's comments (decision 3, section 6 "Free-form query safety") | **Replaced (18 Dec, your call): the sql tool reaches ALL of MAIA's data.** The AI writes one PostgreSQL SELECT over four views (maia-db 024: `members`, `posts`, `comments` (12M), `themes`), run as `maia_ask`, a role that reads only those views, read-only, stopped at 15 s. Words through the `tsv` index over everything; meaning through tables the query reads, `near_m1` … (see the next row). The first 200 rows go to the answer and how many there are in all is counted and said; every post a row names is a card with its link. The panel's filters wrap the query (`scope.ask_views`), so a query can't read outside them. Both planners have it (complex mode and the post dive), one file: `app/skills/sql_rows.py`. The router has a new kind of ask, `rows` (the posts or comments themselves, listed or counted one by one), which goes to complex mode's planner | You asked for an SQL tool the AI writes that finds any comment in the database; the one-post copy couldn't, and the ordinary search hands the answer a sample (4 posts by meaning + up to 20 by words). The one-post copy was my narrowing for safety, decided in a table row instead of asked: a mistake |
| sql tool, meaning: `embedding <=> :m1` written in the query, "narrow first" (18 Dec) | **Changed (21 Dec, your call): a search by meaning goes through MAIA's own vector search, the chatbot's.** The planner lists each search in `meaning` (phrase; comments or posts; optionally member_ids, platform, post_id; `closest`, default 1,000, at most 5,000) and reads it in the query as a table, `near_m1` …, with its distance. Code fills it through `store.Collection.query`: the vector index over millions of comments, an exact ranking when the filter leaves 300,000 or fewer (`_narrow`, as the chatbot), within the panel's filters and the step's group (`scope.ask_member_ids`, shared with the views). One post's comments: the code adds the post's MEP, so they are ranked exactly. The answer is told what each table read ("the 1,000 comments closest in meaning to …"): a ranking, not every comment on a topic; words count those | Measured on the full local data (12M comments): a query's own `<=>` compared the phrase with every vector one by one and stopped at 15 s over all comments, a month (835k), Facebook or X; through the index form written in the query, a filter made it come back short (1,373 of 2,000 for February). Through the chatbot's search: 0.5 s over all comments, 0.2-2.5 s with each panel filter, every row asked for returned; one post's 0.0 s. You: "if it is meaning it should search through vectors" and "the same logic should just be applied here" |
| sql tool after the paid check (21 Dec, $1.43 in all) | **Fixed what the check found.** (1) A plan with a search by meaning stopped complex mode (the enums' wire names were read on its objects): post-13, post-17, c-time-02. (2) The planner wrote placeholders for "this MEP" (`:this_meps_member_id`): the check now refuses them before the query runs, and the planner is told the panel's filters by name and id (`sql_rows.panel_text`). (3) A near table had chosen columns only: now every column of `comments` or `posts` plus distance, read back by the key (maia-db **025**: `comment_key` on `ask.comments`). (4) The sources table under the answer lists every MEP the rows link or name (`sql_rows.sources`). (5) Each ask tells the planner which steps give it (`complex.serving`, the one table the check reads too) | c-time-02 planned sql for "what commenters said" twice although the check asked for a search: the planner never saw what the check wanted. Migration 025 goes to Cloud SQL with 023 and 024, after your pod test |
| After the recheck (22 Dec, $0.45; $1.88 in all) | **4 of 5 post questions passed** (post-11, -12, -14, -17). Two fixes: (1) **c-time-02: a vote that only picks out who takes no period** (`asks.vote_step_conditions`, used by the vote check, the vote groups and the vote table). "Since September" dated the vote of 17 June, both sides had 0 MEPs and nothing was searched; an ask about the votes themselves still dates them. (2) **post-15: the router's `rows`** now covers posts ranked by anything counted on each, their comments and how they received them too (it said only their own likes, comments, dates or words), so "which of her posts got the most critical comments" is a query over all comments, not a search | c-time-02 passed in every run to 15 Dec and failed in all three v1.0.9 runs: the date check runs on the first plan only, and that plan left out the step's ask. post-14 passes but takes 104 s (97 s writing 200 rows): open |
| Your pod test (23 Dec): "let's do <name>" after "posts with more than 300 comments" | **The planner is told who each group is.** The conversation's group reached it as "the MEPs this conversation is about (1 MEPs)", no name: on the pod its query lost `comments_listed > 300` (173 posts shown, "1,455" said; the data has 1,197), in a replay it rebuilt her by her party (2 MEPs, 1,279 posts). Every group handed to the planner is now named, member by member up to 20 (`sql_rows.members_text`, the panel's and the conversation's). The question log keeps the router's reading and each plan (`skills.base.reading_record`), so the next one can be traced | The router read the follow-up right every time (replay). Second bug of the kind after "this MEP" (post-14): one shared naming. Two replays after the fix: the query has her member_id and the condition, 1,197 rows, as the data. Recheck paid at about $0.002 |
| Your pod test, meaning (23 Dec): 764 of the 1,000 closest comments | **Comments join their posts with LEFT JOIN** (your yes). About 1 comment in 4 sits under a post the posts view doesn't hold; the planner's inner join for the link dropped them. The sql tool's description says so. **A search the query never reads is refused** before it runs (`sql_rows.problems`): the first recheck listed near_m1 and read all 12M comments, stopped at 15 s. **post-16's check** accepts, on one post, the deep dive's comments step (it counts over all the post's comments; your yes) | Recheck $0.22 (quoted ~$0.15): post-16 passes; post-17 passes, 1,000 rows read through LEFT JOIN. The planner's reference regenerated for the new description |
| — | A post with no repeated texts says so ("None of these comment texts was posted more than once") | The answer said "the findings do not show which texts were posted more than once" (local test, 17 Dec) |

Found while building, fixed with your yes (17 Dec): `repeat_copies` counts every copy of a text, itself included (11.8M
comments have 1), but the answer step printed it as "+N similar", so every ordinary comment showed "+1 similar"
(`prompts.build_context`). Now `prompts.other_copies` gives the copies beyond the first, as the post tools count them.

| Section | What it covers |
|---|---|
| 1 | What the feature is, in one paragraph |
| 2 | What the user sees |
| 3 | The decisions (all taken 17 Dec) |
| 4 | Architecture: the skills, the tools, example flows |
| 5 | The parts, one by one |
| 6 | Why this design and not the alternatives |
| 7 | What every answer tells the user about its limits |
| 8 | Tests, cost and time |
| 9 | Order of work |
| A | Appendix: technical detail for the build (files, fields, prompt text) |

**Words used in this plan**

| Word | Meaning |
|---|---|
| **router** | the first AI step, which reads the question: who, what, which platform, which dates |
| **skill** | a special way of answering one kind of question. MAIA has one today, **complex mode** (long, multi-part questions). The deep dive is the second. |
| **tool** | one kind of search a skill can run, e.g. "count the comments by theme". Each tool is one file holding its description and its code. |
| **planner** | an AI step that decides which tools to run, and in what order, for one question |
| **stance** | whether a comment is positive (+), neutral or mixed (0), or negative (−). Every stored comment already has one. |
| **theme / kind** | what a comment is about (theme); whether it makes a specific point, supports, criticises or other (kind). Both are already stored. |
| **index** | a lookup table inside the database that makes one kind of search fast (like the index at the back of a book) |

---

## 1. The feature in one paragraph

Today MAIA answers questions about MEPs across all their posts. The **post deep dive** lets a user ask about **one post**
and the comments under it: "what are people saying under this?", "how was it received?", "did anyone mention the
excise?". The user pastes the post's link or describes it, and MAIA finds it. General questions get a **standard
summary**, counted straight from the data so it matches the dashboard. Specific questions get a **short search plan** over
that post's comments. MAIA stays on the post for follow-up questions until the user leaves it.

---

## 2. What the user sees

| The user… | MAIA… |
|---|---|
| pastes a link: *"What are people saying under this? https://x.com/…/status/123"* | finds the post and answers. It doesn't ask "is this the right post?", because the link already says which one. |
| describes a post: *"her Facebook post on the excise vote in March"* | shows up to 5 matching posts as cards (MEP · platform · date · first lines · link · number of comments). The user clicks **"This post"** or **"None of these"**. |
| asks a general question: *"How was it received? What are the biggest themes?"* | gives the **standard summary** (section 5.3). It opens with how much MAIA has: *"190 of the 26,790 comments on this post are in MAIA's data"*. |
| asks something specific: *"Did anyone mention the excise? What did the critics say?"* | searches that post's comments with the post tools (section 5.4) |
| asks a follow-up | stays on the same post. A small **post label** above the input box shows which post. |
| clicks ✕ on the label, or asks about something else | leaves the post and goes back to normal questions |
| clicks **"Dig into this post"** next to a post MAIA cited in an earlier answer | starts the deep dive on that post straight away (decision 2) |
| asks about the post **and** something unrelated: *"how was this received, and how did her group vote on the TPD?"* | answers the post part and says the other part needs its own question (decided 17 Dec) |

---

## 3. The decisions (all taken 17 Dec)

| # | Decision | In plain words | Decided |
|---|---|---|---|
| 1 | **One place per tool** | A tidy-up behind the scenes. Everything about a tool moves into one file (today it's spread over 5 places). Complex mode answers exactly as before, and a test proves its instructions to the AI haven't changed by a single character. You won't see any difference. | **Yes, 17 Dec, and the code too:** each tool's description **and its code** go into one file per tool (section 4.3). |
| 2 | **"Dig into this post" button** | A button next to every post MAIA cites in an answer. One click starts the deep dive on it. | **Yes, 17 Dec.** |
| 3 | **Free-form query tool** | A third tool for unusual questions the two standard tools can't answer: "the most repeated identical comments", "comments over 50 words by stance", "the share of likes going to critics each day". It can only read this one post's comments (section 5.5). | **Yes, 17 Dec.** |
| 4 | **Compare with the MEP's usual reception** | The summary sets the post next to the MEP's normal: "82% negative, when their Facebook posts usually get 40%". | **Yes, 17 Dec.** |
| 5 | Facebook "Share → Copy link" links | These can't be matched (section 5.2). | **17 Dec:** say so and show the cards. |
| 6 | A question about the post **and** something else | | **17 Dec:** answer the post part and say the rest needs its own question. |

---

## 4. Architecture

The big picture first (4.1), then the skills (4.2) and their tools (4.3), then inside the deep dive (4.4), the data (4.5), and four example flows through all of it (4.6).

### 4.1 The path of a question, today and with the deep dive

Steps 1, 3, 4 and 5 already exist and only gain small additions. The new part is one more skill in step 2.

```
  User types a question in the dashboard panel
                  │
                  ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ 1. READ THE QUESTION (router, AI)                              │
  │    who, what, platform, dates … (as today)                     │
  │    NEW: "is this about one post?" and the link, if one given   │
  └───────────────────────────────┬────────────────────────────────┘
                                  ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ 2. WHICH SKILL TAKES IT?  (asked in this order)                │
  │                                                                │
  │    a. POST DEEP DIVE   (NEW)    about one post                 │
  │    b. COMPLEX MODE     (today)  several asks, long questions   │
  │    c. neither          (today)  the ordinary search            │
  └───────────────────────────────┬────────────────────────────────┘
                                  ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ 3. MATERIAL GATHERED: tables, comments, posts                  │
  └───────────────────────────────┬────────────────────────────────┘
                                  ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ 4. ANSWER WRITTEN + SOURCE CHECK (AI, shared, unchanged)       │
  │    citations, limits stated, every claim checked against       │
  │    the material                                                │
  └───────────────────────────────┬────────────────────────────────┘
                                  ▼
  ┌────────────────────────────────────────────────────────────────┐
  │ 5. PANEL shows the answer and "How MAIA searched"              │
  │    NEW: post cards, post label with ✕, "Dig into this post"    │
  └────────────────────────────────────────────────────────────────┘
```

The deep dive is asked **before** complex mode, so a question about one post never gets turned into a long complex plan.

### 4.2 The skills

A **skill** is a special way of answering one kind of question. MAIA asks each skill in turn, "is this question yours?"; the
first to say yes answers it. If none does, the **ordinary search** answers, as most questions are answered today. All three
end in the same shared answer step.

| | Post deep dive (NEW) | Complex mode (today, unchanged) | Ordinary search (today, not a skill) |
|---|---|---|---|
| **Takes a question when** | the router says it's about one post, the chat is already on a post, or the "Dig into this post" button was clicked | the question has 2+ asks, or is long or strategic; it also **rescues** a question the ordinary search left unfinished | neither skill takes it |
| **What it does** | finds the post, then runs the standard summary, a plan with the post tools, or both | the AI writes a plan with complex mode's tools, code checks it, the steps run | the existing search over cards, comments, evidence, votes, posts |
| **Its tools** | comments, count, sql | find_members, votes, table, search | none (it's not a planner) |
| **Typical time** | 1–11 s (estimate) | 20–80 s | as today |
| **Its folder** | `app/skills/post/` | `app/skills/complex/` | `app/retriever.py` (unchanged) |

**Order:** post deep dive first, then complex mode. A question about one post never becomes a complex plan.

### 4.3 The tools: one file each, description and code together

Every tool lives in **one file**. That file holds everything about the tool: what the AI is told it does, the settings it
takes, its own checks, the code that runs it, and what the user sees in "How MAIA searched". To read or change a tool, you
open one file.

**Most of a tool file is code.** The AI sees one sentence (the description), which tells the planner what the tool is for, so it can pick it and fill in its settings. Everything else is code: the checks on those settings, the database queries that run, and what the tool hands on to later steps.

**What one tool file contains** (complex mode's `votes.py` as the example):

```
  app/skills/complex/votes.py
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ NAME         "votes"                                                      │
  │ DESCRIPTION  the sentence the AI reads, word for word from today's prompt:│
  │              "votes (how a group voted on a file: file, part, and `by` …)"│
  │ SETTINGS     file, part, by, within … with their allowed values           │
  │              (the vote files come from the data)                          │
  │ MAKES        what later steps can use: s1.for, s1.against, s1.abstention, │
  │              s1.did_not_vote                                              │
  │ CHECK        this tool's own checks (a file that exists, a by it can do)  │
  │ RUN          the code that runs it   (today's vote_groups and its part of │
  │              the step runner)                                             │
  │ SHOW         the "How MAIA searched" line before and after it runs        │
  └───────────────────────────────────────────────────────────────────────────┘
```

**All seven tools:**

| Tool | Skill | What it does | File | Today (complex mode) |
|---|---|---|---|---|
| **find_members** | complex mode | finds the MEPs who fit conditions on who they are: country, group, party, gender, tobacco category, committee | `complex/find_members.py` | spread over 5 places in `app/tools.py` |
| **votes** | complex mode | how a group voted on a file, optionally broken down by group or MEP | `complex/votes.py` | ″ |
| **table** | complex mode | a count, ranking, average or list | `complex/table.py` | ″ |
| **search** | complex mode | searches one kind of material (comments, own posts, tobacco evidence, facts) | `complex/search.py` | ″ |
| **comments** | post deep dive | the comments under the post that match, as quotes | `post/comments.py` | new |
| **count** | post deep dive | counts the post's comments by theme, reception or day | `post/count.py` | new |
| **sql** | post deep dive | one read-only free-form query over the post's comments | `post/sql.py` | new |

**The parts both skills share** live in one file, `skills/planner.py`. They aren't specific to any tool:
- asking the AI for the plan, with the tools' descriptions and settings built from the tool files;
- checking references between steps: a step can only use an earlier step, and only what that tool `MAKES`;
- sending the plan back once with the reasons;
- running the steps in waves (steps that don't depend on each other run at the same time), with the time limit;
- recording each step for "How MAIA searched" and the question log.

**`table` and `search` don't query the database themselves.** Each sends its request through the router (one AI call),
adds the step's group and the ask's conditions, and runs the ordinary search (`retriever.py`). `votes` builds its vote table
the same way. That shared code (today `table_or_search`, `tools.py:701–761`) goes into `complex/run_request.py` once, not
into three tools. What runs for each tool, step by step, is on the cards in
[plan_skills_v1.0.9.html](plan_skills_v1.0.9.html), section 3.

What stays with each skill: its opening instructions to the planner, and its own checks on the whole plan. Complex mode's
are that every ask is covered, the groupings are kept, and "all MEPs" only when meant.

**The code layout:**

```
  app/skills/
    __init__.py          SKILLS = (POST, COMPLEX): the order they're asked
    base.py              what a skill is (Skill, Turn) and NEW: what a tool is (Tool)
    planner.py           NEW, shared: plan call, reference checks, one correction, run in waves

    complex/             complex mode (moved, behaviour unchanged)
      skill.py           when it takes a question; its opening instructions to the
                         planner; its whole-plan checks           ← complex.py + tools.py
      find_members.py    ┐
      votes.py           │ one file per tool: description, settings, checks,
      table.py           │ code, what the user sees                ← moved from tools.py
      search.py          ┘
      run_request.py     shared by votes, table and search: a request read by the router
                         and run through the ordinary search      ← today's table_or_search

    post/                post deep dive (NEW)
      skill.py           when it takes a question; staying on / leaving the post
      find.py            finding the post: reading the link, the lookup, the cards
      summary.py         the standard summary: the 6 fixed queries
      comments.py        ┐
      count.py           │ one file per tool, the same shape as complex mode's
      sql.py             ┘ (with the safe in-memory copy)
```

`app/tools.py` is emptied and removed. The places that use it today (the step runner's caller in `main.py`, the router's
reading of the planner text, `route/asks.py`, `config.py`, and the tests) point to the new files instead. The tests change
only their import lines.

**How we know complex mode still behaves the same after the move:**
1. **The AI gets the same text.** A test builds complex mode's planner instructions and its settings list from the four tool
   files, and checks they're **byte for byte** what v1.0.8 sends. If one character differs, the test fails.
2. **The same checks give the same messages.** Before the move, a set of good and bad plans is run through today's checks
   and the messages are saved. After the move, the same plans must give the same messages. This is a one-off comparison
   during the move, not a kept test.
3. **The same plan gives the same results.** The same is done for the steps' results on the local data: the same plans run
   before and after, and the outputs must be identical.
4. **The existing 46 tool tests and the skill tests pass unchanged,** apart from their import lines. They run fixed plans
   with no AI calls.

All four are free: no AI calls.

### 4.4 Inside the deep dive

```
  Question about one post
          │
          ▼
  ┌──────────────────────── FIND THE POST (code, no AI) ────────────────────────┐
  │                                                                             │
  │  Link in the question? ──yes──► read platform + post id from the link       │
  │        │                         (Facebook: compare the cleaned link)       │
  │        │                                   │                                │
  │        no                                  ▼                                │
  │        │                         look it up in the database ──► FOUND       │
  │        ▼                                                                    │
  │  Already on a post (label, or the "Dig into this post" button)? ──► FOUND   │
  │        │                                                                    │
  │        no                                                                   │
  │        ▼                                                                    │
  │  A description ──► search the MEP's single posts ──► up to 5 ──► user       │
  │                    (not the platform cards;           cards     clicks one  │
  │                     MEP, platform, dates from the question)                 │
  └─────────────────────────────────────┬───────────────────────────────────────┘
                                        ▼
                          What kind of question is it?
                  ┌─────────────────────┼──────────────────────┐
                  ▼                     ▼                      ▼
              general               specific                 both
                  │                     │                      │
                  ▼                     ▼                      ▼
     ┌─────────────────────┐  ┌──────────────────────────┐   the summary
     │ STANDARD SUMMARY    │  │ PLANNER (1 AI call)      │   AND a plan
     │ 6 fixed counts and  │  │ writes a short plan with │
     │ quotes from the     │  │ the 3 post tools         │
     │ database. No AI     │  │      ▼                   │
     │ planning: the same  │  │ code checks the plan     │
     │ every time.         │  │ (one correction at most) │
     │                     │  │      ▼                   │
     │                     │  │ steps run in order       │
     └──────────┬──────────┘  └────────────┬─────────────┘
                └──────────────┬───────────┘
                               ▼
          step 4 of 4.1: the shared answer step (unchanged)
```

### 4.5 Where the data comes from

Nothing new is loaded and no data is changed. The deep dive reads what MAIA already stores.

```
  Cloud SQL database (maia-db)
  ┌──────────────────────────────────────────────────────────────────────────┐
  │ comments    12M rows, each with theme, stance, kind, likes   (existing)  │
  │             NEW: an index by post, so one post's comments load in under  │
  │             a second instead of ~25 s                                    │
  │ posts       the MEPs' own posts, with links                  (existing)  │
  │ members     each MEP's usual positive/neutral/negative split (existing)  │
  │ themes      each MEP's usual themes per platform             (existing)  │
  │                                                                          │
  │ NEW, two read-only views:                                                │
  │   post_lookup(link)       a link → the post                              │
  │   post_comments(post)     one post's comments with theme, stance …       │
  └──────────────────────────────────────────────────────────────────────────┘

  Only during one question, in the backend's memory (for the free-form tool):
  ┌──────────────────────────────────────────────────────────────────────────┐
  │ a throw-away copy of THIS post's comments, read-only, one table,         │
  │ 2-second limit per query, deleted when the question is answered          │
  └──────────────────────────────────────────────────────────────────────────┘
```

### 4.6 Example flows

Made-up MEP and numbers, to show the path; real numbers always come from the data.

#### Flow A: a pasted link, with a general and a specific part

> *"What are people saying under this? https://x.com/erikamuster/status/1867000000000000001 Did anyone mention the excise?"*

```
  PANEL       sends the question (the chat is not on a post yet)
     │
     ▼
  ROUTER      about_one_post: yes
  (AI)        post_link: "https://x.com/erikamuster/status/1867000000000000001"
              asks: 1. what people say (general)   2. mentions of the excise (specific)
     │
     ▼
  SKILLS      post deep dive: "mine" (about one post)  → complex mode isn't asked
     │
     ▼
  post/find.py        x.com … /status/<id>  →  platform X, post 1867000000000000001
  (code, no AI)       api.post_lookup  →  Erika Muster · X · 12 Mar 2026 · 412 comments, 96 in MAIA
     │
     ▼
  post/skill.py       ask 1 is general → the summary;  ask 2 is specific → a plan
     │
     ├──► post/summary.py   the 6 fixed queries on the 96 comments:
     │    (code, no AI)     stance 61% negative (her X posts usually 38%) · top themes:
     │                      excise 31%, smuggling 18%, … · 8 most-liked quotes · 22 identical copies
     │
     └──► planner.py        the AI writes the plan from the post tools' descriptions:
          (1 AI call)          s1  comments   text "excise", sort relevance
                               s2  count      text "excise", by [stance]
                            code checks: tools known, settings allowed, no references → OK
                            wave 1: s1 and s2 run together
                              post/comments.py → 14 comments match, all 14 to the answer
                              post/count.py    → 9 negative · 3 neutral · 2 positive
     │
     ▼
  ANSWER      shared answer step (unchanged): "96 of the 412 comments are in MAIA's data …",
  (AI)        the summary, then the excise part with quotes; source check
     │
     ▼
  PANEL       the answer · "How MAIA searched": the link read, the 6 queries, s1 and s2
              post label above the input: "Erika Muster · X · 12 Mar 2026  ✕"
```

#### Flow B: a follow-up on the same post, with steps that use each other and the sql tool

> *"Which theme got the most likes, and what did those people say? Are any comments repeated word for word?"*

```
  PANEL       sends the question + the post it's on (X, 1867000000000000001)
     │
     ▼
  ROUTER      told "this conversation is about post X …" → about_one_post: yes (still the same post)
     │
     ▼
  SKILLS      post deep dive: "mine"
     │
     ▼
  post/find.py        the post comes from the chat, no lookup needed
  post/skill.py       specific only → a plan, no summary
     │
     ▼
  planner.py          s1  count      by [theme], sort likes
  (1 AI call)         s2  comments   theme = s1.top, sort likes        ← uses s1's first row
                      s3  sql        SELECT text, COUNT(*) AS copies FROM post_comments
                                     GROUP BY text HAVING copies > 1 ORDER BY copies DESC
                      code checks: s2 uses s1, which runs earlier, and count MAKES .top → OK
                                   s3 prepared on the copy; it reads only post_comments → OK
                      wave 1: s1 and s3 together      wave 2: s2 (it needed s1)
                        post/count.py    → excise has the most likes (1,240)
                        post/sql.py      → an in-memory copy of the 96 comments, read-only, 2 s
                                           limit → 3 texts repeated (22, 9 and 4 copies) → copy deleted
                        post/comments.py → the 30 excise comments, most liked first
     │
     ▼
  ANSWER → PANEL      "How MAIA searched" also shows s3's query as written
```

#### Flow C: a described post

> *"Her Facebook post on the excise vote in March: how was it received?"* (Erika Muster in focus)

```
  ROUTER      about_one_post: yes · post_link: none · member: Erika Muster · platform: Facebook · dates: March
  SKILLS      post deep dive: "mine"
  post/find.py        no link → searches her single Facebook posts from March by meaning
                      → 3 cards (date · first lines · link · comments)
  PANEL               the "which one?" pop-up → the user clicks "This post"
  then                as Flow A, with the summary only (the question is general)
```

#### Flow D: complex mode after the move (nothing changes for the user)

> *"How did the Socialists vote on the TPD, and what do commenters say about the excise under the posts of those who voted
> against?"*

```
  ROUTER      about_one_post: no · 2 asks
  SKILLS      post deep dive: "not mine" → complex mode: "mine" (2 asks)
  planner.py  the AI gets exactly the v1.0.8 instructions (now built from the 4 tool files):
                s1  find_members   ep_group S&D
                s2  votes          within s1, file TPD
                s3  search         within s2.against, material comments, "excise"
              complex/skill.py checks every ask is covered → OK
              wave 1: s1 → complex/find_members.py
              wave 2: s2 → complex/votes.py
              wave 3: s3 → complex/search.py
  ANSWER → PANEL      the same plan and the same results as in v1.0.8. Only where the code lives has changed.
```

---

## 5. The parts, one by one

### 5.1 Reading the question (router)

**What changes:** the router fills in two more things:
- "is this about one post?" (yes or no);
- the link, copied exactly as the user wrote it, or none.

A described post ("her Facebook post in March") uses the fields the router already fills: MEP, platform, dates, topic.

**For follow-ups,** the router is told "this conversation is about post X", in the same way it's told which MEPs are in
focus today, and decides whether the new question is still about it.

**What doesn't change:** no new word rules. The router's word-pattern budget stays at 32.

### 5.2 Finding the post

| Platform | What the stored link looks like | How it's matched |
|---|---|---|
| X | `x.com/<account>/status/<id>` | the post id read from the link (all posts) |
| Instagram | `instagram.com/p/<id>/` | the post id from the link (all) |
| TikTok | `tiktok.com/@<account>/video/<id>` | the post id from the link (all) |
| YouTube | `youtube.com/watch?v=<id>`, also `youtu.be/<id>`, `shorts/<id>` | the post id from the link (all) |
| LinkedIn | `linkedin.com/feed/update/urn:li:activity:<id>/` | the post id from the link (all) |
| Facebook | mostly `/<account>/posts/pfbid…` (63%) or `/reel/<n>/` (33%) | the whole link, cleaned, compared exactly |

**Cleaned** means: lower case, no `www.` / `m.` / `web.`, no tracking bits after `?`, no slash at the end.

**Facebook needs the whole link** because the post id is in the link for only 555 of the 175k Facebook posts.
- The link from the **browser's address bar** matches.
- The **Share → Copy link** form (`facebook.com/share/p/…`) is stored for none of them. MAIA says "this kind of link can't
  be matched" and shows the cards instead.

**About 54,000 posts have comments but no post record.** For the five id platforms these are still found, because the id is
also matched against the comments. The answer then says it can't show the post's own text.

**No link:** MAIA searches the MEP's **individual posts** (`platform_posts`: one record per post, on all six platforms, with
its text, date, link and comment count). It uses the same meaning search MAIA already runs on own posts, limited to the MEP,
platform and dates in the question, and shows the top 5 as cards. The cards reuse the existing "which member did you mean?"
pop-up.

**Not the platform cards.** A platform card is one summary per MEP per platform (what they post about, who engages, tobacco,
their top posts) over the whole period. It has no single post's date, link or comments to pick, and its "top posts" list only
covers a few posts.

### 5.3 The standard summary (general questions)

General questions are the main use: what people say, the biggest themes, how it was received. They're answered from **six
fixed database queries**, the same every time. The AI only writes them up; it doesn't count or decide what to look at.

| # | What | Example line in the answer |
|---|---|---|
| 1 | the post: MEP, platform, date, text, link, how many comments MAIA has | "190 of the 26,790 comments are in MAIA's data" |
| 2 | reception split (supportive / neutral / mixed / critical, the dashboard's), next to the MEP's usual split across their platforms (decision 4) | "82% negative; her Facebook posts usually get 40%" |
| 3 | top themes: how many comments, what share, positive or negative; themes unusual for this MEP | "a third are about the excise, a theme rare under her posts" |
| 4 | ~~kinds~~ dropped (section 0) | |
| 5 | the most-liked comments, overall and 2–3 per top theme, as quotes | |
| 6 | timing (first day vs later), and identical comments posted many times | "40 identical comments, all on the first day" |

### 5.4 Specific questions: the planner and the post tools

**How it works:** the AI writes **one short plan**. Code checks it; if something is wrong it goes back once for a
correction. Then the steps run in order, and a step can use the result of an earlier one.

Example, *"Which theme got the most likes, and what did those people say?"*:

```
  step 1   count      split by theme, sorted by likes             → the top theme is "excise"
  step 2   comments   theme = step 1's top theme, sorted by likes → the quotes
```

**The three post tools:**

| Tool | What it does | Settings |
|---|---|---|
| **comments** | finds the comments that match and returns them as quotes | words to look for (by meaning and exact words), theme, reception, dates, minimum likes; sorted by likes, date or relevance |
| **count** | counts comments split by theme, reception or day, with their likes; two splits give a cross table | the same filters as **comments** |
| **free-form query** (decision 3) | one read-only database query, for questions the other two can't express | the query itself; it's shown to the user in "How MAIA searched" |

**How much comes back:**
- **count** returns every row.
- **comments** gives the answer the top 40 by the chosen order, and always says how many matched: "40 of the 212 negative
  comments, the most liked". This is a stated limit to keep the answer readable, not a hidden cut.
- **free-form query** returns up to 200 rows, and says when there were more: "the first 200 of 1,450".

**What the code checks before running:**

| Problem in the plan | What the AI is told |
|---|---|
| a theme this post doesn't have | "this post has no theme X; its themes are …" |
| a step uses a step that hasn't run yet | "step 3 points to step 4, which runs after it" |
| a free-form query that's broken, or reads anything else | the database's own error message |
| "sort by relevance" without words to look for | "relevance needs words to look for" |

If a step is still wrong after the one correction, it's skipped and the answer **says so**: "one part of the question
couldn't be searched: …".

### 5.5 Keeping the free-form query safe

The free-form query never touches the real database. For each question:

1. The backend makes a **throw-away copy, in memory, of this one post's comments** (at most 4,372 rows, the largest post).
   The copy has one table and nothing else.
2. The copy is **read-only**, enforced by the database engine itself, not by reading the query.
3. **Only that one table can be read.**
4. **A query that runs longer than 2 seconds is stopped.**
5. The copy is **deleted** when the question is answered.

A badly written query can therefore never see another post's comments, change anything, or slow MAIA down.

### 5.6 Database change (maia-db migration 023)

- **An index on comments by post.**
  - Loading one post's comments drops from about 25 seconds to under one.
  - It's built while the live app keeps running.
  - No rows are rewritten and no paid vectors are touched.
- **Two read-only views:** `post_lookup` (link → post) and `post_comments` (one post's comments).
- **Size and cost:** measured on the local copy first, and reported to you before it goes to Cloud SQL. The estimate is
  0.5–1 GB, about $0.10–0.20 a month.

### 5.7 Panel (dashboard v1.5.9)

- **The post cards**, in the existing "which member?" pop-up, with link, date, first lines and number of comments.
- **The post label** above the input box, with ✕ to leave the post. It's kept with the chat in the browser.
- **"How MAIA searched"** shows the summary's queries, the plan's steps, and any free-form query.
- **The "Dig into this post" button** next to cited posts (decision 2).

### 5.8 Tracing and the question log (both skills)

- **Each deep-dive answer records:**
  - which post it was and how it was found;
  - how many comments MAIA has for it;
  - each query, with its rows and time.
- **The question log keeps the search steps and the plan, for complex mode too.** Today it keeps only the sources and
  the table. With the steps and the plan, a wrong live answer can be diagnosed from the log without re-running the question.

---

## 6. Why this design and not the alternatives

| Choice | Chosen | Rejected alternative | Why |
|---|---|---|---|
| General questions | 6 fixed queries; the AI only writes them up | the AI reads the comments and summarises | Every comment already has its theme, stance and kind. Counting them is exact, free, the same every run, and agrees with the dashboard. An AI summary would vary and could miscount. |
| Specific questions | one plan, checked, then run | a free loop: the AI calls a tool, reads the result, calls again | More variation from run to run, more AI calls, more time. A plan where step 2 can use step 1's result covers the same questions. |
| Tools | two tools with fixed settings, plus a free-form query | a free-form query only | A query the AI writes changes from run to run; a tool with settings runs the same query every time, and code can check the values (a theme the post doesn't have is sent back). The free-form query covers what's left. |
| Free-form query safety (**replaced 18 Dec**, see section 0: the whole database through a read-only role) | a throw-away in-memory copy of one post's comments | the real database behind a filter, or a restricted database user | Nothing else is in the copy, so a wrong query can't reach anything else. A filter that reads the query can have holes; a restricted user needs more Cloud SQL set-up for the same result. |
| Finding a post from a link | code reads the link | the AI router works it out | A link is a fact, so code reads it exactly. The router only notices that the question is about one post and copies the link; no new word rules. |
| Choosing between candidate posts | cards the user clicks (the existing pop-up) | MAIA guesses the best match | A click can't be misread, and the pop-up already exists. |
| One file per tool | description **and code** in the tool's own file (your call, 17 Dec) | descriptions in one place, code left in `tools.py` | Two places per tool again: to change what a tool does you'd still edit the description in one file and its code in another. |
| Complex mode's tools | moved, checked by the four free comparisons in 4.3 | leave complex mode as it is and use tool files only for the new skill | That would leave two ways of building tools in one app, and five places to look for the next complex-mode change. |
| | | rewrite complex mode's descriptions while moving them | Any change in wording changes the AI's plans, and v1.0.8 was just checked. A pure move carries no risk; better wording can come later and be measured on its own. |
| Order of skills | deep dive first, then complex mode | complex mode first | A question about one post shouldn't become a 20–80 s complex plan. |
| Post + unrelated question | answer the post part, say the rest needs its own question | a post step inside complex mode | Decided 17 Dec. It keeps the deep dive fast and simple; nothing is dropped silently. |

---

## 7. What every answer tells the user about its limits

- **How much MAIA has,** always: "N of the M comments on this post are in MAIA's data". The median post has 9 stored
  comments; 90% of posts have 93 or fewer.
- **A post with comments but no post record:** the comments are analysed, and the answer says it can't show the post's text.
- **1–4 comments:** they're listed in full, with no percentages.
- **A Facebook share link:** "this kind of link can't be matched", then the cards.
- **More comments matched than shown:** "40 of the 212 …".
- **A step that couldn't run:** said in the answer.

---

## 8. Tests, cost and time

### Tests

- **Free, offline, on the 5-MEP sample.** Test posts are picked with SQL and the expected numbers come from SQL. The tests
  check that:
  - complex mode after the move: its instructions to the AI are byte for byte what v1.0.8 sends; the same plans give the
    same check messages and the same results; the existing tool and skill tests pass (section 4.3);
  - links match on every platform, including a post with comments but no record, and a Facebook share link going to the
    cards;
  - a description leads to the cards, and a pick leads to the deep dive;
  - the summary's numbers equal SQL, the coverage line is right, and the 1–4-comment case works;
  - every plan check sends back what it should, and "step 1's top" resolves;
  - the free-form query can't read another post, can't write, and stops at 2 seconds;
  - a follow-up stays on the post, ✕ leaves it, and the deep dive is asked before complex mode.
- **Paid, once the offline tests pass:** about 10 questions on 3–4 real posts, general and specific, with the answers for
  you to read.
  - Estimate $0.30–0.60 on the organisation key.
  - The figure is confirmed with you before it runs.

### Cost and time per question (estimates)

| Question | AI calls | Cost | Waiting before the answer starts |
|---|---|---|---|
| general (summary) | read + answer + source check | about $0.02–0.04 | 1–3 s |
| specific | + plan (+ one correction) | about $0.03–0.06 | 4–11 s |
| complex mode, for comparison | | | 20–80 s |

Database: the index adds about $0.10–0.20 a month (measured before Cloud SQL).

---

## 9. Order of work

Nothing starts until you give the go-ahead on this architecture.

| Step | What | Cost |
|---|---|---|
| 1 | One file per tool: complex mode's four tools and the shared planner moved out of `tools.py`, with the four comparisons of 4.3 | free |
| 2 | Migration 023 on the local copy: measure the index, add the two views, tests | free |
| 3 | Router: the two new fields, tests (no new word rules) | free |
| 4 | Finding the post and the standard summary, tests | free |
| 5 | The post tools, the planner and the safe free-form query, tests | free |
| 6 | Tracing and the question log, both skills | free |
| 7 | Panel: cards, post label, search steps, button | free |
| 8 | Paid check on real posts (cost confirmed first) | $0.30–0.60 |
| 9 | Release: migration 023 on Cloud SQL, then MAIA v1.0.9, then dashboard v1.5.9 | Cloud Build only |

If the deep dive isn't ready when the accuracy fixes need to go out, the fixes ship alone as v1.0.9 and the deep dive moves
to v1.0.10.

---

## Appendix A. Technical detail for the build

### A.1 Skills today (v1.0.8)

v1.0.8 ships: 3436369 complex mode as a skill (`app/skills/`, behaviour unchanged); c8fd43b each ask takes only the
conditions its material can (Italy brief fix); fd1bdbe tobacco categories from the dashboard legend; 6ff7a8a tests (one
conftest, platforms and health check from the data).

A skill (`app/skills/base.py`) has three parts:

| Part | Decides | Complex mode's |
|---|---|---|
| `applies(turn)` | take the question from the start | 2+ asks, or a long or strategic question |
| `rescues(turn, missing, nothing_found)` | take over a question the ordinary search left unfinished | an ask without material, or nothing found |
| `run(turn)` | the work, then the shared answer step `kit.write` | plan, check, run the steps |

`app/skills/__init__.py`: `SKILLS = (COMPLEX,)` today, `(POST, COMPLEX)` after.

### A.2 Where complex mode's tool pieces are today (each moves into its tool's file or `planner.py`)

| What | Where |
|---|---|
| tool names | `tools.py:55` `TOOLS = ("find_members", "votes", "table", "search")` |
| what each tool does, as the planner reads it | the "Tools: …" paragraph in the planner prompt, `tools.py:89` |
| search materials | `tools.py:43` `MATERIAL` |
| fields and allowed values | `tools.py:146` `plan_schema` (one schema for all four; unused fields empty) |
| plan checks | `tools.py:398` `check`, `:510` `repair`, `:374` `add_groupings` |
| "How MAIA searched" text | `tools.py:551` `step_text`, `:598` `result_text` |
| running | `tools.py:169` `find_members`, `:201` `vote_groups`, `:701` `table_or_search`, `:763` `one` |

A tool (`Tool` in `base.py`): `name`, `description`, `fields`, `makes`, `check`, `run`, `step_text`, `result_text`. The
planner prompt's "Tools:" paragraph and the plan schema are built from the tool files. Complex mode keeps its single shared schema
(byte-identical); the post skill's schema is built per tool. Shared, into `planner.py`: the plan call, reference checks (from `MAKES`,
`tools.py:75`), the one correction, the wave runner (`tools.py:808`). Complex mode's whole-plan checks (`check`'s ask and
grouping parts, `repair`, `add_groupings`, `missing_by`) go to `complex/skill.py`.

### A.3 Router fields

`about_one_post` (`overview` / `specific` / `both` / null), `post_link` (string or null), and each ask's `about_post` (boolean), owned by the material stage. Follow-ups: `meta.post =
{platform, post_id}`, sent back by the panel as `ChatIn.post`. No new word patterns (`router_budget.json` stays 32).

### A.4 Post planner prompt and tool texts (as sent; built from `skills/post/dive.py` and each tool's file)

For a post where MAIA holds 96 of 412 comments:

> You plan how to answer a question about ONE social-media post by a Member of the European Parliament and the comments under it. MAIA holds 96 of the 412 comments posted under it; you plan over those. Write the whole plan at once; you do not write the answer. Each step has an id (s1, s2 …) and a tool. A step can use an earlier step's result: "s1.top" (the first row of a count by theme), "s1.top:3" (its first three rows). Most questions need one to three steps. Tools: comments (the comments under this post that match: `text` = words to look for, matched by the words and by meaning; `theme` = one of this post's themes, or an earlier count step's first row(s) as "s1.top" / "s1.top:3"; `reception` = supportive / neutral / mixed / critical, the stance of the comment's theme; dates; `min_likes`. `sort` by likes, date or relevance (relevance only with text). Use it when the answer needs what people said, in their words); count (how many of the post's comments, split `by` theme, reception or day (two give a cross table), with their likes; `sort` by count or likes; the same filters as comments. Use it for how many, what share, which most); sql (one SQLite SELECT as `query`, over the table post_comments (comment_id, text, text_original, theme, reception, likes, commented_at, repeat_copies; reception = supportive / neutral / mixed / critical, the stance of the comment's theme; repeat_copies = how many times the same text was posted, itself included; commented_at as YYYY-MM-DD HH:MM). Only when comments and count can't express what is asked: comments longer than 50 words by reception, the share of likes going to critical comments each day, the most repeated texts. Read only). Plan only for the asks about this post; any other ask is answered elsewhere. Unused settings are null.

| Tool | Settings | Runs |
|---|---|---|
| `comments` (`post/comments.py`) | `text`, `theme` (a theme of the post, or `s1.top` / `s1.top:K`), `reception`, `date_from`, `date_to`, `min_likes`, `sort` likes / date / relevance | `api.comments_search` on the post's rows (index `comments_post`); `text` = its words (`store.words_sql`) or within 0.45 in meaning (`config.TOPIC_MAX_DISTANCE`). The 40 first quoted; how many matched always said |
| `count` (`post/count.py`) | `by` theme / reception / day (up to two), the same filters, `sort` count / likes | the same rows, grouped; every row returned; a count by theme makes `.top` |
| `sql` (`post/sql.py`) | `query` | an in-memory SQLite copy of the post's comments (no vectors), `PRAGMA query_only`, an authorizer allowing reads of `post_comments` and the query's own WITH tables only, stopped at 2 s; 200 rows, more said |

### A.5 Summary pack sources (`skills/post/summary.py`)

| # | Query | From |
|---|---|---|
| 1 | the post, its words and link; comments held vs listed | `public.posts`, `public.platform_posts`, `api.comments_search` |
| 2 | reception split vs the MEP's usual | the post's comments by theme sentiment; `api.members.pct_*` |
| 3 | themes: share of this post vs share of all the MEP's comments on the platform | the post's comments; `api.themes.share` |
| 4 | the 10 most-liked comments, and the 2 most-liked of each theme | the post's comments |
| 5 | comments per day (not Facebook), texts posted more than once | the post's comments |

1–4 comments: the comments whole, no shares. Handed over in the answer step's own shape (a table or comment items per part)
through `kit.write`, so citations, LIMIT lines, the answer and the source check work unchanged.

### A.6 Database (`maia-db/migrations/023_post_deep_dive.sql`)

`CREATE INDEX comments_post ON comments (platform, post_id)` (plain, see section 0); `api.facebook_post_key(url)` and an
index on it for Facebook posts; `api.post_lookup(link)` returning the post(s) a link names, with `how` = `id` / `link` /
`share_link` / `not_found` / `unread`; the view `api.post_comments`; grants to `maia_read`. No row rewritten, no vector touched.

### A.7 Tracing

`trace.population.post_dive`: the post, how it was found, coverage, each pack query (rows, ms), each step with its SQL. The
question log (`main._question_record`) gains `steps`, `plan`, `post` and `post_choices`, for both skills (built).
