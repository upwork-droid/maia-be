# MAIA skills: tool cards and the post deep dive (plan for maia-be v1.0.10, maia-db 023, dashboard v1.5.9)

16 Dec 2026. Status: **plan, nothing built.** Decisions in section 9 are open.

---

## 1. Where things stand (v1.0.8)

v1.0.8 ships what was on dev:

| Commit | What |
|---|---|
| 3436369 | **Complex mode as a skill** (`app/skills/`): one entrance and one rescue for `main.prepare`, behaviour unchanged |
| c8fd43b | Each ask and step takes only the conditions its material can (the Italy brief fix) |
| fd1bdbe | Tobacco categories from the dashboard legend (a category no MEP holds counts 0) |
| 6ff7a8a | Tests: one conftest, platforms and health check from the data |

So complex mode **is** a skill in v1.0.8. A skill is one module with three parts (`app/skills/base.py`):

| Part | What it decides | Complex mode's |
|---|---|---|
| `applies(turn)` | take the question from the start | 2+ asks, or a long or strategic question |
| `rescues(turn, missing, nothing_found)` | take over a question the ordinary search left unfinished | an ask without material, or nothing found |
| `run(turn)` | the work, then the shared answer step (`kit.write`) | plan, check, run the steps |

`app/skills/__init__.py` lists the skills in the order they are asked: today `SKILLS = (COMPLEX,)`.

## 2. Where the tool descriptions are today, and the gap

Complex mode's tools are **not described in its skill module**. `skills/complex.py` is only the entrance and the hand-over;
everything the planner reads is spread through `app/tools.py`:

| What | Where |
|---|---|
| The tool names | `tools.py:55` `TOOLS = ("find_members", "votes", "table", "search")` |
| What each tool does, as the planner reads it | one paragraph inside the planner prompt, `tools.py:89` ("Tools: find_members (…); votes (…); table (…); search (…)") |
| The search materials and how they are described | `tools.py:43` `MATERIAL` |
| The fields each step can fill, and their allowed values | `tools.py:146` `plan_schema` (one schema for all four tools: a step carries every field, unused ones empty) |
| The checks on a plan | `tools.py:398` `check`, `:510` `repair`, `:374` `add_groupings` |
| What the user sees for a step | `tools.py:551` `step_text`, `:598` `result_text` |
| How each tool runs | `tools.py:169` `find_members`, `:201` `vote_groups`, `:701` `table_or_search`, `:763` `one` |

The gap: to read or change what one tool is, you look in five places, and the four tools share one schema, so nothing says
which fields belong to which tool. A second skill with its own tools would repeat this.

### Proposal: a tool card per tool, in the skill's own folder

```
app/skills/
  base.py        Skill, Turn, and new: Tool (the card's shape)
  __init__.py    SKILLS = (POST, COMPLEX)
  complex.py     entrance (unchanged)
  complex_tools.py   the four cards: find_members, votes, table, search
  post.py        entrance, finding the post, the overview pack
  post_tools.py  the three cards: comments, count, sql
```

A card holds, in one place:

| Field | What |
|---|---|
| `name` | `find_members` |
| `description` | the sentence the planner reads |
| `fields` | the fields this tool takes and their allowed values (from the data, as now) |
| `run` | the function that runs it |
| `step_text` / `result_text` | what "How MAIA searched" shows |

The planner prompt's "Tools:" paragraph and the plan schema are **built from the cards**.

**Complex mode's cards are a move, not a rewrite.** The descriptions are cut out of the prompt word for word. A test builds
the prompt and the schema from the cards and checks they are **byte for byte** what v1.0.8 sends today. If one character
differs the test fails, so plans can't change. One schema stays (the same one) for complex mode; the post skill's schema is
built per tool from the start.

**Why not leave complex mode as it is and only give the post skill cards?** Two ways of describing tools in one app; the
next person to change a complex-mode tool still has five places to look. **Why not rewrite complex mode's descriptions
while moving them?** Any wording change changes plans, and v1.0.8 was just checked; a move with the byte-for-byte test
carries no risk. Better wording can come later, measured on its own.

---

## 3. The post deep dive: what the user gets

| The user… | MAIA… |
|---|---|
| pastes a link: *"What are people saying under this? https://x.com/…/status/123"* | matches the post, goes straight to the deep dive (no check: they know the post) |
| describes a post: *"her Facebook post on the excise vote in March"* | up to 5 candidate cards (MEP · platform · date · first lines · **link** · comments listed / stored); the user clicks **"This post"** or "None of these" |
| asks for the overview: *"How was it received? Biggest themes? What do people say?"* | the overview pack (section 6), opening with *"190 of the 26,790 comments on this post are in MAIA's data"* |
| asks something specific: *"Did anyone mention the excise? What did supporters say?"* | stays on the post (chip above the input) and plans with the post tools (section 5) |
| clicks ✕ on the chip, or asks about something else | leaves the post |
| clicks **"Dig into this post"** beside a post cited in an answer (decision 2) | the deep dive on that post, no search, no check |

## 4. Finding the post

### What the data says about links (local copy, 16 Dec)

| Platform | Stored link | Post id in the link | Matching |
|---|---|---|---|
| X | `x.com/<account>/status/<id>` | 100% | id from the link |
| Instagram | `instagram.com/p/<id>/` | 100% | id from the link |
| TikTok | `tiktok.com/@<account>/video/<id>` | 100% | id from the link |
| YouTube | `youtube.com/watch?v=<id>` | 100% | id from the link (also `youtu.be/<id>`, `shorts/<id>`) |
| LinkedIn | `linkedin.com/feed/update/urn:li:activity:<id>/` | 100% | id from the link |
| Facebook | 63% `/<account>/posts/pfbid…`, 33% `/reel/<n>/`, the rest videos, events | **555 of 175k** | the cleaned link, exactly |

Cleaned = lower-case host, no `www.` / `m.` / `web.`, no tracking parameters, no trailing slash.

### The order

1. **A link** (the router's `post_link`, section 7): `api.post_lookup(link)`.
   - Five platforms: platform + id read from the link. Matches on the **comments** too, so the ~54k posts with comments but
     no post record are found.
   - Facebook: the cleaned link against `posts.url`. The address-bar link (`/posts/pfbid…`, `/reel/…`) matches. The
     **Share → Copy link** form (`facebook.com/share/p/…`) is stored for none: it goes to step 3 with a line saying why
     (decision 5).
2. **A post the chat already holds** (the chip, `ChatIn.post`), or the **"Dig into this post"** button.
3. **A description**: the existing own-posts search (`retriever.search` on `posts`), kept to the MEP, platform and dates the
   reading has. Top 5 to the choice card. One card that matches the link exactly is not shown as a choice.

**Why a URL parser, not the router:** a link is a fact, read by code; the router only says the question is about one post and
copies the link (router word patterns stay at 32, `router_budget.json`). **Why the choice card reuses the "which member?"
pop-up (`confirm`):** a click can't be misread, and the mechanism exists.

## 5. The post tools (specific questions)

### The planner

The same pattern as complex mode, smaller: **one plan** (one AI call), code checks it, **one correction** at most, then the
steps run in order. A step can use an earlier step's result: `s1.top` (the first row of a count), `s1.top:3` (its first
three rows). Example, *"which theme got the most likes, and what did those people say?"*:

```
s1  count     by: theme, sort: likes
s2  comments  theme: s1.top, sort: likes
```

**Why not a free loop** (the model calls a tool, reads the result, calls again): more run-to-run variation, more calls, more
time; one plan with references covers questions whose second step depends on the first. **Why not SQL only:** SQL the model
writes varies from run to run; a tool with fields runs the same query every time, and code checks its values (a theme this
post doesn't have is sent back, never searched). The same reason complex mode's tools have fields.

### The cards (the text the planner reads)

The planner's opening, as it would be sent:

> You plan how to answer a question about ONE social-media post by a Member of the European Parliament and the comments
> under it. MAIA holds {stored} of the {listed} comments posted under it; you plan over those. Write the whole plan at once;
> you do not write the answer. Each step has an id (s1, s2 …) and a tool. A step can use an earlier step's result: "s1.top"
> (the first row of a count), "s1.top:3" (its first three rows). Most questions need one to three steps.

**`comments`**

> Comments under this post that match: words to look for (by meaning and by the words themselves), theme, stance (+
> supportive, 0 neutral or mixed, − critical), kind (a specific point, support, criticism, other), dates, at least N likes.
> Sorted by likes, date or relevance. Use it when the answer needs what people said, in their words.

| Field | Values |
|---|---|
| `text` | words to look for, or null |
| `theme` | this post's themes (from the data), or a reference (`s1.top`) |
| `stance` | `+`, `0`, `-` |
| `kind` | `specific`, `support`, `criticism`, `other` |
| `date_from`, `date_to` | dates, or null |
| `min_likes` | number, or null |
| `sort` | `likes`, `date`, `relevance` (relevance only with `text`) |

Runs: SQL on `api.post_comments` (filters), with the meaning search on the post's own rows (pgvector, `embedding`) when
`text` is given. **The answer gets the first 40 by the sort; how many matched is always counted and said** (a stated limit,
for the answer's length and time, not a silent cap: "40 of the 212 critical comments, the most liked").

**`count`**

> How many comments, split by theme, stance, kind or day, with their likes. Takes the same filters as comments. Use it for
> how many, what share, which most.

| Field | Values |
|---|---|
| `by` | `theme`, `stance`, `kind`, `day` (a list: two give a cross table) |
| `sort` | `count`, `likes` |
| the filters | as `comments`, without `sort` |

Runs: SQL on `api.post_comments`. Every row is returned (no row limit).

**`sql`** (decision 3)

> One SQLite SELECT over the table post_comments (comment_id, text, text_original, theme, theme_stance, stance, kind, likes,
> commented_at, repeat_copies) when comments and count can't express what is asked: for example comments longer than 50 words
> by stance, the share of likes going to critical comments each day, the most repeated identical comments. Read only.

| Field | Values |
|---|---|
| `query` | one SELECT |

Runs: in the sandbox (below). Up to 200 rows back; more is said ("the first 200 of 1,450 rows"). The query is shown in
"How MAIA searched".

### The sandbox for `sql`

- An in-memory SQLite database made for this question, holding **one table: this post's stored comments** (at most 4,372
  rows, no embeddings).
- Read only, enforced by SQLite itself, not by reading the query: `PRAGMA query_only`, an authorizer that allows reading
  that one table and nothing else, a progress handler that stops a query after 2 s.
- **Why SQLite and not Postgres behind a filter or a role:** nothing else is in the copy, so a wrong query can't reach another
  post's comments. A filter is a parser that, if wrong, exposes everything; a Postgres role with row security is more Cloud
  SQL setup for the same result.

### Checks (code, before running)

| Check | Sent back as |
|---|---|
| a theme, stance or kind the post doesn't have | "this post has no theme X; its themes are …" |
| a reference to a step that doesn't exist or comes later | "s3 points to s4, which runs after it" |
| `sql` that SQLite can't prepare, or that reads anything but post_comments | SQLite's own message |
| `sort: relevance` without `text` | "relevance needs words to look for" |

After the one correction, a step still wrong is skipped and **said** ("one part of the question couldn't be searched: …").

## 6. The overview (fixed, no planner)

Overview questions are the main use (what people say, the biggest themes, how it was received, public sentiment). They are
answered from about six fixed queries, **the same every run**, and the model only writes them up.

| # | Query | From |
|---|---|---|
| 1 | the post: MEP, platform, date, text, link, comments listed vs stored | `posts`, `platform_posts`, `api.post_comments` |
| 2 | stance split (+ / 0 / −), set against the MEP's usual split on that platform | the post's comments; `api.members.pct_*` |
| 3 | top themes: count, share, stance; what is unusual against the MEP's own themes | the post's comments; `themes` (per MEP and platform) |
| 4 | kinds: specific point / support / criticism / other | the post's comments |
| 5 | the most-liked comments, overall and 2–3 per top theme, as quotes | the post's comments |
| 6 | timing (first day vs later) and repeated copies (identical comments) | the post's comments |

Handed over in the retriever's shape (a table plus comment items) through the same `kit.write`: citations, LIMIT lines, the
answer and the source check work unchanged. A question that is both ("how was it received, and did anyone mention the
excise?") gets the pack **and** a plan for the specific part.

**Why fixed queries and not the model reading the comments:** every stored comment already has its theme, stance and kind;
counting is exact, free, the same every run, and agrees with the dashboard. **Why the comparison with the MEP's usual
reception** (decision 4): "82% critical" means little without "their posts average 40%"; the data is already there.

## 7. Router, entrance and follow-ups

- **Two new reading fields**, owned by the material stage: `about_one_post` (true/false) and `post_link` (the link exactly as
  written, or null). The description reuses existing fields (member, platform, dates, topic). **No new word patterns.**
- **Follow-ups:** the router is told "this conversation is about post X" (as with members in focus) and decides whether the new
  question is still about it. `meta.post = {platform, post_id}`; the panel sends it back as `ChatIn.post`.
- **Order:** `SKILLS = (POST, COMPLEX)`. The post skill is asked first, so a post question never becomes a complex plan.
- **A question about a post and something else** ("how was this received, and how did her group vote on the TPD?"): the post
  skill answers the post part, and the answer says which part to ask separately (CLAUDE.md 4, no silent half-answers).
  Decision 6.

## 8. Data, tracing, panel, limits

### maia-db migration 023 (index only)

- `CREATE INDEX CONCURRENTLY comments_post ON comments (platform, post_id)`: no rows rewritten, no vectors touched, the live
  app keeps reading while it builds. Today one post's comments take about 25 s (a full read of 12M rows).
- `api.post_comments(platform, post_id)` and `api.post_lookup(link)`, `GRANT EXECUTE` to `maia_read`.
- Measured on the local copy first: index size (estimate 0.5–1 GB, about $0.10–0.20 a month on Cloud SQL) and build time,
  reported before Cloud SQL.

### Tracing (both skills)

- `trace.population.post_dive`: the post, how it was found, coverage, each pack query (rows, ms), each step with its SQL.
- **The question log keeps `search_steps` and the plan or pack, for complex mode too** (`main.py:746` today keeps origins,
  sources and the table only). A live answer like the Italy brief's answer A can then be diagnosed from the log, without
  reproducing it.

### Panel (maia-fe, dashboard v1.5.9)

- The post choice card (the "which member?" pop-up with link, date, first lines, counts).
- The post chip above the input, with ✕, kept with the chat in the browser.
- "How MAIA searched" shows the pack's queries and the steps (with the SQL).
- "Dig into this post" beside cited posts (decision 2).

### Limits every answer states

- Coverage, always: "N of the M comments on this post are in MAIA's data" (median 9 stored per post; 90% of posts 93 or fewer).
- A post with comments but no post record: the comments are analysed, and the answer says it can't show the post's text.
- 1–4 comments: listed whole, no percentages.
- A Facebook share link: "this kind of link can't be matched", then the cards.

## 9. Decisions

| # | Decision | Recommendation |
|---|---|---|
| 1 | Tool cards per skill; complex mode's moved word for word with the byte-for-byte test | yes |
| 2 | "Dig into this post" button beside cited posts | yes: one click, no search, no check |
| 3 | The `sql` tool in this release | yes: it's what was asked for; the sandbox makes it safe |
| 4 | Comparison with the MEP's usual reception in the overview | yes |
| 5 | Facebook share links: fall back to the cards (vs ask the user for the address-bar link) | the cards: nothing for the user to redo, and the answer says why |
| 6 | A question about a post and something else: post part answered, the rest said to ask separately (vs a post step inside complex mode) | ask separately now; a post step in complex mode only if users mix them |

## 10. Tests

- **Offline (free), on the 5-MEP sample**, posts picked by SQL, expected values from SQL:
  - complex mode's prompt and schema byte for byte from the cards;
  - the link match per platform, incl. a post with comments but no record, and a Facebook share link to the cards;
  - a description to cards to pick;
  - the pack's numbers against SQL, the coverage line, the few-comments case;
  - each check sends back what it should; references (`s1.top`) resolve;
  - the sandbox: another post's comments can't be read, a write is refused, a slow query stops at 2 s;
  - a follow-up keeps the post; ✕ leaves it; the post skill is asked before complex mode.
- **Paid, after the offline tests pass:** about 10 questions on 3–4 real posts (overview and specific), with answers.
  Estimate $0.30–0.60 on the organisation key; the figure confirmed before running.

## 11. Cost and time per question (estimates)

| Question | Calls | Cost | Time before the answer starts |
|---|---|---|---|
| overview | reading + answer + source check | about $0.02–0.04 | 1–3 s of SQL (with the index) |
| specific | + plan (+ one correction) | about $0.03–0.06 | + 3–8 s |

Complex mode for comparison: 20–80 s.

## 12. Order of work

| Step | What | Cost |
|---|---|---|
| 1 | Tool cards; complex mode's moved, byte-for-byte test | free |
| 2 | maia-db 023 on the local copy: measure, `api.post_comments` / `api.post_lookup`, tests | free |
| 3 | Router fields + tests (no new patterns) | free |
| 4 | `skills/post.py`: finding the post, the pack, the hand-over + tests | free |
| 5 | `skills/post_tools.py`: the three cards, the planner, the sandbox + tests | free |
| 6 | Tracing and question-log fields, both skills | free |
| 7 | Panel: card, chip, steps, button | free |
| 8 | Paid check (cost stated first) | $0.30–0.60 |
| 9 | Release: maia-db 023 on Cloud SQL, then maia-be v1.0.10, then dashboard v1.5.9 | Cloud Build only |
