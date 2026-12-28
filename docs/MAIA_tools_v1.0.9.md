# MAIA v1.0.9: skills and tools

Paths are relative to `maia-be/app/`. Numbers are the constants in the code at v1.0.9.

## 1. Where tools sit in the request path

```
question ─► router (1 LLM call, structured output)
              │  reading: who / material / dates / platform / asks[] (each: material, capability, who_from, about_post)
              │  route/asks.py checks each ask against SUPPORTED (what MAIA can do); never trusts the model's "answerable"
              ▼
          skill selection (skills/__init__.py)
              ├─ no skill  ─► retriever (ordinary search) ─► answer
              ├─ complex   ─► skills/complex/   planner ─► tools ─► answer      (multi-ask questions, capability "rows")
              └─ post      ─► skills/post/      find post ─► summary and/or planner ─► tools ─► answer   (about_one_post set)
```

`skills.chosen` asks each skill in order, post first and then complex (`Skill.applies`). `skills.rescuer` lets a skill take
over a question the ordinary search left unfinished, such as an ask with no material.

Both skills share the planner machinery in `skills/planner.py`:
1. **Plan.** One LLM call writes the whole plan as `{"steps": [...]}` under a strict JSON schema. Each step names one tool
   and fills only that tool's fields. Allowed values (EP groups, files, themes …) come from the data.
2. **Check.** Code checks the plan: the skill's own checks plus each tool's `check`.
3. **Send back once.** If the plan has problems, the planner gets them as text (`planner.send_back`) and rewrites the whole plan.
   A second failure is stated in the answer; it doesn't loop.
4. **Run in waves.** `planner.run_waves` runs every step whose inputs are ready in parallel (`asyncio.gather`), then the next
   wave. References only point backwards. Out of time, or steps left blocked behind a failed one, stops the run, and the
   answer says which steps didn't run.

## 2. The tool interface (`skills/base.py: Tool`)

Each tool is one file holding everything about it. The planner's tool list (`planner.tools_text`) and step schema
(`planner.step_props`) are built from these files, so the description the model reads and the code that runs it can't drift.

| Field | Meaning |
|---|---|
| `name` | tool name in the plan |
| `description` | exactly what the planner reads about the tool |
| `fields` | `name -> f(store) -> JSON schema`; enums are built from the data |
| `run` | `async (ctx, k, step, handle) -> result` for later steps and the trace |
| `makes` / `accepts` | the references a later step can use (`""`, `.against`, `.top`, `.top:K` …) |
| `check` | `(step, ctx) -> [problem, …]`, in words for the planner |
| `step_text` / `result_text` / `shown` | what the user sees ("How MAIA searched", the "found" line) |
| `group_label` | the name of a group this step makes, before it runs |

A golden file, `tests/golden/complex_planner_v1.0.9.json`, pins the complex planner's system prompt and plan schema.
`test_tool_files.py` checks that each tool is self-contained.

---

## 3. Complex mode (`skills/complex/`): 5 tools

**Model.** Groups of MEPs travel between steps as data, not as reworded sentences. Each step has `within`, which can be:
- `ALL`;
- a start group: `CHAT` (the conversation's MEPs) or `NAMED` (the MEPs the question names);
- an earlier step's result: `s1`, `s1.against`, `s2.listed`, `s2.top:5`.

`groups.Groups` maps handles to `{ids, what, size}`. Since 23 Dec the planner's intro names each start group's members
(`sql_rows.members_text`, up to 20).

**Plan checks** (`skill.check`):
- step ids are unique, and every reference points to an earlier step of a kind that `makes` it;
- conditions on who (member_state, party …) appear only on `find_members` steps;
- `ALL` is refused when the question names a group, unless the planner keeps it after being told;
- every step that serves an ask names it (`ask: n`), and every non-write ask has a step serving it (`serving` / `serves`);
- an ask's grouping (`by`) is present on its votes or table step;
- asks that count different tobacco categories can't share one merged table.

**Conditions per ask.** `ask_conditions` (one LLM call) assigns the question's dates, platform and stance to each ask.
`route/asks.conditions_for` then drops what the ask's material can't take, so a vote never gets a platform filter.

### 3.1 `find_members` (`find_members.py`), code only
- **Does:** builds a group from conditions on who the MEPs are: member_state, ep_group, party, gender, tobacco_category
  (each with an `_except` list), committee, `tobacco_searched`, `with_tobacco_evidence`.
- **Data:** the in-memory member table (`store.members`). Enums come from `store.enums` and `store.committee_codes`.
- **Makes:** `""`, i.e. the step itself is the group.
- **Why its own tool:** rewording "exclude anyone from Hungary" as "non-Hungarian" in plain text had searched the Hungarians.
  Here every condition is a typed field.

### 3.2 `votes` (`votes.py`)
- **Fields:** `file` (enum from `votes`), `part` (`final` / `amendments`), `by` (list of breakdowns from `router.GROUP_BY`).
- **Run:**
  1. `vote_groups` splits the step's group by position in SQL on `votes`. The final vote is picked by
     `scope.FINAL_VOTE_MARKS`.
  2. It registers one handle per position.
  3. It builds the vote table through the shared request runner (`run_request`, `code_request`).
- **Makes:** `.for`, `.against`, `.abstention`, `.did_not_vote`. With `by`, it also accepts `.<position>.top:K`.
- **Dates:** `route/asks.vote_step_conditions` (23 Dec). A vote that serves an ask about votes takes that ask's period. A vote
  used only to pick out MEPs, for an ask about comments or posts, takes none; the period stays on that material's steps.
- **Check:** the file was voted inside the ask's period. Otherwise the problem names the files that were.

### 3.3 `table` (`table.py`)
- **Fields:** `request` (plain words), `by`.
- **Run:** `run_request`. The router reads the request like any question (one LLM call). The reading is then:
  1. given the ask's conditions (`apply_ask`);
  2. bound to the group (`bind`): `member_ids` becomes the group, and the request's own member filters are ANDed via
     `scope.who_sql`, so a request can narrow the group but never widen it;
  3. run through the ordinary retriever's table path.
- **Dedup:** steps with the same meaning (group, metric, `by`, dates, topic) run once (`run_request.meaning`).
- **Makes:** `.listed` (the MEPs it lists), `.top`, `.top:K` (the MEPs in the first K rows).

### 3.4 `search` (`search.py`)
- **Fields:** `material` (`comments` / `own_posts` / `tobacco_evidence` / `facts`), `request`.
- **Run:** `run_request`, with the request headed by the material's own lead text so the router reads the right source. The
  reading's `suggested_sources` is forced to include that material's sources. Conditions come from `conditions_for`, using the
  search's material.
- **Returns:** the ordinary retriever's ranked passages, by meaning and by words. This is a **sample**: the best matches, not
  every match.

### 3.5 `sql` (`sql.py` → `sql_rows.py`)
Serves the `rows` capability: every post or comment that meets the conditions, listed or counted. See section 5.

---

## 4. Post deep dive (`skills/post/`)

**Entry.** The router's `about_one_post` is `overview`, `specific` or `both`, and each ask gets `about_post`. Asks in the same
question that aren't about the post get a LIMIT line: they need their own question.

### 4.1 Finding the post (`find.py`, `skill.find_post`), before any tool
They are tried in order:
1. **A link in the question.** Matched by regex, then resolved by maia-db (`api.post_lookup`, migration 023), never by the
   LLM. It handles X, Instagram, TikTok, YouTube and LinkedIn ids, and Facebook links that match a stored post. A Facebook
   share link names no post, so it falls through to candidates and the user is told why.
2. **The chat's current post, or one picked with "Dig into this post".**
3. **An earlier answer's post** (`P1`, `P2` …, from the post trace the panel sends back; `shared.earlier_posts`). The router
   returns `earlier_post`.
4. **A description.** A vector search over `platform_posts` (single posts, not period cards), within the reading's MEP,
   platform and dates, with `config.EXTRA_MAX_DISTANCE`. Up to `CANDIDATES = 5` cards are returned; the user picks one, and the
   choice is returned as `meta.post_choices`. MAIA never guesses.

### 4.2 Summary (`summary.py`): fixed queries, no planner
Used for `overview` and `both`. Five parts, each a `parts_answer` section in the answer step's usual context shape:
1. **The post:** its text, link, and stored vs listed comment count.
2. **Reception:** the split by each comment's theme stance, next to the MEP's usual split from `api.members.pct_*`. Both are
   counted the dashboard's way.
3. **Themes:** each theme's share on this post vs its share overall.
4. **Most-liked comments:** the top `TOP_LIKED = 10`, plus the top `PER_THEME = 2` of each theme. Comments marked as specific
   points sort first among equals.
5. **Timing and repeats:** timing is omitted on Facebook (`time_known` is false). Repeated texts use `repeat_copies - 1`.

With `FEW = 4` comments or fewer, there are no shares; the comments are given whole.

### 4.3 Planner (`dive.py`)
- **When:** `specific` and `both`.
- **Tools:** `comments`, `count`, `sql`.
- **Reference:** only one exists. `"s1.top"` / `"s1.top:3"` from a count by theme feeds a later step's `theme`.
- **Checks:** unique ids, known tools, `.top` only from a count by theme, and each tool's own `check`.

**Filters** (`rows.py`, shared by comments, count and the check), as SQL on `api.comments_search`:
- the post: `platform_key = ? AND post_id = ?`, served by the `comments_post` index (migration 023);
- `theme` (a label or a `.top` reference), `reception`, `date_from` / `date_to`, `min_likes`;
- `text`: words (`words_sql`) **OR** cosine distance `embedding <=> q` ≤ `config.TOPIC_MAX_DISTANCE` (0.45).

`reception` is the comment's **theme** stance (supportive / neutral / mixed / critical → praised / neutral / mixed /
criticised). A comment's own tags are never a filter or a count (maia-db 005); they only order the results.

### 4.4 `comments` (`comments.py`)
- **Fields:** the filters above, plus `sort`: `likes` / `date` / `relevance` (`relevance` requires `text`).
- **Returns:** a `count(*)` of all matches, and up to `SHOWN = 40` rows quoted. Comments marked as specific points sort first
  among equals. The answer states "N match; the 40 first by … are quoted".

### 4.5 `count` (`count.py`)
- **Fields:** `by` ⊆ {`theme`, `reception`, `day`} (at most 2, which gives a cross table), the same filters, and `sort`: `count`
  / `likes`.
- **Returns:** every row, with likes summed.
- **Makes:** `.top` when `by` includes `theme`.

### 4.6 `sql` (`post/sql.py` → `sql_rows.py`)
The same tool as in complex mode. The intro gives the planner this post's `platform` and `post_id`, so a query can stay on the
post or reach the rest of the data ("the same text under her other posts").

---

## 5. The SQL tool (`skills/sql_rows.py`), shared by both skills

**What the planner writes:** one PostgreSQL `SELECT` (`query`), plus up to `MEANING_MAX = 5` searches by meaning (`meaning`).

### Views (maia-db 024, schema `ask`)

| View | Columns (main) |
|---|---|
| `members` | member_id, name, member_state, ep_group, national_party, gender, tobacco_category, leadership_post |
| `posts` | member_id, platform, post_id, posted_at, url, text_en, text_original, comments_listed, reactions, tsv |
| `comments` | comment_id, member_id, platform, post_id, commented_at, time_known, likes, repeat_copies, theme_key, theme, reception, text_en, text_original, tsv (~12M rows) |
| `themes` | theme_key, member_id, platform, label, description, reception, share, comments |

- `comments.member_id` is the MEP whose post the comment sits under.
- About 23% of comments have no row in `posts`. The description tells the planner to use `LEFT JOIN` on
  (member_id, platform, post_id); an inner join had dropped 236 of 1,000 rows.

### Search modes
- **Words:** `tsv @@ websearch_to_tsquery('english', …)` on GIN-indexed `tsv`. This is the way to get *every* match.
- **Meaning:** each `meaning` item is `{phrase, of: comments|posts, member_ids?, platform?, post_id?, closest}`.
  - The query reads it as a table, `near_m1` … `near_m5`.
  - Code fills each table through **`store.Collection.query`**, the chatbot's own vector search: the HNSW index, or an exact
    ranking when the filter leaves ≤ 300k rows (`_narrow`).
  - Results are within the panel's filters and the step's group (`scope.ask_member_ids`).
  - `closest` defaults to `NEAR_DEFAULT = 1000`, at most `NEAR_MAX = 5000`.
  - Keys come back from the vector search, and full rows are read from the view by primary key: `comment_key`, migration 025.
    So a `near_m` table has every column, plus `distance`.
  - The answer is told this is a ranking of the N closest, not every comment on the topic.
  - Measured on the full data: ~0.5 s over all comments, 0.2–2.5 s with panel filters.

### Safety, in layers

| Layer | Where | What |
|---|---|---|
| Static check before running | `problems()` | <ul><li>Exactly one statement, starting `SELECT` or `WITH`.</li><li>No schema-qualified names: `ask.`, `public.`, `api.`, `pg_catalog.` …</li><li>No `set_config`, `current_setting`, `pg_*`, `dblink*`, `lo_*`, `*_to_xml*`.</li><li>No placeholders (`:this_meps_member_id`): values must be written in.</li><li>No old `:m1` vector marks.</li><li>Every `near_mN` has a `meaning` item, and every `meaning` item is read by the query.</li><li>`closest` is in range.</li></ul> |
| Scope injection | `prepare()` + `scope.ask_views` | Each view the query names is replaced by a CTE `AS NOT MATERIALIZED (SELECT * FROM ask.<view> WHERE <panel filters + step group>)`, so the planner can't step outside the filters, and Postgres still uses the view's indexes. The `near_m` tables are CTEs too. |
| Database role | `execute()` | `SET LOCAL ROLE maia_ask` (it can read only the four views), `search_path = ask, public`, inside a transaction |
| Time | `execute()` | `SET LOCAL statement_timeout = 15000ms` (`SECONDS = 15`) |
| Size | `execute()` | Server-side cursor, `fetchmany(ROWS + 1)` with `ROWS = 200`. When there are more, `count(*)` runs in a savepoint, and a count that times out gives `total = None`, which is said. |
| Errors | `execute()` | Postgres' own message goes back as a step note: timeout, a permission error naming the views, or a syntax error |

### What the answer gets (`material()`, `sources()`, `post_cards()`)
- The first 200 rows. Text cells are cut at `CELL = 300` characters; `tsv` and `embedding` are hidden.
- The total count, which is always stated.
- What each `near_m` table read.
- Every post a row names becomes a card with its link (`CARD_WORDS = 600`). The answer cites it as `[post n]`, and
  `answer.check_links` keeps only marks that resolve to a stored link.
- The sources table lists every MEP the rows link or name.

### Trace
`{rows, total, ms, scoped views, meaning reads}` is recorded per step. The question log also keeps the router's reading
(`base.reading_record`) and every plan (complex mode).

---

## 6. Worked example: complex mode

*"Since September, what have commenters said on the pages of MEPs who voted against the excise recast, and which party do
most of them belong to?"*

| id | tool | within | fields | ask |
|---|---|---|---|---|
| s1 | votes | ALL | file: excise recast, part: final | 1 |
| s2 | table | s1.against | request: "count by national party", by: [party] | 2 |
| s3 | search | s1.against | material: comments, request: "what commenters say" | 1 |

- s1 is a vote used only to pick out MEPs, so it takes no period (`vote_step_conditions`).
- The "since September" condition goes to s3, through `ask_conditions` → `conditions_for`.
- s2 and s3 run in the same wave, after s1.

## 7. Limits the answer always states

| Limit | Value | Where |
|---|---|---|
| SQL rows read by the answer | 200 (total always counted) | `sql_rows.ROWS` |
| SQL time | 15 s | `sql_rows.SECONDS` |
| Meaning searches per query | 5 | `sql_rows.MEANING_MAX` |
| Rows per meaning search | 1,000 default, 5,000 max | `sql_rows.NEAR_DEFAULT`, `NEAR_MAX` |
| Comments quoted (post tool) | 40 (matches always counted) | `post/comments.SHOWN` |
| Post candidates offered | 5 | `post/find.CANDIDATES` |
| Planner send-backs | 1 | `planner.send_back` |
| Facebook comment times | not available (dated by the post) | `time_known` |
