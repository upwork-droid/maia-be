# maia-be

MAIA's question-answering service: a copy of KAI's `6_chatbot/app` (commit 13aa1cf, see `ORIGIN.txt`), moved from SQLite +
Chroma onto maia-db (Postgres + pgvector) and then made EU-specific. Read only: it connects as `maia_read`.

## How it reads maia-db

- `app/store.py`: `Store.q()` takes KAI's SQL unchanged (`?` placeholders become `%s`, `LIKE` becomes `ILIKE` because
  SQLite's LIKE ignored case). `Store.cols[...]` are `Collection`s with Chroma's `query` / `get` / `count` and its where
  filters (`$and`, `$or`, `$in`, `$nin`, `$eq`, `$ne`, `$gt(e)`, `$lt(e)`), answered with pgvector (cosine distance, as
  KAI's Chroma). Collections: `cards`, `comments`, `platform_cards`, `platform_posts`.
- maia-db migration `008_api_views.sql`: schema `api` with KAI's table names as views over MAIA's tables (`members`,
  `evidence`, `build_info`), the four `*_search` views, and `in_period()` / `round(float, n)`, which KAI had in SQLite.
  The API's connections read schema `api` first, so MAIA's own tables keep their names.
- Comments are searched exactly when the question names members; otherwise the binary index picks
  `VECTOR_CANDIDATES` (400) and the exact distance orders them.
- Settings: `MAIA_DATABASE_URL` (maia_read's connection), `VECTOR_CANDIDATES`; the rest as in KAI (`app/config.py`).

## Status (24 Nov 2026)

1. Postgres store: done (`tests/test_store.py`, 11 tests on the local 5-MEP sample).
2. KAI-named views: done (maia-db 009). The data reads in KAI's own vocabulary, so `app/scope.py`'s rules and gate
   apply unchanged: card points with `source` / `point_type` / `sentiment` / `tobacco_side`, platforms by name
   (Facebook … LinkedIn, TikTok), comments with their theme's sentiment and `comment_ts`, and KAI's `themes`,
   `member_platforms`, `comment_days` (a table maia-ingest fills), `comment_text`, `comment_merges`, `evidence` (with one
   plenary summary per member, as KAI's "Diet speeches"). Japan-only tables (`payments`, `issues`, `issue_tags`, `roles`,
   `comment_reactions`, KAI's government `posts`) get no view: the code that reads them is switched off in step 3.
3. The EU layer:
   - 3a, data in KAI's vocabulary (maia-db 009): done.
   - 3b, who filters (done, 24 Nov): member state, EP group and national party (`app/scope.py`, the one place filters are
     applied), "searched for tobacco ties" (KAI's Yahoo flag), six platforms; followers / posts / reactions as rows
     (maia-db 010 `platform_stats`, summed over the chosen platforms); EP leadership posts and committees (with English names)
     in place of government posts; plenary speeches in place of Diet speeches; change over time on the dashboard's own two
     windows (first / last 3 months of the data) and the weekly activity rows. Gone: prefecture / PR block, LDP caucus,
     Yahoo web search (no EU MEP has one), political-fund payments, party roles and tobacco-body roles, issue tags.
     The panel's request (`main.py` Filters) takes `party`, `ep_group`, `member_state`, `tobacco_searched`.
     Tests: `tests/test_eu_filters.py` (9, every number checked against a direct count).
   - 3c, done (24 Nov): `app/country/eu.json` (the default; `MAIA_COUNTRY`), the router's instructions rewritten for the EU
     (MEPs, EP groups and national parties, member states, EP posts and committees, the 16 EU evidence types, the tobacco
     categories, "not searched" is never "no ties", topic words in English + the main original languages, EU worked
     examples), the answer and relevance instructions (answers in English; Japanese-only rules and examples gone).
     `tests/test_pipeline.py`: every question type end to end on the sample (route -> scope -> strategies -> gate ->
     context), no paid calls: the gate drops nothing and no Japan-only wording reaches the answer model.
     Not yet tried with the real router and answer models (OpenAI, paid): after step 4.
4. New strategies (done, 24–25 Nov; maia-db 012–013):
   - the MEPs' own posts: a new source "posts" (LinkedIn cards and single posts, point type `own_posts`, their own rules in
     `scope.RULES`: platform and period apply, a commenter stance or a tobacco filter leaves them out). One step for every
     question type (`retriever.own_posts`): a named MEP's platform cards whole + their posts closest to the question; otherwise
     the closest in scope; a topic adds the posts that contain its words. Their own column in the sources table.
   - votes on tobacco files: a table target (`votes`, group by position or file) and a line in the member record ("not
     collected" for MEPs outside the searched countries).
   - country background: the settled facts of the countries in question (politics; laws, industry, regions and EU vs national
     law when about tobacco), as a marked [C] block with sources, never an MEP's position (`retriever.background`).
   - checked notes (`edge_cases`): shown when their MEP is in scope or their words are in the question.
   - comment tags: ordering only (specific comments first as quotes, `SPECIFIC_FIRST`), never counted.
   - every searchable item now carries the MEP's name.
5. KAI's offline tests, ported (done, 25 Nov): `tests/test_offline.py`, 35 tests in KAI's families on the sample, no paid
   calls (the router, embedding, answer, fact check and relevance check are stubs). Every number is checked against the data
   (a direct count in maia-db, or the dashboard's people.json), never written into the test. Includes the no-leak matrix
   (every path x every kind of who x every filter, ~400 combinations, and what the answer model finally reads) and the
   dashboard as ground truth. KAI's own file is kept in `tests/kai_reference/` (not run). What the port found and fixed:
   an empty word list in eu.json matched every question (all read as pointing back at a list); "member state" read as
   "the members state …" (own words); the API crashed at start-up (a removed setting); the login expected KAI's roles; the
   country background ignored "Search in"; "only their own posts" still attached tobacco evidence; MEP names in code examples.

## Dashboard check

`dashboard_check.py` (KAI's, the user's measure, ported 26 Nov 2026): does retrieval put in front of the answer model what the
dashboard shows? The scoring, the stages of a miss (reading, stopped early, sources, gate, search, wrong number) and the report are
KAI's unchanged; the cases are EU: critical / platform themes, evidence and committees of single MEPs, the tobacco categories in 14
wordings (as the router defines them), counts by EP group, national party and member state, those counts under panel filters (incl.
one with none: it must say 0), and conversations (follow-ups, switching MEP, compare, the member box, "how many of them from <member
state>?"). A fix counts only if this improves and nothing that passed before fails; never edit the checker to make results pass.
`--reuse` replays the saved AI readings (free); a fresh run is a few cents on OpenAI. Reports: `reports/dashboard_check_<time>.md`.

## Retrieval snapshot

`retrieval_snapshot.py` (ported from KAI, 26 Nov 2026): what MAIA collects for a fixed set of cases, recorded once and replayed after
every code change. `record` calls the real router once per question (OpenAI, the cost is printed at the end) and saves its raw replies
and the question embeddings in `reports/snap_cache.json`; `replay` (free) runs today's code on them; `diff` compares two snapshots.
Cases: a scope matrix (11 question types x no member / one member / a group from the list on screen, under 12 panel filter sets,
LinkedIn and the EU who-filters included) and 4 short chats turn by turn; an EU `eval_questions.jsonl` is picked up when there is one.
Every case is checked by an independent scope checker (`violations`): anything collected outside its filters is counted.
`check_scope.sh` replays it against `reports/snap_base.json` before every deploy (0 gate drops, 0 items outside the filters).
Record the baseline after the vectors are in (on the real data): `../.venv/bin/python retrieval_snapshot.py record --out reports/snap_base.json`.

## Deploy (Cloud Run)

`Dockerfile` (python 3.13-slim, app/ only: `.gcloudignore` sends nothing else, never `.env`) and `deploy_cloudrun.sh`: service
`maia-be` in asia-southeast1, **internal ingress** (only the EU dashboard reaches it, through the private network), 0 instances
when idle, 1 GB, maia-db over Cloud SQL's private IP, the question log on the private bucket `<project>-maia-usage`. It runs
`check_scope.sh` first (offline + login tests, the snapshot replay once it has a baseline), refuses uncommitted code, and checks
every one-time setup (secrets `maia-openai-api-key`, `maia-read-url`, `eu-session-secret`; the bucket; Private Google Access),
printing the command for anything missing. **The login is checked here too** (`app/main.py` `who_from_cookie`): with
`SESSION_SECRET` (the dashboard's) every `/api/` call except `/api/health` needs the dashboard's `__session` cookie, and the user
and roles come from it, never from `X-Auth-*` headers as sent (`tests/test_api_login.py`); `MAIA_REQUIRE_LOGIN=1` (set by the
deploy) refuses to start without the secret.

## Inspector (local only)

`inspector.py` (Streamlit, a slim port of KAI's, 26 Nov 2026): one question through the backend's own pipeline (`main.prepare`, so
exactly what the panel gets): how it was read, the scope and the `where` (also as SQL), every item with its distance and how it was
found, gate drops, the member records, table, country background and notes, and the exact messages the answer model reads; then, on
request, the answer and the source check, with what each step cost. "Manual" reading skips the router's AI call. Vector search
compares the binary index with an exact search over all comments (recall). KAI's Browse and SQL tabs are pgAdmin + the `inspect` views.

```
../.venv/bin/pip install -r requirements-dev.txt      # once: streamlit, never in the container
MAIA_DATABASE_URL=postgresql://maia_read:local-read@localhost:5433/maia ../.venv/bin/streamlit run inspector.py
```
It needs `OPENAI_API_KEY` and `CHAT_MODEL` (best in `maia-be/.env`, which wins over the shell's key).

## Tests

```
cd maia-be
../.venv/bin/python -m pytest tests/test_store.py tests/test_eu_filters.py tests/test_pipeline.py tests/test_offline.py -q
../.venv/bin/python tests/test_auth.py                 # login, offline
```
The first line needs maia-db/local_db.sh start and the 5-MEP sample loaded (maia-ingest --members 256810,256807,256869,197475,257081
--embed stub). About 3 minutes, mostly the no-leak matrix.
