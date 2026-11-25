# maia-api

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

## Tests

```
cd maia-api
../.venv/bin/python -m pytest tests/test_store.py tests/test_eu_filters.py tests/test_pipeline.py tests/test_offline.py -q
../.venv/bin/python tests/test_auth.py                 # login, offline
```
The first line needs maia-db/local_db.sh start and the 5-MEP sample loaded (maia-ingest --members 256810,256807,256869,197475,257081
--embed stub). About 3 minutes, mostly the no-leak matrix.
