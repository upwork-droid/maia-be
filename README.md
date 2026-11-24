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
3. The EU layer: still to do. Includes `eu.json`, six platforms as rows, member states, national party + EP group,
   plenary in place of Diet speeches, no LDP / yen / Yahoo, EU card metadata keys. Until then `store.py` maps the member
   state onto KAI's `prefecture`.
4. New strategies: still to do (votes, platform cards and posts, country context, edge cases; tags as filters only).
5. KAI's offline tests (`tests/test_offline.py`) still build SQLite + Chroma: to be ported to the EU sample.

## Tests

```
cd maia-api
../.venv/bin/python -m pytest tests/test_store.py -q   # needs maia-db/local_db.sh start + the sample loaded
../.venv/bin/python tests/test_auth.py                 # login, offline
```
