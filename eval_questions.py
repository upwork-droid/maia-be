"""End-to-end test run: every question in eval_questions.jsonl through MAIA's real pipeline (router -> scope -> search -> answer ->
source check), exactly as the chat panel sends it, with automatic checks and a saved report. Nothing is deployed. Ported from KAI's
eval_questions.py (27 Nov 2026); the questions are the EU's (eval_questions.jsonl). Reads the real data (MAIA_DATABASE_URL, .env).

  cd maia-be && ../.venv/bin/python eval_questions.py                       # all questions (~41, ~15-20 min, ~$1-2 on OpenAI)
  cd maia-be && ../.venv/bin/python eval_questions.py --only who-01,facts-02 # some questions
  cd maia-be && ../.venv/bin/python eval_questions.py --group Tobacco        # one group
  cd maia-be && ../.venv/bin/python eval_questions.py --no-answer            # router + retrieval only (no answer call): cheaper
  then compare runs:  ../.venv/bin/python compare_runs.py reports/eval_*_a.jsonl reports/eval_*_b.jsonl   (when ported)

Writes reports/eval_<time>.md (readable: per question the route, who, what was retrieved with distances, table totals, the
answer, the checks) and reports/eval_<time>.jsonl (everything, incl. the exact context: browse it in the inspector's "Test runs").

Each question in eval_questions.jsonl: id, group, q, optional sources / filters / history, expect {...}, note. Checks:
  type                 query_type (one or a list)
  members_named        these MEPs (by name, as in the data) must be selected or appear in the sources; not_members_named: none of these
  members / members_only / not_members   the same by member_id
  who_contains         a "who" step whose description contains this text
  answer_contains      every string appears in the answer        answer_contains_any   at least one appears
  answer_contains_sql  the value each SQL query gives (on maia-db, when the test runs) appears in the answer: the dashboard's
                       number, never one written into the test (a count matches with or without thousands separators)
  answer_starts        the answer starts with this (fixed replies)
  no_sources           nothing retrieved                         no_vectors            no vector search ran
  no_table / table_totals {k: v}                                 sources_include / sources_used_only / missing_sources
  comments             at least one raw comment retrieved        comment_platform_only all retrieved comments from that platform
  comment_date_max     no retrieved comment after this date      point_types           a card of one of these types retrieved
  party_only           every source member is in this party      standalone_contains   the rewritten question contains this
  table_target         the answer's table is over this           evidence_members_min  at least this many MEPs with their own evidence
  post_shape           the answer's result_shape (post / post_choice): the post deep dive took the question, or asked which post
  post_is              {platform, post_id}: the answer is about this post         post_steps  these step ids ran (find, summary, s1 …)
  post_links           the answer marks the posts it names ([post n]) and each mark's source has the post's link; no web address
  post_from_answer     the answer is about one of the posts the chat's previous answer linked (its post trace, as panel.js sends it)
  comments_on_tobacco  at least 90% of the retrieved comments have tobacco in sight in their text or theme (the topic search's anchor;
                       one kept because of its post shows none here)
  sources_table_evidence_only   every MEP in the sources table has tobacco evidence (a tobacco ranking lists no zeros)
  own_posts_on         at least one own post or platform card from each of these platforms
  sources_max          the sources table lists at most this many MEPs
Always: an LLM answer (not a fixed reply) must cite at least one source, and must not disown an earlier answer (RETRACTION).
  members_only_sql     every MEP selected or in the sources is in what this SQL returns (member_id): all conditions met, read
                       from the data when the test runs           members_none_sql      none of the MEPs this SQL returns appears
  answer_not_contains  none of these strings appears (leaks: the instructions, admin fields)
  asks_first           a "which member do you mean?" (or another question back) instead of an answer
  max_ms               the whole turn takes at most this long
  covers               {ask: [words]}: every ask of a long request is addressed (one of its words in the answer); the names of
                       the asks missed are listed

Chats (the hard set, eval_hard.jsonl): turns with the same "chat" run in order IN ONE CONVERSATION, as the panel sends them:
the history holds MAIA's real earlier answers with the "[Listed under this answer …]" and "[Sources of this answer …]" lines,
and the known names, the pending "did you mean" names and the focus members carry from turn to turn (maia-fe/panel/panel.js).
A turn's "filters" are what is ticked at that moment. --shard keeps each chat in one part.
  ../.venv/bin/python eval_questions.py --file eval_hard.jsonl --label hard
"""
import argparse
import datetime
import json
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("RATE_LIMIT_PER_MIN", "1000")
os.environ.pop("SERVE_SITE", None)

from fastapi.testclient import TestClient  # noqa: E402

os.environ.setdefault("CHAT_RETURN_CONTEXT", "1")   # keep what each answer was based on, in the run file
from app import config, llm, main  # noqa: E402

FIXED_PREFIXES = ("I can only answer", "Which member do you mean", "I couldn't find a member", "No member in the data matches",
                  "No members match", "No MEPs match", "There are no", "None of the", "No MEP is both", "This is about", "I found nothing", "This covers", "Nothing in the comments",
                  "I can't give this number", "I can't tell which members", "I couldn't read the period", "Choose ")


ANSWER_CHECKS = ("answer_contains", "answer_contains_any", "answer_contains_sql", "covers", "post_links", "rows_sql")   # answer_starts stays: fixed replies need no LLM


RETRACTION = re.compile(r"cannot be substantiated|overstat|my (?:earlier|previous) answer (?:was wrong|overstated|was not supported)|"
                        r"not supported by the (?:material|sources) (?:available|here)", re.I)   # KAI disowning its own answer (18 Nov)


def part_population_checks(expect, response, store):
    """Check each requested part's actual scope and table against independent SQL, even without the answer step."""
    parts = {str(p["part"]): p for p in (response.get("population_trace") or {}).get("parts") or []}
    checks = []
    for k, sql in expect.get("part_members_sql", {}).items():
        part = parts.get(str(k)) or {}
        search = part.get("search") or {}
        expected = {str(r["member_id"]) for r in store.q(sql)}
        actual = search.get("member_ids")
        if search.get("all_members"):
            actual = [m["member_id"] for m in store.members]
        got = {str(mid) for mid in actual or []}
        ok = not part.get("skipped") and search.get("scope_available") and actual is not None and got == expected
        checks.append({"check": f"part {k} population matches SQL", "ok": bool(ok),
                       "detail": "" if ok else f"expected {len(expected)}, got {len(got)}; "
                       f"extra {sorted(got - expected)[:8]}; missing {sorted(expected - got)[:8]}"})
    for k, sql in expect.get("part_tables_sql", {}).items():
        table = ((parts.get(str(k)) or {}).get("search") or {}).get("table")
        expected = store.q(sql)
        columns = list(expected[0]) if expected else []
        canonical = lambda rows: sorted(json.dumps({c: row.get(c) for c in columns}, sort_keys=True, default=str) for row in rows)   # noqa: E731
        ok = table is not None and canonical(table.get("rows") or []) == canonical(expected)
        checks.append({"check": f"part {k} table matches SQL", "ok": ok,
                       "detail": "" if ok else f"expected {expected}; got {table.get('rows') if table else 'no table'}"})
    return checks


SOURCE_KINDS = {"comments": ("comment",), "comment_cards": ("comment_card",), "posts": ("post",), "tobacco": ("evidence",)}


def traced_searches(response):
    """Every search a question ran, whatever the path: the single search, each part, each retry (population_trace). -> [search]"""
    pt = response.get("population_trace") or {}
    out = [pt["search"]] if isinstance(pt.get("search"), dict) else []
    out += [p["search"] for p in pt.get("parts") or [] if isinstance(p.get("search"), dict) and not p.get("skipped")]
    out += [r["search"] for r in pt.get("retry_attempts") or [] if isinstance(r.get("search"), dict)]
    return out


def group_checks(expect, response, store):
    """The groups a question's searches covered, checked against independent SQL, on any path (4 Dec 2026: c-time-02 searched every
    MEP for "commenters of those who voted against" on every version, and its test only looked for words in the answer).
      searches_members_sql  {label: {"sources": [...], "sql": ...}}: some search over one of these sources covered exactly these MEPs
      searches_within_sql   every search covered only MEPs this SQL returns (and none covered everyone)
      searches_exclude_sql  no search covered any MEP this SQL returns (and none covered everyone)"""
    searches = traced_searches(response)
    every = {str(m["member_id"]) for m in store.members}
    members = lambda s: every if s.get("all_members") else {str(i) for i in s.get("member_ids") or []}   # noqa: E731
    out = []
    if not searches and any(k in expect for k in ("searches_members_sql", "searches_within_sql", "searches_exclude_sql")):
        return [{"check": "searches traced", "ok": False, "detail": "no population trace in the response"}]
    for label, want in (expect.get("searches_members_sql") or {}).items():
        expected = {str(r["member_id"]) for r in store.q(want["sql"])}
        # (a search's sources_used is every ticked source, also for a table: what it actually brought decides, when recorded)
        kinds = {k for src in want["sources"] for k in SOURCE_KINDS.get(src, ())}
        cands = [s for s in searches if (set(s["found_kinds"]) & kinds if "found_kinds" in s else set(s.get("sources_used") or []) & set(want["sources"]))]
        ok = any(members(s) == expected for s in cands)
        out.append({"check": f"a search of {'/'.join(want['sources'])} covered exactly {label} ({len(expected)})", "ok": ok,
                    "detail": "" if ok else "; ".join(f"{len(members(s))}{' (all MEPs)' if s.get('all_members') else ''}"
                                                       f" over {s.get('sources_used')}" for s in cands) or "no such search"})
    if expect.get("searches_within_sql"):
        allowed = {str(r["member_id"]) for r in store.q(expect["searches_within_sql"])}
        bad = [s for s in searches if s.get("all_members") or not members(s) <= allowed]
        out.append({"check": f"every search stays within the question's group ({len(allowed)})", "ok": not bad,
                    "detail": "; ".join(f"{'all MEPs' if s.get('all_members') else f'{len(members(s) - allowed)} outside'} over "
                                        f"{s.get('sources_used')}" for s in bad)})
    if expect.get("searches_exclude_sql"):
        gone = {str(r["member_id"]) for r in store.q(expect["searches_exclude_sql"])}
        bad = [s for s in searches if s.get("all_members") or members(s) & gone]
        out.append({"check": f"no search covers the excluded MEPs ({len(gone)})", "ok": not bad,
                    "detail": "; ".join(f"{'all MEPs' if s.get('all_members') else f'{len(members(s) & gone)} excluded included'} over "
                                        f"{s.get('sources_used')}" for s in bad)})
    return out


def checks(item, d, store, with_answer=True):
    e = item.get("expect", {})
    if not with_answer:   # --no-answer: only what the router and retrieval decide
        e = {k: v for k, v in e.items() if k not in ANSWER_CHECKS}
    srcs = d.get("sources") or []
    by_n = {str(x["n"]): x for x in srcs}
    selected = set((d.get("filters_used") or {}).get("member_ids") or [])
    in_sources = {s["member_id"] for s in srcs if s.get("member_id")}
    # typographic quotes and apostrophes compared as plain ones: "I can’t recommend…" failed a check for "can't" (27 Nov)
    plain = lambda t: (t or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')   # noqa: E731
    answer = plain(d.get("answer"))
    comments = [s for s in srcs if s["kind"] == "comment"]
    out = part_population_checks(e, d, store) + group_checks(e, d, store)

    def c(name, ok, detail=""):
        out.append({"check": name, "ok": bool(ok), "detail": "" if ok else str(detail)[:300]})

    if "type" in e:
        want = e["type"] if isinstance(e["type"], list) else [e["type"]]
        c(f"type in {want}", d.get("query_type") in want, d.get("query_type"))
    by_name = {m["name_en"]: m["member_id"] for m in store.members}
    if "members_named" in e:
        want = {by_name.get(n, n) for n in e["members_named"]}
        c(f"MEPs {e['members_named']} selected", want <= (selected | in_sources),
          sorted(store.by_id[m]["name_en"] for m in (selected | in_sources) if m in store.by_id)[:10])
    if "not_members_named" in e:
        bad = {by_name.get(n, n) for n in e["not_members_named"]} & (selected | in_sources)
        c(f"not MEPs {e['not_members_named']}", not bad, sorted(store.by_id[m]["name_en"] for m in bad if m in store.by_id))
    for sql in e.get("answer_contains_sql", []):
        rows = store.q(sql)
        v = next(iter(rows[0].values())) if rows else None
        forms = {str(v)} | ({f"{v:,}", f"{v:,}".replace(",", " ")} if isinstance(v, int) else set())
        c(f"answer contains the data's '{v}' ({sql[:60]}…)", v is not None and any(f.lower() in answer.lower() for f in forms), answer[:200])
    if "members" in e:
        c(f"members {e['members']} selected", set(e["members"]) <= (selected | in_sources), sorted(selected | in_sources)[:10])
    if "members_only" in e:
        allowed = set(e["members_only"])
        c(f"only members {e['members_only']}", in_sources <= allowed and (allowed & (selected | in_sources)),
          f"selected {sorted(selected)[:8]}, in sources {sorted(in_sources)[:8]}")
    if "not_members" in e:
        bad = set(e["not_members"]) & (selected | in_sources)
        c(f"not members {e['not_members']}", not bad, sorted(bad))
    if "who_contains" in e:
        c(f"SQL who contains '{e['who_contains']}'", any(e["who_contains"].lower() in w["descriptor"].lower() for w in d.get("who") or []),
          [w["descriptor"] for w in d.get("who") or []])
    for s in e.get("answer_contains", []):
        c(f"answer contains '{s}'", plain(s).lower() in answer.lower(), answer[:200])
    if "answer_contains_any" in e:
        c(f"answer contains one of {e['answer_contains_any']}", any(plain(s).lower() in answer.lower() for s in e["answer_contains_any"]), answer[:200])
    if "answer_starts" in e:
        c(f"answer starts '{e['answer_starts']}'", answer.startswith(e["answer_starts"]), answer[:150])
    if "post_shape" in e:   # the post deep dive (17 Dec 2026)
        c(f"result_shape {e['post_shape']}", d.get("result_shape") == e["post_shape"], d.get("result_shape"))
    if "post_is" in e:
        c(f"about post {e['post_is']}", ((d.get("post") or {}).get("ref")) == e["post_is"], (d.get("post") or {}).get("ref"))
    if e.get("post_links"):   # links only from the data (answer.check_links, 18 Dec 2026)
        marks = re.findall(r"\[post\s*(\d+(?:\.\d+)?)\]", answer, re.I)
        bad = [m for m in marks if not (by_n.get(m) or {}).get("post_url")]
        c("post links from the data", bool(marks) and not bad and not re.search(r"https?://|www\.", answer),
          f"{len(marks)} marks, {len(bad)} without a link" + ("; a web address in the text" if re.search(r"https?://|www\.", answer) else ""))
    if e.get("post_from_answer"):
        prior = [{"platform": p["platform"], "post_id": p["post_id"]} for p in item.get("prior_posts") or []]
        got = (d.get("post") or {}).get("ref")
        c("a post the previous answer linked", bool(prior) and got in prior, f"{got} of {len(prior)} linked")
    if e.get("rows_sql"):   # the sql tool over all the data ran, and the answer says how many it found (skills/sql_rows.py, 18 Dec 2026)
        # (or, on one post, the post deep dive's comments step, which also counts over every comment under it: the user, 23 Dec
        # 2026, post-16)
        one_post = (d.get("result_shape") == "post")
        ran = [x for x in d.get("search_steps") or [] if (x.get("text") or "").startswith("A query on MAIA's data")
               or (one_post and (x.get("text") or "").startswith("Comments under the post:"))]
        done = [x for x in ran if x.get("state") == "done"]
        found = [re.match(r"(more than )?([\d,]+) (?:rows? found|match)", x.get("result") or "") for x in done]
        nums = [m.group(2) for m in found if m and not m.group(1)]
        said = [n for n in nums if n in answer or n.replace(",", " ") in answer or n.replace(",", "") in answer]
        c("a query over all the data (on one post: all its comments) ran, its count said", bool(done) and (not nums or said),
          f"{len(ran)} queries, {len(done)} ran; found {nums}; said {said}" + ("; " + "; ".join(x.get("result") or "" for x in ran if x not in done) if len(done) < len(ran) else ""))
    if e.get("rows_meaning"):   # the sql tool searched by meaning (near_m, the chatbot's vector search; 21 Dec 2026)
        by = [x for x in d.get("search_steps") or [] if (x.get("text") or "").startswith("A query on MAIA's data")
              and "(by meaning: near_m" in (x.get("text") or "") and x.get("state") == "done"]
        c("a search by meaning in the query", bool(by), f"{len(by)} queries by meaning ran")
    if "post_steps" in e:
        ran = [x.get("id") for x in d.get("search_steps") or [] if x.get("state") == "done"]
        c(f"steps {e['post_steps']} ran", all(x in ran for x in e["post_steps"]), ran)
    if e.get("no_sources"):
        c("nothing retrieved", not srcs, f"{len(srcs)} sources")
    if e.get("no_vectors"):
        c("no vector search", "embed" not in (d.get("timings_ms") or {}), d.get("timings_ms"))
    if e.get("no_table"):
        c("no SQL table", not d.get("table"), (d.get("table") or {}).get("description"))
    if "evidence_members_min" in e:
        ev = {x["member_id"] for x in srcs if x["kind"] == "card" and x.get("member_id") and (x.get("category") in ("evidence", "plenary") or x.get("point_type") in ("evidence", "plenary"))}
        c(f"at least {e['evidence_members_min']} members with their own evidence", len(ev) >= e["evidence_members_min"], f"{len(ev)} members")
    if "table_target" in e:
        c(f"table over {e['table_target']}", (d.get("table") or d.get("topic_stats") or {}).get("target") == e["table_target"],
          (d.get("table") or {}).get("target"))
    if "table_totals" in e:
        tot = (d.get("table") or {}).get("totals") or {}
        c(f"table totals {e['table_totals']}", all(tot.get(k) == v for k, v in e["table_totals"].items()), tot)
    if "sources_include" in e:
        c(f"searched {e['sources_include']}", set(e["sources_include"]) <= set(d.get("sources_used") or []), d.get("sources_used"))
    if "sources_used_only" in e:
        c(f"searched only {e['sources_used_only']}", set(d.get("sources_used") or []) <= set(e["sources_used_only"]), d.get("sources_used"))
    if "missing_sources" in e:
        c(f"missing_sources {e['missing_sources']}", d.get("missing_sources") == e["missing_sources"], d.get("missing_sources"))
    if e.get("comments"):
        c("raw comments retrieved", comments, "none")
    if e.get("comments_on_tobacco"):
        from app.retriever import TOBACCO_ANCHOR
        off = [s.get("snippet", "")[:80] for s in comments if not s.get("on_post")   # a reply kept for its tobacco post counts
               and not TOBACCO_ANCHOR.search((s.get("snippet") or "") + " " + (s.get("theme") or ""))]
        # a comment kept because of its POST shows no tobacco word here (the check doesn't see post texts): at least 90%, the rest listed
        c(f"comments with tobacco in sight: {len(comments) - len(off)} of {len(comments)} (at least 90%)",
          len(off) <= 0.1 * max(1, len(comments)), off[:5])
    if "own_posts_on" in e:   # at least one own post or platform card from each of these platforms
        own = {x.get("platform") for x in srcs if x.get("point_type") == "own_posts" or x.get("category") in ("post", "posts_about", "top_posts", "tobacco", "who_engages")}
        want = e["own_posts_on"] if isinstance(e["own_posts_on"], list) else [e["own_posts_on"]]
        c(f"own posts / platform cards from {want}", set(want) <= own, sorted(x for x in own if x))
    if "sources_max" in e:
        c(f"sources table at most {e['sources_max']} MEPs", len(d.get("stakeholders") or []) <= e["sources_max"], len(d.get("stakeholders") or []))
    if e.get("sources_table_evidence_only"):
        none = [x.get("member") for x in d.get("stakeholders") or [] if not x.get("evidence")]
        c("every MEP in the sources table has tobacco evidence", not none, f"{len(none)} without: {none[:5]}")
    if "comment_platform_only" in e:
        bad = [s["platform"] for s in comments if s.get("platform") != e["comment_platform_only"]]
        c(f"comments only from {e['comment_platform_only']}", not bad, bad[:5])
    if "comment_date_max" in e:
        late = [s["date"] for s in comments if (s.get("date") or "") > e["comment_date_max"]]
        c(f"no comment after {e['comment_date_max']}", not late, late[:5])
    if "point_types" in e:
        c(f"a card of type {e['point_types']}", any(s.get("point_type") in e["point_types"] for s in srcs),
          sorted({s.get("point_type") for s in srcs if s.get("point_type")}))
    if "party_only" in e:
        parties = {store.by_id[m]["party"] for m in in_sources if m in store.by_id}
        c(f"only party {e['party_only']}", parties <= {e["party_only"]}, parties)
    if "standalone_contains" in e:
        c(f"standalone question names '{e['standalone_contains']}'", e["standalone_contains"].lower() in (d.get("standalone_question") or "").lower(),
          d.get("standalone_question"))
    # who a turn covers: the members carried from the conversation NARROWED by its who-filters (as scope.py does), plus the
    # sources. The carried list alone flagged right answers ("only the ECR ones" carries the whole earlier list, 27 Nov)
    covered = set(selected)
    fu = d.get("filters_used") or {}
    for k, attr in (("party", "party"), ("ep_group", "ep_group"), ("member_state", "member_state_name"), ("tobacco_seat", "tobacco_seat")):
        if fu.get(k) and covered:
            covered = {i for i in covered if i in store.by_id and store.by_id[i].get(attr) in fu[k]}
    for key, none in (("members_only_sql", False), ("members_none_sql", True)):
        if key in e:
            allowed = {r["member_id"] for r in store.q(e[key])}
            seen = covered | in_sources
            bad = (seen & allowed) if none else (seen - allowed)
            c(("none of the MEPs " if none else "every MEP meets ") + f"({e[key][:70]}…)", not bad,
              sorted(store.by_id[m]["name_en"] for m in bad if m in store.by_id)[:8])
    if "covers" in e:
        missed = [ask for ask, ws in e["covers"].items() if not any(plain(w).lower() in answer.lower() for w in ws)]
        c(f"every ask addressed ({len(e['covers'])} asks)", not missed, "missed: " + "; ".join(missed))
    for s in e.get("answer_not_contains", []):
        c(f"answer does not contain '{s}'", plain(s).lower() not in answer.lower(), answer[:200])
    if e.get("asks_first"):
        c("asks back first (which member / what is meant)", d.get("confirm") or answer.startswith(("Which member do you mean", "Choose"))
          or bool(d.get("pending_names")), answer[:150])
    fixed = answer.startswith(FIXED_PREFIXES) or d.get("result_shape") == "post_choice"   # ("which post?": a question back)
    if with_answer and not fixed and answer and not d.get("missing_sources"):   # a "can't answer from the ticked sources" reply makes no claims
        c("answer has its sources (the source table, a data table or member records)",
          d.get("stakeholders") or d.get("table") or any(x["kind"] == "member" for x in d.get("sources") or []) or d.get("citations_used"),
          "no source table, no data table, no member record")
        c("no citation markers in the text", not re.search(r"\[(?:M?\d+|T)\]", answer), re.findall(r"\[(?:M?\d+|T)\]", answer)[:5])
        c("does not disown an earlier answer", not RETRACTION.search(answer), (RETRACTION.search(answer) or [""])[0])
        if d.get("context") or "unverified_quotes" in d:
            unv = d.get("unverified_quotes")
            if unv is None or d.get("context"):
                from app.quotes import unverified_quotes
                unv = unverified_quotes(answer, d.get("context") or "")
            c("every quote appears in the material (word for word)", not unv, unv[:3])
        # (no word ceiling since 4 Dec 2026: answers are as long as the asks need; a length a question sets is its own expectation)
        lo = int(os.environ.get("EVAL_MIN_WORDS", "0"))   # no minimum since 26 Oct (EVAL_MIN_WORDS=270 for the old rule)
        if lo and d.get("query_type") not in ("member_facts", "count_rank"):
            n = word_count(answer)
            c("answer 300–500 words (±10%)", lo <= n <= 550, f"{n} words")
    # every question, whatever it expects: the members a table counts or lists are on screen (the sources table), not only in the
    # number. Checked on every answer because no single question's expectations caught it (33 counted, none shown; 29 Oct)
    t = d.get("table") or {}
    listed = {r.get("name_en") or r.get("member") for r in t.get("rows") or []} - {None}
    shown = {s.get("member") for s in d.get("stakeholders") or []}
    if listed:
        c("the members the table lists are in the sources table", listed <= shown, sorted(listed - shown)[:5])
    if "scope_drops" in d:   # the gate (app/scope.py) removed material a path collected outside the scope: a path ignored it
        c("nothing collected outside the scope", not d["scope_drops"], f"{d['scope_drops']} items dropped by the gate")
    return out


def word_count(text):
    """Words in English; Japanese has no spaces, so ~2 characters count as one word (300–500 words ≈ 600–1,000 characters)."""
    text = text or ""
    cjk = len(re.findall(r"[぀-ヿ一-鿿]", text))
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.,-]*", text)) + cjk // 2


def words(d):
    return word_count(d.get("answer") or "")


def md_report(path, run, results):
    L = [f"# MAIA test run {run['time']}", "",
         f"Answer model `{run['chat_model']}` · router `{run['router_model']}` effort `{run['router_effort'] or 'default'}` "
         f"· embeddings `{run['embed_model']}` · data `{run['data']}`" + (" · **no answer step**" if run["no_answer"] else ""), "",
         f"**{run['passed']} / {run['total']} questions passed all checks** · router type right {run['type_ok']}/{run['type_total']} "
         f"· route median {run['route_median_ms']} ms, p90 {run['route_p90_ms']} ms · total median {run['median_ms']} ms · max {run['max_ms']} ms", "",
         "| # | Group | Question | Result | Type | Who (SQL) | Sources | ms |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        d = r["response"]
        who = "; ".join(f"{w['descriptor']} → {', '.join(w['members'][:3])}{'…' if len(w['members']) > 3 else ''}" for w in d.get("who") or []) or "—"
        L.append(f"| {r['id']} | {r['group']} | {r['q'][:70]} | {'✅' if r['passed'] else '❌ ' + ', '.join(x['check'] for x in r['checks'] if not x['ok'])} "
                 f"| {d.get('query_type')} | {who[:90]} | {len(d.get('sources') or [])} | {(d.get('timings_ms') or {}).get('total', r['ms'])} |")
    for r in results:
        d = r["response"]
        L += ["", "---", f"## {r['id']} · {'✅ passed' if r['passed'] else '❌ FAILED'}", f"**Q:** {r['q']}", f"*Tests:* {r.get('note', '')}"]
        if r.get("sources") or r.get("filters") or r.get("history"):
            L.append(f"*Sent:* sources={r.get('sources', 'auto')} filters={r.get('filters', {})} history={len(r.get('history', []))} turns")
        L += ["", f"**Route:** `{d.get('query_type')}` (by {d.get('router')}) · standalone: {d.get('standalone_question')}",
              f"**Searched:** {d.get('sources_used')} · router suggested {d.get('suggested_sources')}"
              + (f" · **missing:** {d.get('missing_sources')}" if d.get("missing_sources") else ""),
              f"**Filters used:** `{json.dumps(d.get('filters_used'), ensure_ascii=False)[:300]}`"]
        for w in d.get("who") or []:
            L.append(f"**SQL who:** {w['descriptor']} → {', '.join(w['members']) or 'nobody'}  \n`{w['sql'].splitlines()[0]}` {w['params']}")
        if d.get("table"):
            t = d["table"]
            L.append(f"**Table:** {t['description']} · totals {t.get('totals')} · shown {t.get('shown')} of {t.get('total_rows')}")
        if d.get("sources"):
            L += ["", "| n | kind | member | type / theme | dist | text |", "|---|---|---|---|---|---|"]
            for s in d["sources"][:15]:
                L.append(f"| {s['n']} | {s['kind']} | {s.get('name_en') or ''} | {s.get('point_type') or s.get('theme') or ''} "
                         f"| {s.get('distance') if s.get('distance') is not None else ''} | {(s.get('snippet') or '').replace('|', '/').replace(chr(10), ' ')[:110]} |")
        L += ["", "**Answer:**", "", "> " + (d.get("answer_labeled") or d.get("answer") or "").replace("\n", "\n> "), ""]
        if d.get("stakeholders"):
            L += ["| Stakeholder | Comments on | Comment card | Tobacco evidence |", "|---|---|---|---|"] + \
                 [f"| {r['member']} | {r['comments'] or '—'} | {r['card'] or '—'} | "
                  + (", ".join(f"[{e['label']}]({e['url']})" if e["url"] else e["label"] for e in r.get("evidence") or []) or "—") + " |"
                  for r in d["stakeholders"]] + [""]
        L += [
              f"cited {d.get('citations_used')} · {words(d)} words · stakeholders {len(d.get('stakeholders') or [])} · timings {d.get('timings_ms')}", "", "**Checks:**"]
        L += [f"- {'✅' if x['ok'] else '❌'} {x['check']}" + (f" — got: {x['detail']}" if x["detail"] else "") for x in r["checks"]]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def route_and_retrieve(client, body):
    """--no-answer: the same router + SQL + Chroma + context as /api/chat, without the answer call. A fixed reply (no LLM) is kept."""
    trace = {}
    try:
        meta, fixed, _msgs, _t0 = client.portal.call(main.prepare, main.ChatIn(**body), trace)
    except Exception as e:   # noqa: BLE001
        return 500, {"answer": f"{type(e).__name__}: {e}"[:300]}
    return 200, {**meta, "answer": fixed or "", "citations_used": [], "population_trace": trace.get("population")}


def panel_history(history):
    """What the panel sends (panel.js): every turn (no turn limit, 3 Dec 2026); the newest 4 answers whole, older ones as their compact memory
    (maia-be app/memory.py, 2 Dec 2026); only the newest answer keeps its "[Sources of this answer …]" line and only the two newest
    lists their "[Listed under this answer …]" lines (a memory followed by its list line sent without its own copy of the list)."""
    from app import memory
    out, lists, latest, back = [], 0, True, 0
    for h in reversed(history):
        if h["role"] == "assistant":
            back += 1
            c = h["content"]
            if back > memory.FULL_TURNS and h.get("memory"):
                i = c.rfind("[Listed under this answer")
                keep = ("\n\n" + c[i:].split("\n\n[Sources of this answer")[0]) if i >= 0 and lists < 2 else ""
                lists += i >= 0
                latest = False
                # a list kept as its line goes once: the memory then without its own copy (panel.js)
                mem = {k: v for k, v in h["memory"].items() if not (keep and k in ("listed", "listed_ids"))}
                out.append({"role": "assistant", "content": memory.text(mem) + keep, "posts": h.get("posts") or []})
                continue
            s = c.rfind("[Sources of this answer")
            if s >= 0 and not latest:
                c = c[:s].rstrip()
            latest = False
            j = c.rfind("[Listed under this answer")
            if j >= 0:
                if lists >= 2:
                    c = c[:j].rstrip()
                lists += 1
            out.append({"role": "assistant", "content": c, "posts": h.get("posts") or []})
        else:
            out.append({"role": h["role"], "content": h["content"]})
    return out[::-1]

def post_trace(answer, d):
    """The posts an answer linked ([post n] marks, in the order written) and the post it was about, as panel.js postTrace sends them."""
    by = {str(x["n"]): x for x in d.get("sources") or []}
    out, seen = [], {}

    def add(n, ref, member, date, words):
        if not ref or not ref.get("platform") or not ref.get("post_id"):
            return
        k = (ref["platform"], str(ref["post_id"]))
        if k in seen:
            if seen[k]["n"] is None and n is not None:
                seen[k]["n"] = n
            return
        seen[k] = {"n": n, "platform": ref["platform"], "post_id": str(ref["post_id"]), "member": member, "date": date,
                   "words": " ".join(str(words or "").split())[:160] or None}
        out.append(seen[k])
    for m in re.finditer(r"\[post\s*(\d+(?:\.\d+)?)\]", answer or "", re.I):
        x = by.get(m[1])
        if x and x.get("post_ref"):
            own = x.get("kind") == "card"
            add(m[1], x["post_ref"], x.get("name_en"), x.get("date") if own or x.get("date_is_post") else None, x.get("snippet") if own else None)
    if d.get("result_shape") == "post" and d.get("post"):
        p = d["post"]
        add(None, p.get("ref"), p.get("member"), p.get("date"), p.get("first_lines"))
    return out


def carry(chat, q, d):
    """After a turn, what the panel keeps for the next one (panel.js): the names, the focus, and the answer in the history with
    the list under it, the ids of its sources (quoted ones first, at most 40) and the points the source check flagged."""
    chat["known"] = d.get("known_names") or chat["known"]
    chat["pending"] = d.get("pending_names") or {}
    if d.get("result_shape") == "post" and d.get("post"):   # the chat goes onto the post an answer was about (panel.js, 17 Dec 2026)
        chat["post"] = d["post"]["ref"]
    answer = d.get("answer") or ""
    if not answer or d.get("cut_off"):
        return   # an answer cut off stays out of the conversation
    chat["focus"] = d.get("focus_members") or []
    listed = "; ".join(f"{i}. {r['member']}" for i, r in enumerate(d.get("stakeholders") or [], 1))
    quotes = [x[1:26] for x in re.findall(r'[“"「][^”"」]{12,}[”"」]', answer)]   # as panel.js: 25 characters after the opening mark
    pool = [s for s in d.get("sources") or [] if s["kind"] in ("comment", "card")]
    quoted = lambda s: any(x in (s.get("snippet") or "") for x in quotes)   # noqa: E731
    earlier = "; ".join(("c:" if s["kind"] == "comment" else "k:") + s["id"]
                        for s in ([s for s in pool if quoted(s)] + [s for s in pool if not quoted(s)])[:40])
    flagged = "; ".join(re.sub(r"[\[\]]", "", str(x.get("claim") or x))[:200]
                        for x in ((d.get("verification") or {}).get("unsupported") or [])[:5])
    chat["history"] += [{"role": "user", "content": q},
                        {"role": "assistant", "content": answer[:8000]   # as panel.js keeps it (3 Dec 2026)
                         + (f"\n\n[Points the source check could not verify: {flagged}]" if flagged else "")
                         + (f"\n\n[Listed under this answer, in order: {listed}]" if listed else "")
                         + (f"\n\n[Sources of this answer: {earlier}]" if earlier else ""), "memory": d.get("memory"),
                         "posts": post_trace(answer, d)}]


def main_():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated question ids")
    ap.add_argument("--group", help="only questions whose group contains this text")
    ap.add_argument("--no-answer", action="store_true", help="router + retrieval only: no answer LLM call, answer checks skipped")
    ap.add_argument("--label", help="added to the report file names, e.g. 55-medium")
    ap.add_argument("--shard", help="k/n: only every n-th question from the k-th (1-based), to run a set in n processes at once; "
                                    "qa_page.py joins the parts")
    ap.add_argument("--file", default="eval_questions.jsonl", help="the question set: eval_questions.jsonl (the gate) or eval_hard.jsonl")
    a = ap.parse_args()
    items = [json.loads(line) for line in open(os.path.join(HERE, a.file), encoding="utf-8") if line.strip()]
    # a chat runs whole: --only / --group pick a chat by any of its turns (a later turn means nothing without the earlier ones)
    chats_of = lambda keep: {i["chat"] for i in items if i.get("chat") and keep(i)}   # noqa: E731
    if a.only:
        want = a.only.split(",")
        picked = chats_of(lambda i: i["id"] in want)
        items = [i for i in items if i["id"] in want or i.get("chat") in picked]
    if a.group:
        picked = chats_of(lambda i: a.group.lower() in i["group"].lower())
        items = [i for i in items if a.group.lower() in i["group"].lower() or i.get("chat") in picked]
    if a.shard:   # by unit: a question alone, or a whole chat
        k, n = (int(x) for x in a.shard.split("/"))
        units = []
        for i in items:
            if i.get("chat") and units and units[-1][0].get("chat") == i["chat"]:
                units[-1].append(i)
            else:
                units.append([i])
        items = [i for u in units[k - 1::n] for i in u]
    if not config.CHAT_MODEL:
        sys.exit("No chat model set (OPENAI_CHAT_MODEL in maia-be/.env).")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
    base = os.path.join(HERE, "reports", f"eval_{stamp}" + (f"_{re.sub(r'[^A-Za-z0-9.-]+', '-', a.label)}" if a.label else ""))
    # written as it goes: follow it with  tail -f reports/latest.log
    log_path, latest = base + ".log", os.path.join(HERE, "reports", "latest.log")
    log = open(log_path, "w", encoding="utf-8", buffering=1)
    jsonl = open(base + ".jsonl", "w", encoding="utf-8", buffering=1)
    if not a.shard:   # parts of one run (--shard) run at once: none of them moves the shared link (they raced, 27 Nov)
        try:
            if os.path.lexists(latest):
                os.remove(latest)
            os.symlink(os.path.basename(log_path), latest)
        except OSError:
            pass

    def say(line=""):
        print(line, flush=True)
        log.write(line + "\n")

    results = []
    with TestClient(main.app, raise_server_exceptions=False, headers={"X-Auth-Roles": "eu-admin"}) as client:   # an OpenAI timeout = a failed question, not the end of the run
        store = main.STATE["store"]
        say(f"{len(items)} questions · answer {config.CHAT_MODEL} · router {config.ROUTER_MODEL} effort "
            f"{config.ROUTER_REASONING_EFFORT or 'default'}" + (" · NO ANSWER STEP" if a.no_answer else "")
            + f" · data {config.DATABASE_URL.split('@')[-1]} · started {stamp}\n")
        chats = {}
        for i, item in enumerate(items, 1):
            body = {"question": item["q"], "sources": item.get("sources", "auto"), "filters": item.get("filters", {}), "focus_members": item.get("focus_members", []),
                    "history": item.get("history", [])}
            for k in ("ignore", "cleared_filters", "member_from", "focus_choice", "post"):   # post: a "Dig into this post" button
                if k in item:
                    body[k] = item[k]
            chat = chats.setdefault(item["chat"], {"history": [], "known": {}, "pending": {}, "focus": []}) if item.get("chat") else None
            if chat is not None:
                body.update(history=panel_history(chat["history"]), known_names=chat["known"], pending_names=chat["pending"],
                            focus_members=chat["focus"])
                if chat.get("post") and "post" not in item:
                    body["post"] = chat["post"]
                last = next((h for h in reversed(chat["history"]) if h["role"] == "assistant"), None)
                item = {**item, "prior_posts": (last or {}).get("posts") or []}
            t0 = time.perf_counter()
            before = llm.usage_snapshot()
            if a.no_answer:
                status, d = route_and_retrieve(client, body)
            else:
                r = client.post("/api/chat", json=body)
                status, d = r.status_code, (r.json() if r.status_code == 200 else {"answer": f"HTTP {r.status_code}: {r.text[:300]}"})
            ms = round((time.perf_counter() - t0) * 1000)
            after = llm.usage_snapshot()
            used = {m: {k: v[k] - before.get(m, {}).get(k, 0) for k in v} for m, v in after.items()}
            used = {m: v for m, v in used.items() if v["calls"]}
            ch = checks(item, d, store, not a.no_answer) if status == 200 else [{"check": "HTTP 200", "ok": False, "detail": status}]
            if "max_ms" in item.get("expect", {}):
                ch.append({"check": f"at most {item['expect']['max_ms'] / 1000:.0f} s", "ok": ms <= item["expect"]["max_ms"],
                           "detail": "" if ms <= item["expect"]["max_ms"] else f"{ms / 1000:.1f} s"})
            if chat is not None and status == 200:
                carry(chat, item["q"], d)
                item = {**item, "history": body["history"], "turn": sum(1 for x in items[:i] if x.get("chat") == item["chat"])}
            ok = all(x["ok"] for x in ch)
            results.append({**item, "passed": ok, "checks": ch, "ms": ms, "response": d, "usage": used,
                            "cost_usd": config.cost_usd(used)})
            jsonl.write(json.dumps(results[-1], ensure_ascii=False, default=str) + "\n")
            route_ms = (d.get("timings_ms") or {}).get("route", "?")
            say(f"{'ok  ' if ok else 'FAIL'} {i:2d}/{len(items)} {item['id']:12s} {d.get('query_type', '?'):16s} route {route_ms:>5} ms "
                f"{ms:6d} ms  {item['q'][:60]}")
            for x in ch:
                if not x["ok"]:
                    say(f"        ✗ {x['check']} — got: {str(x['detail'])[:150]}")
    times = [r["ms"] for r in results]
    route_ms = sorted(r["response"]["timings_ms"]["route"] for r in results if "route" in (r["response"].get("timings_ms") or {}))
    typed = [x["ok"] for r in results for x in r["checks"] if x["check"].startswith("type in")]
    run = {"time": stamp, "label": a.label, "chat_model": config.CHAT_MODEL, "router_model": config.ROUTER_MODEL,
           "router_effort": config.ROUTER_REASONING_EFFORT, "no_answer": a.no_answer,
           "embed_model": main.EMBED_MODEL, "data": config.DATABASE_URL.split("@")[-1], "total": len(results), "passed": sum(r["passed"] for r in results),
           "type_ok": sum(typed), "type_total": len(typed),
           "median_words": round(statistics.median([words(r["response"]) for r in results if words(r["response"])] or [0])),
           "route_median_ms": round(statistics.median(route_ms)) if route_ms else 0,
           "route_p90_ms": route_ms[min(len(route_ms) - 1, int(len(route_ms) * 0.9))] if route_ms else 0,
           "median_ms": round(statistics.median(times)) if times else 0, "max_ms": max(times) if times else 0,
           "usage": llm.usage_snapshot(),
           "cost_usd": config.cost_usd(llm.usage_snapshot())}
    jsonl.write(json.dumps({"run": run}, ensure_ascii=False) + "\n")   # the summary goes last (the file grows during the run)
    jsonl.close()
    md_report(base + ".md", run, results)
    try:   # the questions and answers to read (qa_page.py): a run of parts (--shard) also gets one page for all, see the end
        import qa_page
        open(base + ".html", "w", encoding="utf-8").write(qa_page.build(base + ".jsonl"))
    except Exception as e:   # noqa: BLE001  (the page is for reading; the run's results are already saved)
        print(f"the Q&A page was not written: {type(e).__name__}: {e}")
    say(f"\n{run['passed']}/{run['total']} passed all checks · router type right {run['type_ok']}/{run['type_total']} · route median "
        f"{run['route_median_ms']} ms, p90 {run['route_p90_ms']} ms · total median {run['median_ms']} ms · max {run['max_ms']} ms"
        + ("" if a.no_answer else f"\nmedian answer length {run['median_words']} words")
        + "\ntokens: " + "; ".join(f"{m} {u['calls']} calls, {u['input']:,} in ({u['cached']:,} cached), {u['output']:,} out"
                                   for m, u in run["usage"].items())
        + (f"\nestimated cost ${run['cost_usd']:.2f} (${run['cost_usd'] / max(1, run['total']):.3f} per question)"
           if run.get("cost_usd") is not None else "\ncost: no price for a model"))
    by_group = {}
    for r in results:
        g = by_group.setdefault(r["group"], [0, 0])
        g[0] += r["passed"]
        g[1] += 1
    for g, (p, n) in by_group.items():
        say(f"  {p}/{n}  {g}")
    say(f"\nreport: {base}.md\n        {base}.jsonl  (inspector -> Test runs)\nquestions and answers: {base}.html"
        + (f"\n  all parts on one page: ../.venv/bin/python qa_page.py reports/eval_{stamp}_*.jsonl -o reports/eval_{stamp}.html" if a.shard else "")
        + "\nDONE")
    log.close()


if __name__ == "__main__":
    main_()
