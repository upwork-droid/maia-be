"""MAIA inspector: what one question retrieves and exactly what the answer model reads. Local only (Streamlit).

  cd maia-be && ../.venv/bin/streamlit run inspector.py          # maia-db from MAIA_DATABASE_URL (shell or maia-be/.env)

Slim port of KAI's inspector.py (26 Nov 2026): its Browse records and SQL tabs are pgAdmin + maia-db's `inspect` views here.
Tabs:
  Ask & retrieve   a question through the backend's own pipeline (app.main.prepare: router -> scope -> retriever -> gate ->
                   context), so it shows what the panel gets: route, scope, every item with its distance and how it was found, gate
                   drops, the exact messages the answer model reads; then, on request, the answer and the source check.
                   "Manual reading" replaces only the router's AI call (router.llm_route): the router's own code still runs on it.
  Test runs        the runs of eval_questions.py, question by question: checks, how it was read, sources with distances, the
                   table, the answer and the exact context the answer model read
  Vector search    a raw search on one collection with your own `where` (Chroma syntax, as the retriever writes it); for comments
                   also the exact search over every row, to see what the binary index missed (recall).
Read-only (maia_read). Costs: the router is one AI call (~1 cent); every search embeds its text (< $0.0001); the answer + check
a few cents. Each action shows what it used.
"""
import asyncio
import json
import os
import sys

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from app import answer, config, llm, main, prompts, quotes, router, verify  # noqa: E402
from app.router import POINT_TYPES, QUERY_TYPES, TOBACCO_SIDES, empty_route  # noqa: E402
from app.scope import card_where, comment_where  # noqa: E402
from app.shared import CARD_STANCES, COMMENTS, EMBED_DIMS, EMBED_MODEL, PLATFORM_NAMES, SOURCES  # noqa: E402
from app.store import Store  # noqa: E402

st.set_page_config(page_title="MAIA inspector", layout="wide")


@st.cache_resource(show_spinner="Opening maia-db…")
def get_store():
    return Store()


@st.cache_data(ttl=600, show_spinner="Counting rows and vectors (a full pass over the comments)…")
def chunk_counts():
    try:
        return get_store().q("SELECT source_table, chunks, with_vector FROM inspect.chunk_counts")
    except Exception:   # noqa: BLE001 - the inspect views are optional here
        return [{"source_table": n, "chunks": c, "with_vector": None} for n, c in get_store().counts().items()]


def run(coro):
    return asyncio.run(coro)


def spent(before):
    """Tokens and cost of the AI calls since `before` (llm.usage_snapshot())."""
    now, d = llm.usage_snapshot(), {}
    for m, u in now.items():
        b = before.get(m, {})
        d[m] = {k: u[k] - b.get(k, 0) for k in u}
    d = {m: u for m, u in d.items() if u["calls"]}
    if not d:
        return "no AI calls"
    cost = config.cost_usd(d)
    return " · ".join(f"{m}: {u['calls']} call(s), {u['input']:,} in / {u['output']:,} out" for m, u in d.items()) + \
        (f" · ${cost:.4f}" if cost is not None else "")


try:
    store = get_store()
except Exception as e:   # noqa: BLE001
    st.error(f"Could not open maia-db ({e}). Start it (maia-db: bash local_db.sh start) and set MAIA_DATABASE_URL.")
    st.stop()
main.STATE["store"] = store
main.STATE["people_index"] = {m["member_id"]: m["people_index"] for m in store.members}
MEMBER_LABEL = {m["member_id"]: f"{m['name_en']} · {m['member_state_name']} · {m['ep_group'] or '?'}" for m in store.members}
PLATFORMS = list(PLATFORM_NAMES.values())

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Data")
    st.write(f"**Database:** `{config.DATABASE_URL.split('@')[-1]}`")
    env_file = os.path.join(HERE, ".env")
    key_from = "maia-be/.env" if os.path.exists(env_file) and "OPENAI_API_KEY" in open(env_file, encoding="utf-8").read() else "the shell"
    st.write(f"**OpenAI key from:** {key_from}")
    st.write(f"**Router:** `{config.ROUTER_MODEL or '(not set)'}` · **Answer:** `{config.CHAT_MODEL or '(not set)'}` · "
             f"**Check:** `{config.VERIFY_MODEL or '(not set)'}`")
    st.write(f"**Embeddings:** `{EMBED_MODEL}` ({EMBED_DIMS})")
    counts = chunk_counts()
    for r in counts:
        v = r["with_vector"]
        st.write(f"**{r['source_table']}:** {r['chunks']:,}" + ("" if v is None else f" · {v:,} with a vector"))
    if any(r["with_vector"] == 0 for r in counts):
        st.warning("Some tables have no vectors yet: searches by meaning find nothing there until `maia_ingest.vectors apply`.")
    if st.button("Reload data"):
        st.cache_resource.clear()
        st.rerun()


def dist(p):
    d = p.get("distance")
    return round(d, 4) if isinstance(d, (int, float)) else None


def item_rows(items):
    rows = []
    for rank, p in enumerate(items, 1):
        md = p.get("md") or {}
        rows.append({"rank": rank, "distance": dist(p), "via": p.get("via"), "kind": p.get("kind"), "source": md.get("source"),
                     "member": md.get("name_en"), "type / theme": md.get("point_type") or md.get("theme"),
                     "stance / side": md.get("sentiment") or md.get("tobacco_side"), "platform": md.get("platform"),
                     "date": md.get("date") or md.get("comment_date"), "text": (p.get("text") or "")[:300], "id": p.get("id")})
    return pd.DataFrame(rows)


def show_items(items, title):
    st.subheader(f"{title} ({len(items)})")
    if not items:
        st.caption("none")
        return
    st.dataframe(item_rows(items), hide_index=True, width="stretch")
    with st.expander("Full text + all metadata of each"):
        for rank, p in enumerate(items, 1):
            st.markdown(f"**{rank}. `{p.get('id')}`** · " + (f"distance {dist(p):.4f}" if dist(p) is not None else "fetched directly, no distance")
                        + (f" · via {p['via']}" if p.get("via") else ""))
            st.text(p.get("text") or "")
            st.json(p.get("md") or {}, expanded=False)


def show_stakeholders(rows):
    if rows:
        st.write("**Where this comes from** (the table under the answer)")
        st.dataframe(pd.DataFrame([{"MEP": r["member"], "Comments on": r.get("comments") or "—", "Comment card": r.get("card") or "—",
                                    "Tobacco evidence": ", ".join(e["label"] for e in r.get("evidence") or []) or "—"} for r in rows]),
                     hide_index=True, width="stretch")


def where_block(title, where, col, searched=True):
    st.write(f"**{title}:**")
    if not searched or where is None:
        st.caption("not searched" if not searched else "no condition: every row")
        return
    sql, params = store.cols[col].where_sql(where)
    st.code(json.dumps(where, ensure_ascii=False, indent=1) + f"\n\n-- as SQL on api.{store.cols[col].view}:\n{sql}\n-- params: {params}",
            language="sql")


t_ask, t_vec, t_runs = st.tabs(["Ask & retrieve", "Vector search", "Test runs"])

# ---------------------------------------------------------------- Ask & retrieve
with t_ask:
    q = st.text_input("Question", "What do commenters criticise MEPs for about tobacco taxes?")
    c1, c2 = st.columns([1, 2])
    with c1:
        mode = st.radio("Reading of the question", ["AI router (one call, ~1 cent)", "Manual (no router call)"])
        auto = st.checkbox("Search in: All sources (default)", value=True)
        ticked = st.multiselect("Search in (when not All sources)", list(SOURCES), default=["comment_cards", "comments"], disabled=auto)
    with c2:
        st.caption("Filters as the panel sends them (they win over the router's). Empty = none.")
        f1, f2, f3 = st.columns(3)
        u = {
            "member_id": f1.multiselect("Member", list(MEMBER_LABEL), format_func=MEMBER_LABEL.get),
            "ep_group": f1.multiselect("Political group", store.enums["ep_group"]),
            "member_state": f1.multiselect("Member state", store.enums["member_state"]),
            "party": f2.multiselect("National party", store.enums["party"]),
            "platform": f2.multiselect("Platform", PLATFORMS),
            "sentiment": f2.multiselect("Stance (comment cards)", CARD_STANCES),
            "tobacco_side": f3.multiselect("Tobacco side", TOBACCO_SIDES),
            "strength": f3.multiselect("Strength", ["strong", "some"]),
        }
        searched = f3.selectbox("Searched for tobacco ties", ["any", "only searched", "only not searched"])
        d1, d2 = f3.columns(2)
        u["date_from"] = d1.text_input("From (YYYY-MM-DD)") or None
        u["date_to"] = d2.text_input("To") or None
        u["tobacco_searched"] = {"any": None, "only searched": True, "only not searched": False}[searched]
    manual = {}
    if mode.startswith("Manual"):
        st.caption("What the router's AI call would return; the router's code still runs on it (names, who, limits, …).")
        m1, m2, m3 = st.columns(3)
        manual["query_type"] = m1.selectbox("query_type", QUERY_TYPES, index=QUERY_TYPES.index("public_opinion"))
        manual["member_names"] = [x.strip() for x in m2.text_input("member names (comma separated)").split(",") if x.strip()]
        manual["point_type"] = m3.multiselect("point_type", POINT_TYPES)
        manual["topic_keywords"] = [x.strip() for x in m2.text_input("topic keywords (comma separated)").split(",") if x.strip()]
        manual["about_tobacco"] = m3.checkbox("about tobacco")
        if manual["query_type"] == "count_rank":
            s1, s2, s3 = st.columns(3)
            manual["sql_mode"] = "table"
            from app.retriever import TARGETS
            manual["table"] = {"target": s1.selectbox("table target", list(TARGETS)), "metric": s2.selectbox("metric", ["count", "list", "sum"]),
                               "group_by": s3.selectbox("group by", [None] + router.GROUP_BY), "order_by": None, "desc": True, "limit": 20}

    if st.button("Retrieve", type="primary") and q.strip():
        body = main.ChatIn(question=q.strip(), sources="auto" if auto else ticked,
                           filters=main.Filters(**{k: v for k, v in u.items() if v not in (None, [])}))
        trace, before = {}, llm.usage_snapshot()
        real_llm_route = router.llm_route
        if manual:
            async def manual_llm_route(question, *_a, **_k):
                return {**empty_route(question), **manual, "by": "manual"}
            router.llm_route = manual_llm_route
        try:
            meta, fixed, msgs, _ = run(main.prepare(body, trace))
        except Exception as e:   # noqa: BLE001
            st.error(f"{type(e).__name__}: {getattr(e, 'detail', e)}")
            st.stop()
        finally:
            router.llm_route = real_llm_route
        st.session_state["last"] = {"q": q.strip(), "meta": meta, "fixed": fixed, "msgs": msgs, "spent": spent(before), **trace}
        st.session_state.pop("answer", None)

    if "last" in st.session_state:
        L = st.session_state["last"]
        rt, res, meta = L["route"], L["res"], L["meta"]
        if isinstance(res, dict) and "parts" in res:   # a long question searched in parts (app/parts.py): one part at a time below
            st.info(f"Asked in {len(res['parts'])} parts, each routed and searched on its own (app/parts.py); the answer reads all of "
                    "them, one PART block each. Choose a part to see how it was read and what it found.")
            st.dataframe(pd.DataFrame([{"part": i + 1, "question": p["question"], "builds on the earlier parts": p.get("uses_previous"),
                                        "ms": (meta["timings_ms"].get("parts") or [{}] * len(res["parts"]))[i].get("ms"),
                                        "not searched": res["parts"][i] is None} for i, p in enumerate(rt["parts"])]), hide_index=True, width="stretch")
            labels = [f"{i + 1}. {p['question'][:90]}" for i, p in enumerate(rt["parts"])]   # made now: rt is the chosen part's below
            k = st.radio("Part", list(range(len(res["parts"]))), format_func=lambda i: labels[i])
            if res["parts"][k] is None:
                st.warning("This part wasn't searched: the time for the question ran out (parts.START_BY_S).")
                st.stop()
            rt, res = rt["routes"][k], res["parts"][k]
        scope = res.get("scope_obj")
        st.caption(f"Used: {L['spent']} · timings (ms): {meta['timings_ms']}")
        a, b = st.columns(2)
        with a:
            st.subheader("1. How the question was read")
            st.write(f"**query_type:** `{res['query_type']}` (router said `{rt.get('query_type')}`, by {rt.get('by')})  \n"
                     f"**standalone:** {rt.get('standalone_question')}")
            if (res.get("scope") or {}).get("understood"):
                st.write(f"**Understood as (panel):** {res['scope']['understood']}")
            for w in rt.get("who") or []:
                st.write(f"**who:** {w['descriptor']} → {', '.join(w['members']) or 'nobody'}")
                st.code(w["sql"] + "\n-- params: " + str(w["params"]), language="sql")
            for k in ("ambiguous", "confirm", "limits"):
                if rt.get(k):
                    st.write(f"**{k}:** {rt[k]}")
            with st.expander("The whole route"):
                st.json({k: v for k, v in rt.items() if v not in (None, [], {}, "")})
        with b:
            st.subheader("2. Scope and sources")
            st.write(f"**searched:** {res['sources_used']} · **router suggested:** {res['suggested_sources']}"
                     + (f" · **missing:** {res['missing_sources']}" if res["missing_sources"] else "")
                     + (f" · **narrowed away:** {res['sources_narrowed']}" if res.get("sources_narrowed") else ""))
            st.json({k: v for k, v in res["filters_used"].items() if v not in (None, [], "")}, expanded=False)
            ids = scope.ids if scope else None
            st.write("**MEPs in scope:** " + ("everyone (no who-filter)" if ids is None else f"{len(ids)}"))
            if scope:
                branches = [b for s, b in (("tobacco", "public_record"), ("comment_cards", "commenters")) if s in res["sources_used"]]
                where_block("Cards `where`", card_where(scope.f, ids, branches) if branches else None, "cards", bool(branches))
                on = "comments" in res["sources_used"]
                where_block("Comments `where`", comment_where(scope.f, ids) if on else None, COMMENTS, on)
        if res.get("scope_drops"):
            st.error(f"The gate removed {len(res['scope_drops'])} item(s) collected outside the scope (a path ignores a filter: a bug):")
            st.dataframe(pd.DataFrame(res["scope_drops"]), hide_index=True, width="stretch")

        st.subheader("3. Retrieved")
        show_items(res["passages"], "Cards, evidence and own posts")
        show_items(res["comments"], "Comments")
        if res.get("themes"):
            with st.expander(f"Themes attached ({len(res['themes'])})"):
                st.dataframe(pd.DataFrame(res["themes"].values()), hide_index=True, width="stretch")
        if res.get("members"):
            with st.expander(f"Member records ({len(res['members'])})"):
                for m in res["members"]:
                    st.text(m["text"])
        if res.get("table"):
            t = res["table"]
            st.write(f"**Table:** {t.get('description')} · totals {t.get('totals')}")
            st.dataframe(pd.DataFrame(t.get("rows") or []), hide_index=True)
            if t.get("sql"):
                st.code(t["sql"], language="sql")
        for k, title in (("country_facts", "Country background [C]"), ("notes", "Checked notes (edge cases)")):
            if res.get(k):
                with st.expander(f"{title} ({len(res[k])})"):
                    st.write(res[k])
        show_stakeholders(meta.get("stakeholders"))

        st.subheader("4. Exactly what the answer model reads")
        if L["fixed"]:
            st.info(f"Fixed reply, no answer model call: {L['fixed']}")
        else:
            for m in L["msgs"]:
                with st.expander(f"{m['role']} · {len(m['content']):,} characters", expanded=m["role"] != "system"):
                    st.text(m["content"])

            st.subheader("5. Answer")
            do_verify = st.checkbox("Then the source check (as the panel: one more AI call)", value=config.VERIFY)
            if st.button("Write the answer (a few cents)"):
                before, info = llm.usage_snapshot(), {}

                async def write():
                    text = "".join([d async for d in answer.stream(store, L["msgs"], info)])
                    cut = answer.cut_reason(info, text)
                    text, used = answer.check_citations(text, meta["sources"])
                    checked = None
                    if do_verify:
                        text, checked = await verify.check_and_repair(text, L["msgs"])
                    return text, used, cut, checked
                text, used, cut, checked = run(write())
                st.session_state["answer"] = {"text": text, "used": used, "cut": cut, "checked": checked, "spent": spent(before),
                                              "unverified": quotes.unverified_quotes(text, verify.source_material(L["msgs"]))}
            if "answer" in st.session_state:
                A = st.session_state["answer"]
                st.caption(f"Used: {A['spent']} · cited: {A['used']}")
                if A["cut"]:
                    st.warning(A["cut"])
                st.markdown(prompts.label_citations(A["text"], meta["sources"]))
                if A["unverified"]:
                    st.warning(f"Quotes not found word for word in the material: {A['unverified']}")
                if A["checked"]:
                    with st.expander("Source check", expanded=bool(A["checked"].get("unsupported"))):
                        st.json(A["checked"])

# ---------------------------------------------------------------- Vector search
with t_vec:
    st.caption("Raw similarity search: the text is embedded with the index's model; no router, no diversity rules, no gate.")
    v1, v2, v3 = st.columns([3, 1, 1])
    vq = v1.text_input("Text to search for", "excise duty on heated tobacco")
    vcol = v2.selectbox("Collection", list(store.cols))
    vn = int(v3.number_input("Top N", 1, 200, 20))
    vwhere = st.text_area("where (JSON, Chroma syntax as the retriever writes it; empty = none). E.g. "
                          '{"$and": [{"member_id": {"$in": ["197475"]}}, {"platform": "LinkedIn"}]}', "", height=80)
    exact = vcol == COMMENTS and st.checkbox("Also search every comment exactly (no index; slow on the full data) and compare: "
                                             "the binary index's recall for this search")
    if st.button("Search", type="primary"):
        try:
            where = json.loads(vwhere) if vwhere.strip() else None
        except json.JSONDecodeError as e:
            st.error(f"where is not valid JSON: {e}")
            st.stop()
        col = store.cols[vcol]
        emb = run(store.embed_query(vq))

        def hits(r):
            return [{"kind": vcol, "id": i, "text": d, "md": m or {}, "distance": x}
                    for i, d, m, x in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]
        got = hits(col.query(query_embeddings=[emb], n_results=vn, where=where))
        note = " (binary index, then exact)" if col.coarse and not col._narrow(where) else ""
        show_items(got, f"{vcol}: top {len(got)}{note}")
        if exact:
            col.coarse = False
            try:
                with st.spinner("Exact search over every row…"):
                    truth = hits(col.query(query_embeddings=[emb], n_results=vn, where=where))
            finally:
                col.coarse = True
            found = {p["id"] for p in got} & {p["id"] for p in truth}
            st.metric("Recall of the index search", f"{len(found)} / {len(truth)}")
            missed = [p for p in truth if p["id"] not in found]
            if missed:
                show_items(missed, "Found by the exact search, missed by the index")


# ---------------------------------------------------------------- Test runs (eval_questions.py)
with t_runs:
    rdir = os.path.join(HERE, "reports")
    runs = sorted([f for f in os.listdir(rdir) if f.startswith("eval_") and f.endswith(".jsonl")], reverse=True) if os.path.isdir(rdir) else []
    if not runs:
        st.info("No test runs yet. Run:  ../.venv/bin/python eval_questions.py")
    else:
        pick = st.selectbox("Run", runs)
        lines = [json.loads(x) for x in open(os.path.join(rdir, pick), encoding="utf-8") if x.strip()]
        results = [x for x in lines if "run" not in x]
        run_info = next((x["run"] for x in lines if "run" in x), None)
        if not results:
            st.info("This run has no results yet.")
        else:
            passed = sum(r["passed"] for r in results)
            cost = sum(r.get("cost_usd") or 0 for r in results)
            st.write(f"**{passed} / {len(results)} passed**" + ("" if run_info else " (still running?)")
                     + (f" · answer `{run_info['chat_model']}` · router `{run_info['router_model']}` · median {run_info['median_ms']} ms"
                        if run_info else "") + f" · ${cost:.2f}")
            only_failed = st.checkbox("Only failed")
            table = pd.DataFrame([{"id": r["id"], "result": "✅" if r["passed"] else "❌", "group": r["group"], "question": r["q"],
                                   "type": r["response"].get("query_type"), "sources": len(r["response"].get("sources") or []),
                                   "failed checks": "; ".join(x["check"] for x in r["checks"] if not x["ok"]), "ms": r["ms"],
                                   "$": r.get("cost_usd")} for r in results if not (only_failed and r["passed"])])
            st.dataframe(table, hide_index=True, width="stretch")
            qid = st.selectbox("Question", [r["id"] for r in results],
                               format_func=lambda i: next(f"{i} · {r['q'][:80]}" for r in results if r["id"] == i))
            r = next(x for x in results if x["id"] == qid)
            d = r["response"]
            st.subheader(f"{r['id']} · {'✅ passed' if r['passed'] else '❌ failed'}")
            st.write(f"**Q:** {r['q']}  \n*Tests:* {r.get('note', '')}")
            if r.get("sources") or r.get("filters") or r.get("history"):
                st.write(f"*Sent:* sources={r.get('sources', 'auto')} · filters={r.get('filters', {})} · history {len(r.get('history', []))} turns")
            for x in r["checks"]:
                st.write(("✅ " if x["ok"] else "❌ ") + x["check"] + (f" — got: `{x['detail']}`" if x["detail"] else ""))
            a, b = st.columns(2)
            with a:
                st.subheader("How it was read")
                st.write(f"**Route:** `{d.get('query_type')}` (by {d.get('router')})  \n**Standalone:** {d.get('standalone_question')}")
                if (d.get("scope") or {}).get("understood"):
                    st.write(f"**Understood as:** {d['scope']['understood']}")
                st.write(f"**Searched:** {d.get('sources_used')} · suggested {d.get('suggested_sources')}"
                         + (f" · **missing:** {d.get('missing_sources')}" if d.get("missing_sources") else ""))
                for w in d.get("who") or []:
                    st.write(f"**who:** {w['descriptor']} → {', '.join(w['members']) or 'nobody'}")
                    st.code(w["sql"] + "\n-- params: " + str(w["params"]), language="sql")
                st.json(d.get("filters_used") or {}, expanded=False)
                st.caption(f"timings {d.get('timings_ms')} · {r.get('usage')}")
            with b:
                st.subheader("Answer")
                st.markdown(d.get("answer_labeled") or d.get("answer") or "")
                show_stakeholders(d.get("stakeholders"))
                if (d.get("verification") or {}).get("unsupported"):
                    st.warning(f"Source check: {d['verification']['unsupported']}")
                st.caption(f"cited {d.get('citations_used')}")
            t = d.get("table") or d.get("topic_stats")
            if t:
                st.write(f"**Table:** {t.get('description')} · totals {t.get('totals')}")
                st.dataframe(pd.DataFrame(t.get("rows") or []), hide_index=True)
            if d.get("sources"):
                st.subheader(f"Sources, in the order the answer model saw them ({len(d['sources'])})")
                st.dataframe(pd.DataFrame([{"n": x["n"], "kind": x["kind"], "via": x.get("via"), "member": x.get("name_en"),
                                            "type / theme": x.get("point_type") or x.get("theme"), "distance": x.get("distance"),
                                            "platform": x.get("platform"), "date": x.get("date"), "text": (x.get("snippet") or "")[:300]}
                                           for x in d["sources"]]), hide_index=True, width="stretch")
            if d.get("context"):
                with st.expander(f"Exactly what the answer model read ({len(d['context']):,} characters)"):
                    st.text(d["context"])
