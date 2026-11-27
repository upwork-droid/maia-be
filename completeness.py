"""Is everything relevant found? Two measures the other checks don't make (plan 8c and 8d, 27 Nov 2026).

  ../.venv/bin/python completeness.py recall [--n 20]      the vector index against exact search over every comment, for the test
                                                            questions' own wording: recall@14 (what the answer model gets) and @50.
                                                            One embedding per question (< $0.001 on OpenAI); exact search is slow
                                                            (~30-60 s a question over 12M comments). Target >= 95% (plan section 7).
  ../.venv/bin/python completeness.py rejected [--n 50]    what the relevance check throws away: for the topic questions of the test set,
                                                            the router (OpenAI, ~$0.001 a question) and the topic search with its real
                                                            relevance check (~$0.03 a question), then a sample of the comments it
                                                            REJECTED checked a second time by a stronger model on ICA (free):
                                                            "relevant but rejected" per topic.
Reports: reports/completeness_<what>_<time>.md. Nothing in the app or the data changes.
ICA: ICA_API_KEY from the environment or KAI's .env (never printed); the call is ICA's (no streaming, JSON asked in the prompt).
"""
import argparse
import asyncio
import datetime
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
QUESTIONS = os.path.join(HERE, "eval_questions.jsonl")
KAI_ENV = os.path.expanduser("~/Desktop/September 2026/Japan_VOY/IG_FB_YT_politican_analysis_v2/6_chatbot/.env")
ICA_BASE = os.environ.get("ICA_BASE_URL", "https://api.servicesessentials.ibm.com/v1/agents")
ICA_MODEL = os.environ.get("ICA_JUDGE_MODEL", "gpt-6.1-sol")
TOPIC_TYPES = ("topic_search",)


def questions():
    return [json.loads(x) for x in open(QUESTIONS, encoding="utf-8") if x.strip()]


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M")


# ---------------------------------------------------------------- 8c: recall of the vector index
def recall(n):
    from app.store import Store
    store = Store()
    col = store.cols["comments"]
    qs = [q for q in questions() if not q.get("history")][:n]
    lines, rows = [], []
    for q in qs:
        emb = asyncio.run(store.embed_query(q["q"]))
        for plat in (None, "Facebook", "LinkedIn"):
            where = {"platform": plat} if plat else None
            t0 = time.time()
            idx = col.query(query_embeddings=[emb], n_results=50, where=where)["ids"][0]
            ti = time.time() - t0
            col.coarse = False
            try:
                t0 = time.time()
                exact = col.query(query_embeddings=[emb], n_results=50, where=where)["ids"][0]
                te = time.time() - t0
            finally:
                col.coarse = True
            r14 = len(set(idx[:14]) & set(exact[:14])) / max(1, len(exact[:14]))
            r50 = len(set(idx) & set(exact)) / max(1, len(exact))
            rows.append((q["id"], plat or "all", r14, r50, ti, te))
            print(f"  {q['id']:12} {plat or 'all':9} recall@14 {r14:5.0%}  @50 {r50:5.0%}  index {ti:5.2f}s exact {te:6.1f}s", flush=True)
    avg14 = sum(r[2] for r in rows) / max(1, len(rows))
    avg50 = sum(r[3] for r in rows) / max(1, len(rows))
    low = [r for r in rows if r[2] < 0.95]
    lines = [f"# Vector index recall {stamp()}", "",
             f"{len(rows)} searches ({len(qs)} test questions × all / Facebook / LinkedIn) over {col.count():,} comments.",
             f"**Mean recall@14 {avg14:.1%}, @50 {avg50:.1%}** · target ≥ 95% · {len(low)} searches below it", "",
             "| question | platform | recall@14 | recall@50 | index s | exact s |", "|---|---|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c:.0%} | {d:.0%} | {e:.2f} | {f:.1f} |" for a, b, c, d, e, f in rows]
    path = os.path.join(HERE, "reports", f"completeness_recall_{stamp()}.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\nmean recall@14 {avg14:.1%}, @50 {avg50:.1%} -> {path}")


# ---------------------------------------------------------------- 8d: what the relevance check rejects
def ica_key():
    k = os.environ.get("ICA_API_KEY")
    if not k and os.path.exists(KAI_ENV):
        for line in open(KAI_ENV, encoding="utf-8"):
            if line.startswith("ICA_API_KEY="):
                k = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        sys.exit("ICA_API_KEY not found (environment or KAI's 6_chatbot/.env)")
    return k


def ica_judge(client, question, comments):
    """A second, stronger opinion on rejected comments: which are about the question's topic? -> set of indexes."""
    listing = "\n".join(f"[{i}] {c[:600]}" for i, c in enumerate(comments))
    msgs = [{"role": "system", "content": "You check whether social-media comments are about a given topic. A comment is ON the topic "
                                          "when it is about the topic itself (not merely a word in common). Reply with JSON only: "
                                          "{\"on_topic\": [indexes]}."},
            {"role": "user", "content": f"Topic (the question asked): {question}\n\nComments:\n{listing}"}]
    r = client.chat.completions.create(model=ICA_MODEL, messages=msgs, stream=False)
    text = r.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    return {int(i) for i in (json.loads(m.group(0)).get("on_topic") or []) if str(i).isdigit()} if m else set()


def rejected(n):
    os.environ["TOPIC_JUDGE"] = "1"
    from openai import OpenAI
    from app import retriever as R, router
    from app.store import Store
    store = Store()
    ica = OpenAI(api_key=ica_key(), base_url=ICA_BASE, timeout=180, max_retries=2, default_headers={"User-Agent": "maia-checks/1.0"})
    real_judge = R.judge_topic
    seen = {}

    async def recording_judge(question, keywords, items, rx, anchor=None):
        kept, info = await real_judge(question, keywords, items, rx, anchor)
        seen["items"], seen["kept"], seen["judged"] = items, kept, info.get("judged") or set()
        return kept, info
    R.judge_topic = recording_judge
    lines = [f"# What the relevance check rejects {stamp()}", "", f"Second opinion: {ICA_MODEL} on ICA, on a random sample of up to {n} "
             "rejected comments per topic question.", "", "| question | candidates | kept | rejected | sampled | relevant but rejected |",
             "|---|---|---|---|---|---|"]
    examples = []
    for q in questions():
        if q.get("history") or q.get("expect", {}).get("type") not in TOPIC_TYPES:
            continue
        seen.clear()
        rt = asyncio.run(router.route(q["q"], [], store))
        asyncio.run(R.retrieve(store, rt, q.get("filters") or {}, q.get("sources", "auto")))
        if not seen:
            print(f"  {q['id']}: no relevance check ran ({rt['query_type']})")
            continue
        by_id = {p["id"]: p for p in seen["items"]}
        rej = [i for i in seen["judged"] if i not in seen["kept"]]
        sample = random.Random(q["id"]).sample(rej, min(n, len(rej)))
        texts = [(by_id[i].get("text") or "").split("|", 2)[-1] for i in sample]
        on = ica_judge(ica, q["q"], texts) if texts else set()
        rate = len(on) / max(1, len(sample))
        lines.append(f"| {q['id']} {q['q'][:50]} | {len(seen['items'])} | {len(seen['kept'])} | {len(rej)} | {len(sample)} | "
                     f"{len(on)} ({rate:.0%}) |")
        examples += [f"- **{q['id']}**: {texts[i][:200]}" for i in sorted(on)[:5]]
        print(f"  {q['id']:12} candidates {len(seen['items'])}, kept {len(seen['kept'])}, rejected {len(rej)}: "
              f"{len(on)} of {len(sample)} sampled are relevant ({rate:.0%})", flush=True)
    lines += ["", "## Relevant but rejected (examples)", ""] + (examples or ["none"])
    path = os.path.join(HERE, "reports", f"completeness_rejected_{stamp()}.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\n-> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["recall", "rejected"])
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "reports"), exist_ok=True)
    recall(a.n or 20) if a.what == "recall" else rejected(a.n or 50)
