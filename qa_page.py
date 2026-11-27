"""The questions and answers of one test run (eval_questions.py) as one page, to read and share: each question with MAIA's answer
as the panel shows it, the checks, how it was read, the sources with their distances, the sources table, the time per step, the
cost and the exact context the answer model read.

  ../.venv/bin/python qa_page.py                         # the latest run in reports/ -> reports/qa_page.html
  ../.venv/bin/python qa_page.py reports/eval_<time>.jsonl

Two views: "Read all" (every question and its answer down one page; a chat's turns as one conversation) and "One at a time"
(the sources, how it was read, timings, the exact context). eval_questions.py writes this page at the end of every run, next to
its .md (reports/eval_<time>.html). Published as a private Artifact page from reports/qa_page.html (the same path each time,
so the link stays the same).
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SLOW_MS = 30_000   # the target: every question under 30 s


def latest_run():
    runs = sorted(f for f in glob.glob(os.path.join(HERE, "reports", "eval_*.jsonl")) if "_smoke" not in f)
    if not runs:
        sys.exit("No test run in reports/: run eval_questions.py first")
    return runs[-1]


def slim(r):
    d = r.get("response") or {}
    t = d.get("table") or d.get("topic_stats") or {}
    return {
        "id": r["id"], "group": r.get("group"), "q": r["q"], "note": r.get("note"), "passed": r.get("passed"), "ms": r.get("ms"),
        "chat": r.get("chat"), "ticked": {k: v for k, v in (r.get("filters") or {}).items() if v}, "unticked": r.get("cleared_filters") or [],
        "cost": r.get("cost_usd"), "sent": {k: r[k] for k in ("sources", "filters", "history", "focus_members") if r.get(k)},
        "checks": r.get("checks") or [],
        "answer": d.get("answer_labeled") or d.get("answer") or "",
        "type": d.get("query_type"), "by": d.get("router"), "standalone": d.get("standalone_question"),
        "understood": (d.get("scope") or {}).get("understood"), "searched": d.get("sources_used"),
        "missing": d.get("missing_sources"), "filters": {k: v for k, v in (d.get("filters_used") or {}).items() if v not in (None, [], "")},
        "who": [{"descriptor": w.get("descriptor"), "members": w.get("members")} for w in d.get("who") or []],
        "timings": d.get("timings_ms") or {},
        "table": {"description": t.get("description"), "totals": t.get("totals"), "rows": (t.get("rows") or [])[:50]} if t else None,
        "sources": [{k: s.get(k) for k in ("n", "kind", "via", "name_en", "point_type", "theme", "distance", "platform", "date", "snippet")}
                    for s in d.get("sources") or []],
        "stakeholders": [{"member": s.get("member"), "comments": s.get("comments"), "card": s.get("card"),
                          "evidence": [e.get("label") for e in s.get("evidence") or []]} for s in d.get("stakeholders") or []],
        "unsupported": (d.get("verification") or {}).get("unsupported") or [],
        "repaired": (d.get("verification") or {}).get("repaired_claims") or [],
        "unverified_quotes": d.get("unverified_quotes") or [], "cuts": d.get("cuts") or [],
        "context": d.get("context") or "",
    }


def build(path):
    # the parts of one run (eval_questions.py --shard) joined, then rechecks in the order given: a question in a later file
    # replaces its earlier result (its answer after a fix), so the page shows each question once, as it is now
    paths = path if isinstance(path, list) else [path]
    lines = [json.loads(x) for p in paths for x in open(p, encoding="utf-8") if x.strip()]
    runs = [x["run"] for x in lines if "run" in x]
    run = dict(runs[0]) if runs else {}
    latest = {x["id"]: x for x in lines if "run" not in x}
    if len(runs) > 1:
        import statistics
        ms = [x["ms"] for x in latest.values()]
        run.update(passed=sum(1 for x in latest.values() if x.get("passed")), total=len(latest),
                   cost_usd=sum(r.get("cost_usd") or 0 for r in runs),   # what all the files' runs cost together
                   median_ms=round(statistics.median(ms)) if ms else 0, max_ms=max(ms) if ms else 0)
    sets = [os.path.join(HERE, f) for f in ("eval_questions.jsonl", "eval_hard.jsonl") if os.path.exists(os.path.join(HERE, f))]
    order = {json.loads(x)["id"]: i for i, x in enumerate(x for f in sets for x in open(f, encoding="utf-8")) if x.strip()}
    results = sorted((slim(x) for x in latest.values()), key=lambda r: order.get(r["id"], 10**6))
    turns = {}
    for r in results:   # a chat's turns in order (eval_questions.py runs them as one conversation)
        if r["chat"]:
            turns[r["chat"]] = r["turn"] = turns.get(r["chat"], 0) + 1
    data = {"file": ", ".join(os.path.basename(p) for p in paths), "slow_ms": SLOW_MS,
            "run": {k: run.get(k) for k in ("time", "chat_model", "router_model", "median_ms", "max_ms", "median_words", "cost_usd",
                                             "passed", "total", "data")},
            "results": results}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("/*__DATA__*/", blob)


PAGE = r"""<title>MAIA Test Answers</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>
/* Layout: a reviewer's two panes, the question list on the left and one question in full on the right; stacked on a phone. */
:root {
  --bg: #f4f6f9; --surface: #ffffff; --ink: #18212d; --muted: #5a6575; --line: #dbe1ea; --accent: #24439b; --accent-bg: #e8edfa;
  --pass: #1d7448; --pass-bg: #e3f3ea; --fail: #b02a21; --fail-bg: #fbe7e5; --slow: #8a5a00; --slow-bg: #fbf0d9;
  --code-bg: #f0f2f6;
  --ui: "Source Sans 3", "Segoe UI", system-ui, sans-serif;
  --read: "Source Serif 4", Georgia, "Times New Roman", serif;
  --mono: "JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0e131a; --surface: #151c26; --ink: #e4e9f1; --muted: #98a4b5; --line: #263042; --accent: #93abff; --accent-bg: #1d2742;
  --pass: #66d19e; --pass-bg: #12291f; --fail: #ff8f86; --fail-bg: #33181a; --slow: #e6b74a; --slow-bg: #2d2413;
  --code-bg: #111821; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #0e131a; --surface: #151c26; --ink: #e4e9f1; --muted: #98a4b5; --line: #263042; --accent: #93abff; --accent-bg: #1d2742;
  --pass: #66d19e; --pass-bg: #12291f; --fail: #ff8f86; --fail-bg: #33181a; --slow: #e6b74a; --slow-bg: #2d2413;
  --code-bg: #111821; color-scheme: dark }
* { box-sizing: border-box }
[hidden] { display: none !important }
body { background: var(--bg); color: var(--ink); font: 15px/1.5 var(--ui); padding: 20px 16px 48px; }
.wrap { max-width: 1360px; margin: 0 auto; display: grid; gap: 16px; }
header { display: grid; gap: 6px; }
h1 { font: 700 1.6rem/1.2 var(--ui); margin: 0; text-wrap: balance; letter-spacing: -0.01em }
.runline { color: var(--muted); font-size: .9rem }
.runline code, .mono { font-family: var(--mono); font-size: .82rem }
.stats { display: flex; flex-wrap: wrap; gap: 8px; }
.stat { display: flex; gap: 6px; align-items: baseline; padding: 6px 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--surface); }
.stat b { font: 600 1.05rem var(--mono); font-variant-numeric: tabular-nums }
.stat span { color: var(--muted); font-size: .85rem }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.seg { display: inline-flex; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; background: var(--surface) }
.seg button { font: 600 .88rem var(--ui); border: 0; background: none; color: var(--ink); padding: 6px 12px; cursor: pointer; }
.seg button + button { border-left: 1px solid var(--line) }
.seg button[aria-pressed="true"] { background: var(--accent-bg); color: var(--accent) }
select, input[type=search] { font: .9rem var(--ui); color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 6px 10px; }
input[type=search] { flex: 1 1 220px; min-width: 0 }
button:focus-visible, select:focus-visible, input:focus-visible, .item:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px }
.panes { display: grid; grid-template-columns: minmax(260px, 340px) minmax(0, 1fr); gap: 16px; align-items: start; }
@media (max-width: 900px) { .panes { grid-template-columns: minmax(0, 1fr) } }
.list { display: grid; gap: 4px; position: sticky; top: env(safe-area-inset-top, 0px); max-height: calc(100vh - 32px); overflow: auto; padding-right: 2px }
@media (max-width: 900px) { .list { position: static; max-height: 46vh } }
.item { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: 4px 8px; align-items: start; padding: 8px 10px; border-radius: 6px; border: 1px solid transparent; background: none; color: var(--ink); text-align: left; font: inherit; cursor: pointer; }
.item:hover { background: var(--surface); border-color: var(--line) }
.item[aria-current="true"] { background: var(--surface); border-color: var(--accent) }
.item .qid { font: 600 .75rem var(--mono); color: var(--muted); grid-column: 2 }
.item .qt { grid-column: 2; font-size: .9rem; line-height: 1.35 }
.item .t { grid-row: 1 / span 2; grid-column: 3; font: .75rem var(--mono); color: var(--muted); font-variant-numeric: tabular-nums; text-align: right }
.item .t.slow { color: var(--slow); font-weight: 600 }
.dot { grid-row: 1 / span 2; width: 9px; height: 9px; border-radius: 50%; margin-top: 6px; background: var(--pass) }
.dot.fail { background: var(--fail) }
.detail { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 20px; display: grid; gap: 18px; min-width: 0 }
.dhead { display: flex; flex-wrap: wrap; gap: 8px; align-items: center }
.pill { font: 600 .78rem var(--ui); padding: 2px 8px; border-radius: 999px; letter-spacing: .02em }
.pill.pass { color: var(--pass); background: var(--pass-bg) } .pill.fail { color: var(--fail); background: var(--fail-bg) }
.pill.slow { color: var(--slow); background: var(--slow-bg) } .pill.plain { color: var(--muted); background: var(--code-bg) }
.question { font: 600 1.25rem/1.35 var(--ui); margin: 0; text-wrap: balance }
.note { color: var(--muted); font-size: .9rem }
section { display: grid; gap: 8px; min-width: 0 }
h3 { font: 700 .74rem var(--ui); text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin: 0 }
.answer { font: 1.02rem/1.6 var(--read); max-width: 72ch }
.answer h1, .answer h2, .answer h3 { font: 700 1rem var(--ui); text-transform: none; letter-spacing: 0; color: var(--ink); margin: 14px 0 4px }
.answer p, .answer ul, .answer ol { margin: 6px 0 } .answer li { margin: 4px 0 }
.checks { list-style: none; padding: 0; margin: 0; display: grid; gap: 4px }
.checks li { display: grid; grid-template-columns: 18px minmax(0, 1fr); gap: 6px; font-size: .9rem }
.checks .ok { color: var(--pass) } .checks .no { color: var(--fail) }
.checks .got { color: var(--muted); font-family: var(--mono); font-size: .78rem; overflow-wrap: anywhere }
.kv { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 4px 14px; font-size: .9rem }
.kv dt { color: var(--muted) } .kv dd { margin: 0; overflow-wrap: anywhere }
.chips { display: flex; flex-wrap: wrap; gap: 4px }
.chip { font: .78rem var(--mono); padding: 1px 7px; border-radius: 4px; background: var(--code-bg); border: 1px solid var(--line) }
.tablewrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 6px }
table { border-collapse: collapse; width: 100%; font-size: .84rem }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top }
th { font-weight: 600; color: var(--muted); background: var(--code-bg); position: sticky; top: 0 }
td.num, th.num { font-family: var(--mono); font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap }
td.text { min-width: 280px; max-width: 520px }
.more { justify-self: start; font: 600 .85rem var(--ui); color: var(--accent); background: none; border: 1px solid var(--line); border-radius: 6px; padding: 4px 10px; cursor: pointer }
.timing { display: flex; height: 14px; border-radius: 4px; overflow: hidden; background: var(--code-bg) }
.timing span { display: block; height: 100% }
.legend { display: flex; flex-wrap: wrap; gap: 4px 12px; font: .78rem var(--mono); color: var(--muted) }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 4px; vertical-align: middle }
details summary { cursor: pointer; font-weight: 600; color: var(--accent) }
pre.ctx { white-space: pre-wrap; overflow-wrap: anywhere; font: .78rem/1.5 var(--mono); background: var(--code-bg); border-radius: 6px; padding: 12px; max-height: 520px; overflow: auto }
.warn { border-left: 3px solid var(--fail); padding: 6px 10px; background: var(--fail-bg); border-radius: 4px; font-size: .9rem }
.empty { color: var(--muted); padding: 24px; text-align: center }
/* Read all: every question and its answer down one page; a chat's turns as one conversation */
.read { display: grid; gap: 14px; max-width: 900px; width: 100%; margin: 0 auto }
.qa { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 18px 20px; display: grid; gap: 10px; min-width: 0 }
.qa.failed { border-left: 4px solid var(--fail) }
.qa .meta { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font: .78rem var(--mono); color: var(--muted) }
.qa .you { font: 600 1.08rem/1.4 var(--ui); margin: 0 }
.qa .you::before { content: "Q  "; color: var(--accent); font-family: var(--mono) }
.chathead { margin: 14px 0 -4px; display: grid; gap: 2px }
.chathead h2 { font: 700 1.05rem var(--ui); margin: 0 }
.chathead .note { font-size: .85rem }
.turn { border-left: 3px solid var(--accent-bg); padding-left: 14px; display: grid; gap: 8px }
.openone { justify-self: start; font: 600 .8rem var(--ui); color: var(--accent); background: none; border: 0; padding: 0; cursor: pointer; text-decoration: underline }
@media (prefers-reduced-motion: no-preference) { .item { transition: background .12s, border-color .12s } }
</style>

<div class="wrap">
  <header>
    <h1>MAIA test answers</h1>
    <div class="runline" id="runline"></div>
    <div class="stats" id="stats"></div>
  </header>
  <div class="controls">
    <div class="seg" role="group" aria-label="Show">
      <button type="button" id="f-all" aria-pressed="true" data-f="all">All</button>
      <button type="button" id="f-fail" aria-pressed="false" data-f="fail">Failed</button>
      <button type="button" id="f-slow" aria-pressed="false" data-f="slow">Slow</button>
    </div>
    <div class="seg" role="group" aria-label="View">
      <button type="button" data-v="read" aria-pressed="true">Read all</button>
      <button type="button" data-v="one" aria-pressed="false">One at a time</button>
    </div>
    <select id="group" aria-label="Group"><option value="">Every group</option></select>
    <input type="search" id="search" placeholder="Search questions and answers" aria-label="Search questions and answers">
  </div>
  <div class="read" id="read"></div>
  <div class="panes" id="panes">
    <nav class="list" id="list" aria-label="Questions"></nav>
    <main class="detail" id="detail"></main>
  </div>
</div>

<script type="application/json" id="data">/*__DATA__*/</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/4.3.0/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.0.6/purify.min.js"></script>
<script>
const D = JSON.parse(document.getElementById("data").textContent);
const R = D.results, SLOW = D.slow_ms;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const secs = (ms) => ms == null ? "–" : (ms / 1000).toFixed(ms < 10000 ? 1 : 0) + " s";
const money = (v) => v == null ? "–" : "$" + v.toFixed(3);
const md = (t) => { try { return DOMPurify.sanitize(marked.parse(t || "")); } catch (e) { return "<p>" + esc(t) + "</p>"; } };
let filter = "all", current = null, view = "read";
try { filter = localStorage.getItem("maia-qa-filter") || "all"; view = localStorage.getItem("maia-qa-view") || "read"; } catch (e) {}

const run = D.run || {};
const failed = R.filter((r) => !r.passed).length, slow = R.filter((r) => (r.ms || 0) > SLOW).length;
const cost = R.reduce((a, r) => a + (r.cost || 0), 0);
$("#runline").innerHTML = `Run <code>${esc(run.time || D.file)}</code> · answers <code>${esc(run.chat_model)}</code> · router <code>${esc(run.router_model)}</code> · data <code>${esc(run.data)}</code>`;
$("#stats").innerHTML = [
  [`${R.length - failed} / ${R.length}`, "passed every check"], [failed, "failed"], [slow, `over ${SLOW / 1000} s`],
  [secs(run.median_ms), "median time"], [secs(run.max_ms), "slowest"], [run.median_words ?? "–", "words, median answer"],
  [money(cost), "for the run"]].map(([b, s]) => `<div class="stat"><b>${esc(b)}</b><span>${esc(s)}</span></div>`).join("");
[...new Set(R.map((r) => r.group))].forEach((g) => { const o = document.createElement("option"); o.value = g; o.textContent = g; $("#group").appendChild(o); });

function visible() {
  const g = $("#group").value, s = $("#search").value.trim().toLowerCase();
  return R.filter((r) => (filter === "all" || (filter === "fail" && !r.passed) || (filter === "slow" && (r.ms || 0) > SLOW))
    && (!g || r.group === g) && (!s || (r.q + " " + r.answer + " " + r.id).toLowerCase().includes(s)));
}
function drawRead() {
  const v = visible(), chats = {};
  R.forEach((r) => { if (r.chat) (chats[r.chat] = chats[r.chat] || []).push(r); });
  let last = null;
  $("#read").innerHTML = v.length ? v.map((r) => {
    const head = r.chat && r.chat !== last ? `<div class="chathead"><h2>${esc(r.group)}</h2>
        <div class="note">One conversation: ${chats[r.chat].length} turns, each sent with MAIA's earlier answers, as the panel sends them ·
        ${chats[r.chat].filter((x) => x.passed).length} of ${chats[r.chat].length} turns passed</div></div>` : "";
    last = r.chat || null;
    const bad = r.checks.filter((c) => !c.ok);
    const ticks = Object.entries(r.ticked || {}).map(([k, v]) => `<span class="chip">ticked ${esc(k)}: ${esc(Array.isArray(v) ? v.join(", ") : v)}</span>`).join("")
      + (r.unticked || []).map((k) => `<span class="chip">unticked ${esc(k)}</span>`).join("");
    const body = `<div class="meta"><span class="pill ${r.passed ? "pass" : "fail"}">${r.passed ? "Passed" : "Failed"}</span>
        ${r.chat ? `<span>turn ${r.turn}</span>` : `<span>${esc(r.group)}</span>`}<span>${esc(r.id)}</span>
        <span class="${(r.ms || 0) > SLOW ? "pill slow" : ""}">${secs(r.ms)}</span></div>
      <p class="you">${esc(r.q)}</p>${ticks ? `<div class="chips">${ticks}</div>` : ""}<div class="note">Tests: ${esc(r.note)}</div>
      <div class="answer">${md(r.answer)}</div>
      ${bad.length ? `<ul class="checks">${bad.map((c) => `<li><span class="no">✗</span><span>${esc(c.check)}${c.detail ? `<div class="got">got: ${esc(c.detail)}</div>` : ""}</span></li>`).join("")}</ul>` : ""}
      ${r.stakeholders.length ? `<div class="note">Sources table: ${esc(r.stakeholders.slice(0, 20).map((s) => s.member).join(", "))}${r.stakeholders.length > 20 ? ` and ${r.stakeholders.length - 20} more` : ""}</div>` : ""}
      <button type="button" class="openone" data-id="${esc(r.id)}">Sources, how it was read, timings →</button>`;
    return head + `<article class="qa ${r.passed ? "" : "failed"}">${r.chat ? `<div class="turn">${body}</div>` : body}</article>`;
  }).join("") : `<div class="empty">No question matches.</div>`;
}
function draw() {
  document.querySelectorAll("[data-v]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === view)));
  $("#read").hidden = view !== "read"; $("#panes").hidden = view === "read";
  if (view === "read") drawRead(); else drawList();
}
function drawList() {
  document.querySelectorAll("[data-f]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.f === filter)));
  const v = visible();
  $("#list").innerHTML = v.length ? v.map((r) => `<button type="button" class="item" data-id="${esc(r.id)}" aria-current="${r.id === current}">
      <span class="dot ${r.passed ? "" : "fail"}" aria-label="${r.passed ? "passed" : "failed"}"></span>
      <span class="qid">${esc(r.id)} · ${esc(r.group)}</span><span class="t ${(r.ms || 0) > SLOW ? "slow" : ""}">${secs(r.ms)}</span>
      <span class="qt">${esc(r.q)}</span></button>`).join("") : `<div class="empty">No question matches.</div>`;
  if (!v.find((r) => r.id === current) && v.length) show(v[0].id, false);
}
const COLORS = { route: "var(--accent)", sql: "var(--muted)", embed: "var(--pass)", chroma: "var(--slow)", relevance: "var(--fail)", answer: "var(--ink)", verify: "var(--line)" };
const NAMES = { route: "reading", sql: "SQL", embed: "embedding", chroma: "search", relevance: "relevance check", answer: "answer", verify: "source check" };

function show(id, scroll) {
  const r = R.find((x) => x.id === id); if (!r) return;
  current = id;
  document.querySelectorAll(".item").forEach((b) => b.setAttribute("aria-current", String(b.dataset.id === id)));
  try { history.replaceState(null, "", "#" + id); } catch (e) {}
  const t = r.timings || {}, parts = Object.keys(NAMES).filter((k) => t[k]);
  const total = parts.reduce((a, k) => a + t[k], 0) || 1;
  const sent = Object.entries(r.sent || {}).filter(([k]) => k !== "history").map(([k, v]) => `<span class="chip">${esc(k)}: ${esc(JSON.stringify(v))}</span>`).join("")
    + ((r.sent || {}).history ? `<span class="chip">after ${r.sent.history.length / 2} earlier turn(s)</span>` : "");
  const srcRow = (s) => `<tr><td class="num">${esc(s.n)}</td><td>${esc(s.kind)}</td><td>${esc(s.via)}</td><td>${esc(s.name_en)}</td><td>${esc(s.point_type || s.theme)}</td>
      <td class="num">${s.distance == null ? "" : Number(s.distance).toFixed(3)}</td><td>${esc(s.platform)}</td><td class="num">${esc(s.date)}</td><td class="text">${esc((s.snippet || "").slice(0, 260))}</td></tr>`;
  const FIRST = 25;
  $("#detail").innerHTML = `
    <div class="dhead"><span class="pill ${r.passed ? "pass" : "fail"}">${r.passed ? "Passed" : "Failed"}</span>
      ${(r.ms || 0) > SLOW ? `<span class="pill slow">Slow · ${secs(r.ms)}</span>` : `<span class="pill plain">${secs(r.ms)}</span>`}
      <span class="pill plain">${money(r.cost)}</span><span class="mono" style="color:var(--muted)">${esc(r.id)} · ${esc(r.group)}</span></div>
    <div><p class="question">${esc(r.q)}</p><div class="note">${esc(r.note)}</div>${sent ? `<div class="chips" style="margin-top:6px">${sent}</div>` : ""}</div>
    <section><h3>Answer</h3><div class="answer">${md(r.answer)}</div>
      ${r.unsupported.length ? `<div class="warn">Source check: ${r.unsupported.length} claim(s) not supported by the material: ${esc(r.unsupported.map((u) => u.claim || u).join(" · "))}</div>` : ""}
      ${r.unverified_quotes.length ? `<div class="warn">Quotes not found word for word: ${esc(r.unverified_quotes.join(" · "))}</div>` : ""}</section>
    <section><h3>Checks</h3><ul class="checks">${r.checks.map((c) => `<li><span class="${c.ok ? "ok" : "no"}">${c.ok ? "✓" : "✗"}</span>
      <span>${esc(c.check)}${!c.ok && c.detail ? `<div class="got">got: ${esc(c.detail)}</div>` : ""}</span></li>`).join("")}</ul></section>
    <section><h3>How it was read</h3><dl class="kv">
      <dt>Type</dt><dd><span class="chip">${esc(r.type)}</span> by ${esc(r.by)}</dd>
      <dt>As</dt><dd>${esc(r.standalone)}</dd>${r.understood ? `<dt>Panel shows</dt><dd>${esc(r.understood)}</dd>` : ""}
      <dt>Searched</dt><dd><div class="chips">${(r.searched || []).map((s) => `<span class="chip">${esc(s)}</span>`).join("")}</div>${r.missing && r.missing.length ? ` missing: ${esc(r.missing)}` : ""}</dd>
      <dt>Filters</dt><dd><div class="chips">${Object.entries(r.filters).map(([k, v]) => `<span class="chip">${esc(k)}: ${esc(Array.isArray(v) ? v.join(", ") : v)}</span>`).join("") || "none"}</div></dd>
      ${r.who.map((w) => `<dt>Who</dt><dd>${esc(w.descriptor)} → ${esc((w.members || []).slice(0, 12).join(", "))}${(w.members || []).length > 12 ? ` and ${w.members.length - 12} more` : ""}</dd>`).join("")}
    </dl></section>
    <section><h3>Cut by a limit (${r.cuts.length})</h3>${r.cuts.length ? `<ul class="checks">${r.cuts.map((c) => `<li><span class="no">✂</span><span>${esc(c.limit)}: kept ${esc(c.kept)} of ${esc(c.had)} <span class="got">${esc(c.where)}</span></span></li>`).join("")}</ul>` : `<div class="note">Nothing was cut.</div>`}</section>
    <section><h3>Time</h3><div class="timing">${parts.map((k) => `<span style="width:${100 * t[k] / total}%;background:${COLORS[k]}" title="${NAMES[k]} ${secs(t[k])}"></span>`).join("")}</div>
      <div class="legend">${parts.map((k) => `<span><i style="background:${COLORS[k]}"></i>${NAMES[k]} ${secs(t[k])}</span>`).join("")}</div></section>
    ${r.table ? `<section><h3>Table</h3><div class="note">${esc(r.table.description)}</div>${r.table.rows.length ? `<div class="tablewrap"><table><thead><tr>${Object.keys(r.table.rows[0]).map((k) => `<th>${esc(k)}</th>`).join("")}</tr></thead>
      <tbody>${r.table.rows.map((row) => `<tr>${Object.values(row).map((v) => `<td>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : ""}</section>` : ""}
    <section><h3>Sources, in the order the answer model saw them (${r.sources.length})</h3>${r.sources.length ? `<div class="tablewrap"><table>
      <thead><tr><th class="num">n</th><th>kind</th><th>found by</th><th>MEP</th><th>type / theme</th><th class="num">distance</th><th>platform</th><th class="num">date</th><th>text</th></tr></thead>
      <tbody id="srcbody">${r.sources.slice(0, FIRST).map(srcRow).join("")}</tbody></table></div>
      ${r.sources.length > FIRST ? `<button type="button" class="more" id="moresrc">Show all ${r.sources.length}</button>` : ""}` : `<div class="note">None.</div>`}</section>
    <section><h3>Where this comes from (${r.stakeholders.length})</h3>${r.stakeholders.length ? `<div class="tablewrap"><table>
      <thead><tr><th>MEP</th><th>Comments on</th><th>Comment card</th><th>Tobacco evidence</th></tr></thead>
      <tbody>${r.stakeholders.slice(0, 64).map((s) => `<tr><td>${esc(s.member)}</td><td>${esc(s.comments || "—")}</td><td>${esc(s.card || "—")}</td><td>${esc(s.evidence.join(", ") || "—")}</td></tr>`).join("")}</tbody></table></div>
      ${r.stakeholders.length > 64 ? `<div class="note">The first 64 of ${r.stakeholders.length}, as the panel shows them.</div>` : ""}` : `<div class="note">None.</div>`}</section>
    <section><h3>What the answer model read</h3>${r.context ? `<details><summary>Show the exact context (${r.context.length.toLocaleString()} characters)</summary><pre class="ctx">${esc(r.context)}</pre></details>` : `<div class="note">No answer model call (a fixed reply).</div>`}</section>`;
  const more = $("#moresrc");
  if (more) more.addEventListener("click", () => { $("#srcbody").innerHTML = r.sources.map(srcRow).join(""); more.remove(); });
  if (scroll && window.matchMedia("(max-width: 900px)").matches) $("#detail").scrollIntoView({ behavior: "smooth", block: "start" });
}
$("#list").addEventListener("click", (e) => { const b = e.target.closest(".item"); if (b) show(b.dataset.id, true); });
$("#read").addEventListener("click", (e) => { const b = e.target.closest(".openone"); if (!b) return;
  view = "one"; current = b.dataset.id; draw(); show(current, false); window.scrollTo({ top: 0 }); });
document.querySelectorAll("[data-f]").forEach((b) => b.addEventListener("click", () => {
  filter = b.dataset.f; try { localStorage.setItem("maia-qa-filter", filter); } catch (e) {}
  document.querySelectorAll("[data-f]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.f === filter))); draw(); }));
document.querySelectorAll("[data-v]").forEach((b) => b.addEventListener("click", () => {
  view = b.dataset.v; try { localStorage.setItem("maia-qa-view", view); } catch (e) {} draw(); }));
$("#group").addEventListener("change", draw);
$("#search").addEventListener("input", draw);
const start = (location.hash || "").slice(1);
current = R.find((r) => r.id === start) ? start : null;
if (current) view = "one";
document.querySelectorAll("[data-f]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.f === filter)));
draw();
if (view === "one") { if (current) show(current, false); else if (R.length) show(visible()[0]?.id || R[0].id, false); }
</script>
"""


if __name__ == "__main__":
    args = sys.argv[1:]
    out = os.path.join(HERE, "reports", "qa_page.html")
    if "-o" in args:   # another output file, e.g. the page of a sharded run next to its parts
        i = args.index("-o"); out = os.path.abspath(args[i + 1]); args = args[:i] + args[i + 2:]
    src = args or latest_run()
    open(out, "w", encoding="utf-8").write(build(src))
    print(f"{src} -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
