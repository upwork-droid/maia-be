#!/bin/bash
# What MAIA is running right now, refreshed every 5 s (Ctrl-C to stop). Keep it open in a terminal:
#   bash ~/"Desktop/November 2026/maia/maia-be/watch_runs.sh"          (or: watch_runs.sh --once)
# Shows the runs started through run.sh (registry ~/.cache/maia/runs), any other MAIA process (tests, checks, vectors), the
# database's long queries and a reorder or index build in progress, and the test runs' cost so far. Reads only.
DIR="$HOME/.cache/maia/runs"; BE="$(cd "$(dirname "$0")" && pwd)"
PY="$BE/../.venv/bin/python"
show() {
  clear 2>/dev/null; echo "MAIA runs · $(date '+%a %d %b %H:%M:%S')"; echo
  "$PY" - "$DIR" "$BE" <<'PY'
import json, os, re, subprocess, sys, time, glob, datetime
d, be = sys.argv[1], sys.argv[2]
noise = re.compile(r"INFO|HTTP Request|WARNING|^\s*$")
def tail(path, n=3):
    try:
        lines = [l.rstrip() for l in open(path, encoding="utf-8", errors="replace").read().splitlines()[-200:] if not noise.search(l)]
        return lines[-n:]
    except OSError:
        return []
runs = {}
for line in open(os.path.join(d, "runs.jsonl")) if os.path.exists(os.path.join(d, "runs.jsonl")) else []:
    try:
        e = json.loads(line)
    except ValueError:
        continue
    r = runs.setdefault(e["id"], {"id": e["id"], "name": e["name"]}); r.update(e)
now = datetime.datetime.now()
def alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except (OSError, ValueError, TypeError):
        return False
running = [r for r in runs.values() if "rc" not in r and alive(r.get("pid"))]
print("RUNNING (run.sh)" if running else "RUNNING (run.sh): none")
for r in running:
    t = datetime.datetime.fromisoformat(r["at"]); m = int((now - t).total_seconds() // 60)
    print(f"  ● {r['name']:22} {m:>4} min   log {r['log']}")
    for l in tail(r["log"]): print(f"      {l[:150]}")
ps = subprocess.run(["ps", "-axo", "pid,etime,command"], capture_output=True, text=True).stdout.splitlines()
mine = {str(r.get("pid")) for r in running}
other = [p for p in ps if re.search(r"eval_questions\.py|dashboard_check\.py|retrieval_snapshot\.py|maia_ingest|completeness\.py|qa_page\.py|load_to_cloud|check_scope", p) and "watch_runs" not in p and "grep" not in p]
if other:
    print("\nOTHER MAIA PROCESSES")
    for p in other[:8]:
        print("  ○ " + re.sub(r"\s+", " ", p.strip())[:150])
    newest = sorted(glob.glob(os.path.join(be, "reports", "*.log")), key=os.path.getmtime)[-1:]
    for f in newest:
        if time.time() - os.path.getmtime(f) < 900:
            print(f"    newest log {os.path.relpath(f, be)}:")
            for l in tail(f): print(f"      {l[:150]}")
done = sorted((r for r in runs.values() if "rc" in r), key=lambda r: r["at"])[-6:]
if done:
    print("\nRECENT")
    for r in reversed(done):
        print(f"  {'✓' if r['rc'] == 0 else '✗ exit ' + str(r['rc'])}  {r['name']:22} ended {r['at'][11:16]}")
# test runs' cost so far (eval_questions.py writes a jsonl as it goes)
ev = sorted(glob.glob(os.path.join(be, "reports", "eval_*.jsonl")), key=os.path.getmtime)[-1:]
for f in ev:
    if time.time() - os.path.getmtime(f) < 3600:
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        res = [x for x in rows if "run" not in x]
        cost = sum(x.get("cost_usd") or 0 for x in res)
        print(f"\nTEST RUN {os.path.basename(f)}: {len(res)} questions so far, {sum(x['passed'] for x in res)} passed, ${cost:.2f}"
              + ("  (finished)" if any("run" in x for x in rows) else ""))
PY
  echo; echo "DATABASE (local maia-db)"
  podman --connection maia exec maia-db-local psql -U postgres -d maia -Atc "
    SELECT '  reorder: ' || phase || ', indexes rebuilt ' || index_rebuild_count || ', ' || to_char(now() - a.query_start, 'HH24:MI:SS')
      FROM pg_stat_progress_cluster p JOIN pg_stat_activity a USING (pid)
    UNION ALL
    SELECT '  index build: ' || coalesce(phase, '') || ', ' || to_char(now() - a.query_start, 'HH24:MI:SS')
      FROM pg_stat_progress_create_index p JOIN pg_stat_activity a USING (pid)
    UNION ALL
    SELECT '  query ' || to_char(now() - query_start, 'MI:SS') || ': ' || left(regexp_replace(query, '\s+', ' ', 'g'), 110)
      FROM pg_stat_activity WHERE datname IN ('maia', 'maia_test') AND state = 'active' AND pid <> pg_backend_pid()
       AND now() - query_start > interval '5 seconds' AND query NOT ILIKE 'CLUSTER%'" 2>/dev/null | sed '/^$/d' | head -8 || true
  [ -z "$(podman --connection maia exec maia-db-local psql -U postgres -d maia -Atc "SELECT 1 FROM pg_stat_activity WHERE datname IN ('maia','maia_test') AND state='active' AND pid <> pg_backend_pid() AND now()-query_start > interval '5 seconds'" 2>/dev/null)" ] && echo "  nothing running longer than 5 s"
}
if [ "${1:-}" = "--once" ]; then show; exit; fi
while true; do show; sleep 5; done
