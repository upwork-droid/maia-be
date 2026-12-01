#!/bin/bash
# The filter guarantee before every deploy, free (no AI calls), as KAI's check_scope.sh: the offline tests (every path x every filter,
# the dashboard's numbers, the EU filters, the store), the login tests (incl. forged X-Auth-* headers), then the retrieval snapshot
# replay against its baseline (0 gate drops, 0 items outside the filters) once a baseline exists. Exit 1 on any failure. The tests
# stub every AI call (router, embedding, answer, checks).
# Needs the local maia-db with the 5-MEP test data (maia_test, see README "Tests"). Used by deploy_cloudrun.sh.
cd "$(dirname "$0")" || exit 1
PY=../.venv/bin/python
T=$(date +%Y%m%d_%H%M%S); mkdir -p reports
$PY -m pytest tests/test_store.py tests/test_eu_filters.py tests/test_pipeline.py tests/test_offline.py tests/test_api_login.py tests/test_router_schema.py tests/test_router_principles.py -q -p no:cacheprovider \
  > "reports/check_scope_$T.log" 2>&1
LAST=$(tail -1 "reports/check_scope_$T.log"); echo "offline: $LAST"
case "$LAST" in *failed*|*error*|"") echo "FAILED: offline tests (reports/check_scope_$T.log)"; exit 1;; esac
LAST=$($PY tests/test_auth.py 2>/dev/null | tail -1); echo "login: $LAST"
case "$LAST" in *" 0 failed"*) ;; *) echo "FAILED: login tests"; exit 1;; esac
if [ -f retrieval_snapshot.py ] && [ -f reports/snap_base.json ]; then
  $PY retrieval_snapshot.py replay --out "reports/snap_scope_$T.json" > "reports/snap_scope_$T.log" 2>&1 || { echo "FAILED: snapshot replay (reports/snap_scope_$T.log)"; exit 1; }
  if grep -qE "added after the baseline|from an old baseline" "reports/snap_scope_$T.log"; then
    grep -E "added after the baseline|from an old baseline" "reports/snap_scope_$T.log"
    echo "FAILED: the baseline is out of date. Record a new one (router calls on OpenAI, cost printed first):"
    echo "  cd maia-be && ../.venv/bin/python retrieval_snapshot.py record --out reports/snap_base.json"
    exit 1
  fi
  D=$($PY retrieval_snapshot.py diff reports/snap_base.json "reports/snap_scope_$T.json" 2>/dev/null)
  printf '%s\n' "$D" | grep -E "gate drops|scope violations"
  printf '%s' "$D" | grep -q "gate drops in the second snapshot: 0 items" || { echo "FAILED: the gate dropped material: a path ignores the scope"; exit 1; }
  printf '%s' "$D" | grep -qE "^scope violations: [0-9]+ -> 0$" || { echo "FAILED: material outside the filters"; exit 1; }
else
  echo "snapshot: no baseline yet (reports/snap_base.json): replay skipped"
fi
echo "filter checks passed"
