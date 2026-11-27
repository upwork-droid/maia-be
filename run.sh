#!/bin/bash
# Every long MAIA run (test runs, checks, vectors, loads, the reorder) goes through here, so watch_runs.sh shows it while it runs:
# a name, its log, when it started and ended, and how it ended. Registry and logs: ~/.cache/maia/runs (not in git).
#   bash run.sh <name> <command...>          e.g. bash run.sh eval ../.venv/bin/python -u eval_questions.py
set -u
NAME="${1:?give the run a name}"; shift
DIR="$HOME/.cache/maia/runs"; mkdir -p "$DIR"
ID="$(date +%Y%m%d_%H%M%S)_$NAME"; LOG="$DIR/$ID.log"
printf '{"id":"%s","name":"%s","event":"start","at":"%s","pid":%s,"cwd":"%s","log":"%s"}\n' "$ID" "$NAME" "$(date +%FT%T)" "$$" "$PWD" "$LOG" >> "$DIR/runs.jsonl"
"$@" > "$LOG" 2>&1
RC=$?
printf '{"id":"%s","name":"%s","event":"end","at":"%s","rc":%s}\n' "$ID" "$NAME" "$(date +%FT%T)" "$RC" >> "$DIR/runs.jsonl"
exit $RC
