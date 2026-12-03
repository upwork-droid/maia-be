# maia-be: working standards

These hold for every change. Several are enforced by code (marked); the rest are judgement.

## Design
1. **One owner per decision.** Each decision is made in one place that every path uses: filters in `app/scope.py` (the gate
   drops and counts anything outside the scope); the router's decisions in their stage (who / material / kind of answer /
   limits). Never fix one path or one wording on its own.
2. **The router reads meaning; code checks facts and limits.** The AI returns what the question means (KAI's principle);
   code checks it against the data and the limits. No word rules: a new word pattern for one wording is a patch.
   *Enforced:* `tests/test_router_principles.py` + `router_budget.json` (run by check_scope.sh before every deploy); a hook
   stops Claude adding one or raising the budget. Only the user raises the budget, by hand.
3. **The second bug of a kind is a design bug.** At the second misread wording, filter not honoured, etc.: name the pattern
   and fix the owning design/data contract. Do not substitute wording rules, repeated prompt patches or filter-clearing
   exceptions for a needed design change. A temporary stopgap requires the user's explicit request and must be labelled.
4. **No silent half-answers.** Every ask in a question gets material, or the answer says what it couldn't cover.

## Tests and measurement
5. Expected values come from the data (SQL), never from the code under test; numbers are never written into tests.
6. Accuracy is measured on questions the code was not tuned on, not only on test sets whose failures were fixed.
7. `dashboard_check.py` is the measure for numbers: the dashboard is the ground truth. Never edit it to pass.
8. No real MEP names in app code (`test_no_member_names_in_the_code`): use made-up names in comments and tests.

## Data
9. Loads into maia-db are deltas (`maia_ingest --delta`; Cloud SQL: `maia-db/update_cloud.sh`): unchanged rows are never
   rewritten and keep their vectors; say how many rows change before writing.

## Working with the user
10. State the cost and which account (OpenAI researchtoolpro, or ICA, free) before any paid run.
11. Every long run goes through `run.sh <name> …`, so `watch_runs.sh` shows it.
12. The user branches, commits and pushes; hand over the commands. No Co-Authored-By or "Generated with" lines.
