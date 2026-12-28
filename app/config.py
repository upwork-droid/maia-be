"""Runtime settings, all from environment variables (Cloud Run: --set-env-vars / --set-secrets; locally: maia-be/.env)."""
import os
import re

from . import shared  # noqa: F401  (loads maia-be/.env)

# where the question log is kept when USAGE_DIR isn't set (Cloud Run: USAGE_DIR = the private bucket's folder)
DATA = os.environ.get("MAIA_DATA") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# maia-db, read only: maia_read's connection (Cloud Run: a secret; locally: maia-be/.env), e.g.
# postgresql://maia_read:...@localhost:5433/maia. The API reads the views in schema api (maia-db migration 008).
DATABASE_URL = os.environ.get("MAIA_DATABASE_URL", "")
# vector search: candidates the index looks at (and, for comments without a member filter, re-ranked exactly) per query
VECTOR_CANDIDATES = int(os.environ.get("VECTOR_CANDIDATES", "400"))
PRE_CANDIDATES = int(os.environ.get("PRE_CANDIDATES", "20000"))   # comments: nearest from the index before a broad filter (store.Collection.query)
# comments: a member filter with at most this many comments in scope is ranked exactly, a bigger one through the binary index.
# Measured 27 Nov (12M comments): exact 0.3 s for 5k, 3.8 s for 227k, 17.5 s for 1.4M, 42 s for 4.8M; the index 0.6-0.7 s for
# 1.4M-4.8M with the same best results, but 8.8 s for 227k (a filter that narrow makes it scan on and on)
EXACT_MAX_ROWS = int(os.environ.get("EXACT_MAX_ROWS", "300000"))

# Chat model for the router + answers: OpenAI, with OPENAI_API_KEY.
CHAT_MODEL = os.environ.get("CHAT_MODEL") or os.environ.get("OPENAI_CHAT_MODEL", "")
ROUTER_MODEL = os.environ.get("ROUTER_MODEL") or os.environ.get("OPENAI_ROUTER_MODEL") or CHAT_MODEL
REASONING_EFFORT = os.environ.get("OPENAI_REASONING_EFFORT", "")         # e.g. "low" for gpt-5.x models; empty = model default
ROUTER_REASONING_EFFORT = os.environ.get("OPENAI_ROUTER_REASONING_EFFORT", REASONING_EFFORT)
OPENAI_TIMEOUT = float(os.environ.get("OPENAI_TIMEOUT", "50"))          # one stuck call: cut, retried by the client
# a time limit per kind of model call, where its usual time is known (7 Dec 2026): one stuck reply used to wait the whole
# OPENAI_TIMEOUT. The first reading ("route"): 594 readings in the saved runs, median 3.5 s, 99.9% under 10.2 s, one at 56.8 s
# (c-brief-02, 4 Dec: a 50 s wait, then a normal 5 s retry, and every part skipped for lack of time). Cut at 15 s, retried once by
# its caller (router.route): a stuck reading costs about 16 s, not 50. Calls without a limit here keep OPENAI_TIMEOUT.
CALL_TIMEOUT_S = {"route": float(os.environ.get("MAIA_ROUTE_TIMEOUT_S", "15")),
                  # which asks a question's period, platforms and stance belong to (skills/complex/skill.ask_conditions): a small call; on a
                  # cut, every ask takes the question's conditions
                  "ask_conditions": float(os.environ.get("MAIA_ASK_CONDITIONS_TIMEOUT_S", "15"))}

TOP_K_CARDS = 12
TOP_K_COMMENTS = 14
MAX_PER_THEME = 2
MAX_PER_MEMBER = 4
# drop hits more than this much worse (cosine distance) than the best hit of the same collection. Measured on the real index:
# relevant hits ~0.34-0.55, off-topic ones >= 0.63; 0.15 keeps borderline matches too (broader answers) and still cuts the filler
RELEVANCE_MARGIN = float(os.environ.get("RELEVANCE_MARGIN", "0.15"))
# extra passages on fact / counting questions (answered from SQL) must also be at most this far from the question: the top of the
# relevant band measured on the real index, so "what did the web search find on X" doesn't drag in X's comments
EXTRA_MAX_DISTANCE = float(os.environ.get("EXTRA_MAX_DISTANCE", "0.55"))
# topic overview (a question with a topic): ALL comments / card points that contain the topic's words (English text or Japanese
# original) + everything this close in meaning. Measured on "second capital" (227 known comments): <= 0.45 adds paraphrases with
# few false hits; 0.55 adds more noise than topic. The answer model gets up to TOPIC_MAX_COMMENTS of them (exact counts for all).
TOPIC_MAX_DISTANCE = float(os.environ.get("TOPIC_MAX_DISTANCE", "0.45"))
TOPIC_SIM_N = int(os.environ.get("TOPIC_SIM_N", "400"))
# comment tags (S specific, P short support, C short criticism, O other): ORDERING only, never counted. A specific comment goes
# ahead of a short generic one ("Bravo!", "Resign!") unless the generic one is at least this much closer to the question
SPECIFIC_FIRST = float(os.environ.get("SPECIFIC_FIRST", "0.03"))
TOPIC_MAX_COMMENTS = int(os.environ.get("TOPIC_MAX_COMMENTS", "300"))
TOPIC_COMMENT_CHARS = 700
# relevance check: the router model reads every topic candidate and keeps only those really about the topic (drops cheers / emoji,
# idioms and metaphors, zodiac symbolism, other senses of the word). Batches run in parallel.
TOPIC_JUDGE = os.environ.get("TOPIC_JUDGE", "1") != "0"
# live fact check of every answer against its material (app/verify.py): on unless VERIFY=0; the router model at low effort;
# time-boxed so a slow check never holds an answer back
VERIFY = os.environ.get("VERIFY", "1") != "0"
VERIFY_MODEL = os.environ.get("VERIFY_MODEL") or ROUTER_MODEL
VERIFY_EFFORT = os.environ.get("VERIFY_EFFORT", "low")
VERIFY_BUDGET_S = float(os.environ.get("VERIFY_BUDGET_S", "12"))
TOPIC_JUDGE_BATCH = 40
# (2 Dec 2026, speed: a broad topic's 3,000 candidates are 75-80 batches of 40; at 20 at once that was 4 waves, ~6-15 s before the
# answer began. All at once (80) is one wave: 3.4 s for 3,150 candidates, none left unchecked, no failed call, the same cost. A
# cap of 1,200 was as fast but checked less than half: the MEPs with fewer-liked comments fell out of the sources)
TOPIC_JUDGE_PARALLEL = int(os.environ.get("TOPIC_JUDGE_PARALLEL", "80"))   # relevance-check calls at once (was 20, before that 6)
TOPIC_MAX_CANDIDATES = int(os.environ.get("TOPIC_MAX_CANDIDATES", "3000"))   # was 1200 before 30 Nov; above it the most-liked are
#                                                                              checked and the on-topic count is an estimate (topic_overview)
TOPIC_RANDOM_SAMPLE = int(os.environ.get("TOPIC_RANDOM_SAMPLE", "500"))   # of those, drawn at random (fair estimate)
# a long or strategic question in parts (app/parts.py): from how many words it is split, and the time after which no part starts
# (no part or plan step starts after PARTS_START_BY_S: see REQUEST_LIMIT_S)
# who may use MAIA (30 Nov 2026): dashboard roles, comma-separated. Empty = everyone with a dashboard login. While MAIA is
# closed (before and around the 2 Dec demo) it is "eu-admin": the dashboard stays open to all, the MAIA tab and the chat only
# to the admins. Since 2 Dec 2026 (deploy default "eu-admin eu-maia"): the admins and the accounts with MAIA's own role eu-maia
# (hosting/auth0/users.py add … --maia, or maia … --on). Opening it to every dashboard user: MAIA_ROLES="eu-admin eu-user eu-maia"
# (roles separated by commas, semicolons or spaces: Cloud Run's --set-env-vars splits on commas, so "eu-admin eu-user" there;
# opening MAIA to everyone with a dashboard login: gcloud run services update maia-be --remove-env-vars MAIA_ROLES)
MAIA_ROLES = frozenset(r.lower() for r in re.split(r"[,;\s]+", os.environ.get("MAIA_ROLES", "")) if r)
PARTS_WORDS_MIN = int(os.environ.get("PARTS_WORDS_MIN", "35"))
# the request's time limit: Cloud Run cuts it there (deploy_cloudrun.sh sets both from one number). A step started late must still
# finish, and the answer still be written, inside it: no part or plan step starts after REQUEST_LIMIT_S - ANSWER_WRITE_S - STEP_MAX_S
# (9 Dec 2026: was a fixed 60 s, set for the old 90 s limit and never raised when the limit became 300 s on 4 Dec; the comment
# searches of a long question were skipped "for lack of time" with 4 minutes left. Measured in the 9 Dec runs: writing the
# answer at most 91 s (a 373-name list), one step at most 41 s; each allowance has room above that)
REQUEST_LIMIT_S = float(os.environ.get("MAIA_REQUEST_LIMIT_S", "300"))
ANSWER_WRITE_S = float(os.environ.get("MAIA_ANSWER_WRITE_S", "120"))
STEP_MAX_S = float(os.environ.get("MAIA_STEP_MAX_S", "60"))
PARTS_START_BY_S = float(os.environ.get("PARTS_START_BY_S") or REQUEST_LIMIT_S - ANSWER_WRITE_S - STEP_MAX_S)
# a question with several asks goes through plan-check-run (complex mode, app/skills/complex/) instead of parts: ON (4 Dec 2026, after the complex set
# went 25/30 -> 28/30 with every group right). MAIA_TOOL_LOOP=0 turns it off; parts stay only as the fallback when planning fails
TOOL_LOOP = os.environ.get("MAIA_TOOL_LOOP", "1") == "1"
TOPIC_JUDGE_BUDGET_S = float(os.environ.get("TOPIC_JUDGE_BUDGET_S", "30"))   # relevance check time limit (was 25): inside one step (STEP_MAX_S)
MAX_QUESTION_CHARS = 4000   # (was 1000: a long brief was refused outright; long questions are searched in parts, 3 Dec 2026)
# no limit on a conversation's turns (was 12, before that 6): older turns come as compact memories within a size budget (app/memory.py)
# the answer model's token allowance (thinking included): far above any real answer, since answers have no length cap (the user,
# 4 Dec 2026: every ask with the whole info; the panel folds a long one behind "Show the rest"). Reached, the answer says it is cut
# off (answer.cut_reason), never silently. Was 4000 for the 700-word rule (27 Nov)
ANSWER_MAX_TOKENS = int(os.environ.get("ANSWER_MAX_TOKENS", "16000"))
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "20"))


# USD per 1M tokens (input, cached input, output), for the cost columns of eval_questions.py / compare_runs.py only.
# Published OpenAI prices, Oct 2026 (check https://openai.com/api/pricing); cached input is assumed at 10% of input where not
# published. A model missing here shows its tokens but no cost.
PRICES = {
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.1-sol": (2.00, 0.20, 10.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
}


def cost_usd(usage):
    """{model: {input, cached, output}} -> USD (None when a model has no price)."""
    total = 0.0
    for m, u in (usage or {}).items():
        p = PRICES.get(m)
        if not p:
            return None
        total += ((u["input"] - u["cached"]) * p[0] + u["cached"] * p[1] + u["output"] * p[2]) / 1e6
    return round(total, 4)
