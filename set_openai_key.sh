#!/bin/bash
# Switch MAIA to another OpenAI API key (3 Dec 2026), without typing or printing it. Two keys, two OpenAI projects with their
# own budgets: the testing key on this Mac (evals, banks, local runs), the live key for the users' questions only.
#   1. Copy the key (sk-...) in the OpenAI dashboard.
#   2. bash set_openai_key.sh            this Mac only: every maia-be*/.env gets it (the previous one kept as OPENAI_API_KEY_PREVIOUS)
#      bash set_openai_key.sh --live     live only: a new version of the secret maia-openai-api-key + a new maia-be revision
# The key is read from the clipboard (waits up to 2 min for one to be copied), checked with a 1-token call (about $0.00001)
# so a key without credit is never put in place, and never echoed. Switching back: run it again with the old key copied.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"                      # the maia folder: maia-be (prod), maia-be-dev, ...
PY="$ROOT/.venv/bin/python"
PROJECT=research-tool-pro1 SERVICE=maia-be REGION=asia-southeast1 SECRET=maia-openai-api-key
LIVE=0; [ "${1:-}" = "--live" ] && LIVE=1

looks_like_key() { [[ "$1" =~ ^sk-[A-Za-z0-9_-]{20,}$ ]]; }
KEY="$(pbpaste | tr -d '[:space:]')"
if ! looks_like_key "$KEY"; then
  echo "Copy the new OpenAI key (sk-...) now: waiting up to 2 minutes for it on the clipboard..."
  for _ in $(seq 60); do
    sleep 2; KEY="$(pbpaste | tr -d '[:space:]')"
    looks_like_key "$KEY" && break
  done
fi
looks_like_key "$KEY" || { echo "No key on the clipboard: nothing changed."; exit 1; }
echo "Key found (ending ...${KEY: -4})."

# the key must work and have credit before anything changes
MODEL="$(grep -h '^OPENAI_ROUTER_MODEL=' "$HERE/.env" 2>/dev/null | head -1 | cut -d= -f2- | tr -d "\"'")"
KEY="$KEY" MODEL="$MODEL" "$PY" - <<'EOF'
import os, sys
from openai import OpenAI
try:
    r = OpenAI(api_key=os.environ["KEY"]).chat.completions.with_raw_response.create(
        model=os.environ["MODEL"] or "gpt-4o-mini", messages=[{"role": "user", "content": "ok"}], max_completion_tokens=5)
except Exception as e:
    msg = str(e)
    why = "it has no credit yet (top it up first)" if "quota" in msg or "credits" in msg else \
          "OpenAI does not accept it" if "401" in msg or "invalid_api_key" in msg else msg[:120]
    sys.exit(f"The key does not work: {why}. Nothing changed.")
print(f"The key works and has credit (OpenAI project {r.headers.get('openai-project', '?')}).")
EOF

if [ "$LIVE" = 0 ]; then
# this Mac: every maia-be*/.env
for ENV in "$ROOT"/maia-be*/.env; do
  KEY="$KEY" "$PY" - "$ENV" <<'EOF'
import os, sys
p, key = sys.argv[1], os.environ["KEY"]
lines = open(p, encoding="utf-8").read().splitlines()
old = next((l.split("=", 1)[1].strip().strip("\"'") for l in lines if l.startswith("OPENAI_API_KEY=")), "")
if old == key:
    print(f"{p}: already this key"); sys.exit()
out = [l for l in lines if not l.startswith(("OPENAI_API_KEY=", "OPENAI_API_KEY_PREVIOUS="))]
out.append(f"OPENAI_API_KEY={key}")
if old:
    out.append(f"OPENAI_API_KEY_PREVIOUS={old}")
open(p, "w", encoding="utf-8").write("\n".join(out) + "\n")
os.chmod(p, 0o600)
print(f"{p}: new key in place" + (" (the previous one kept as OPENAI_API_KEY_PREVIOUS)" if old else ""))
EOF
done
echo "Live MAIA unchanged (--live switches only live)."
else
  printf '%s' "$KEY" | gcloud secrets versions add "$SECRET" --project "$PROJECT" --data-file=- >/dev/null
  echo "Secret $SECRET: new version added (earlier versions kept)."
  gcloud run services update "$SERVICE" --project "$PROJECT" --region "$REGION" \
    --update-secrets "OPENAI_API_KEY=$SECRET:latest" --quiet >/dev/null
  echo "Live $SERVICE: new revision serving with the new key. The keys on this Mac are unchanged."
fi
