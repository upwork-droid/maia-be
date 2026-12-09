#!/bin/bash
# Build maia-be and deploy it to Cloud Run (plan section 5): its own service, INTERNAL ingress (only the EU dashboard reaches it,
# through the private network), 0 instances when idle, maia-db over Cloud SQL's private IP, the login cookie checked here too.
# Usage (from maia-be):  bash deploy_cloudrun.sh [PROJECT_ID] [SERVICE_NAME] [REGION]
#   defaults: research-tool-pro1, maia-be, asia-southeast1 (Singapore, next to the dashboard and maia-db)
# Needs: gcloud installed and logged in. Docker is NOT needed locally: Cloud Build builds the image from ./Dockerfile.
# Optional: CHAT_MODEL / ROUTER_MODEL / REASONING_EFFORT / ROUTER_REASONING_EFFORT (default KAI's: gpt-6.1-sol, gpt-6-luna, low,
#   none), MIN_INSTANCES (default 0: the first question after a quiet spell waits ~20 s; 1 costs ~$60-90 a month), NETWORK / SUBNET
#   (default "dashboard-vpc", made ready by maia-db/cloud_setup.sh), VERSION=v1.0 (names the revision and prints the git tag command).
# Secrets (Secret Manager, read at start-up; the script stops and prints how to make any that is missing):
#   maia-openai-api-key   the OpenAI key MAIA's questions are paid from (researchtoolpro)
#   maia-read-url         maia_read's connection, postgresql://maia_read:<password>@<Cloud SQL private IP>:5432/maia
#   eu-session-secret     the EU dashboard's own session secret: maia-be checks the dashboard's login cookie with it
# Every one-time setup (bucket, network, secrets) is checked first: nothing is deployed until all are in place.
set -euo pipefail
PROJECT="${1:-research-tool-pro1}"
SERVICE="${2:-maia-be}"
REGION="${3:-asia-southeast1}"
CHAT_MODEL="${CHAT_MODEL:-gpt-6.1-sol}"
ROUTER_MODEL="${ROUTER_MODEL:-gpt-6-luna}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
ROUTER_REASONING_EFFORT="${ROUTER_REASONING_EFFORT:-none}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
# 2 GB (1 Dec 2026: set by hand on the console; 1 GB here put it back at every deploy)
NETWORK="${NETWORK:-dashboard-vpc}"
SUBNET="${SUBNET:-dashboard-vpc}"
HERE="$(cd "$(dirname "$0")" && pwd)"

# ---- what goes live must be in git, so every live revision can be traced to its code
SHIPPED="Dockerfile .gcloudignore .dockerignore requirements.txt app deploy_cloudrun.sh"
DIRTY="$(cd "$HERE" && git status --porcelain -- $SHIPPED)"
if [ -n "$DIRTY" ] && [ "${ALLOW_UNCOMMITTED:-}" != "1" ]; then
  echo "Uncommitted changes in files that go into the image. Commit them first (nothing was deployed):"
  echo "$DIRTY"
  echo "(ALLOW_UNCOMMITTED=1 deploys anyway: only for an emergency fix, and commit it straight after)"
  exit 1
fi
COMMIT="$(git -C "$HERE" rev-parse --short HEAD)"
[ -n "$DIRTY" ] && COMMIT="$COMMIT-uncommitted"
VERSION="${VERSION:-}"
REVISION_ARGS=""
if [ -n "$VERSION" ]; then
  [[ "$VERSION" =~ ^v[0-9]+(\.[0-9]+){1,2}$ ]] || { echo "VERSION must look like v1.0 or v1.0.1 (nothing was deployed)"; exit 1; }
  git -C "$HERE" rev-parse -q --verify "refs/tags/$VERSION" >/dev/null && { echo "Tag $VERSION already exists: give the next version (nothing was deployed)"; exit 1; }
  REVISION_ARGS="--revision-suffix=$(printf '%s' "$VERSION" | tr . -)-${COMMIT%%-*}"
fi

# ---- no deploy with a filter leak or numbers that differ from the dashboard (free, no AI calls)
bash "$HERE/check_scope.sh" || { echo "Stopped: the filter and dashboard checks failed. Nothing was deployed."; exit 1; }

gcloud config set project "$PROJECT" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com \
  sqladmin.googleapis.com compute.googleapis.com >/dev/null
NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
SA="$NUMBER-compute@developer.gserviceaccount.com"   # the service's identity (as the dashboard's): reads its secrets, writes the log
MISSING=0
need() { echo; echo "MISSING: $1"; shift; for c in "$@"; do echo "  $c"; done; MISSING=1; }

# ---- secrets
for S in maia-openai-api-key maia-read-url eu-session-secret; do
  if ! gcloud secrets describe "$S" --project "$PROJECT" >/dev/null 2>&1; then
    case "$S" in
      maia-openai-api-key) need "secret $S" "printf '%s' \"\$OPENAI_API_KEY\" | gcloud secrets create $S --project $PROJECT --data-file=-   (the researchtoolpro key)";;
      maia-read-url) need "secret $S (after maia-db's Cloud SQL instance exists)" "printf '%s' 'postgresql://maia_read:<password>@<private IP>:5432/maia' | gcloud secrets create $S --project $PROJECT --data-file=-";;
      *) need "secret $S (the EU dashboard's: made by hosting/auth0/provision.py --store-prod-secrets $PROJECT)";;
    esac
  elif ! gcloud secrets get-iam-policy "$S" --project "$PROJECT" --format=json 2>/dev/null | grep -q "serviceAccount:$SA"; then
    need "read access to secret $S" "gcloud secrets add-iam-policy-binding $S --project $PROJECT --member=serviceAccount:$SA --role=roles/secretmanager.secretAccessor"
  fi
done

# ---- what people ask and their reports: one file per record in a private bucket, mounted as a folder (app/usage_store.py)
USAGE_BUCKET="${USAGE_BUCKET:-$PROJECT-maia-usage}"
if [ "$(gcloud storage buckets describe "gs://$USAGE_BUCKET" --format='value(public_access_prevention)' 2>/dev/null)" != "enforced" ]; then
  need "the private bucket for the question log" \
    "gcloud storage buckets create gs://$USAGE_BUCKET --location=$REGION --uniform-bucket-level-access --public-access-prevention" \
    "gcloud storage buckets add-iam-policy-binding gs://$USAGE_BUCKET --member=serviceAccount:$SA --role=roles/storage.objectUser"
fi

# ---- the private network: maia-be reaches Cloud SQL's private IP through it; the dashboard reaches maia-be (internal ingress)
# through it, which needs Private Google Access on the subnet (run.app addresses over Google's network, not the internet)
PGA="$(gcloud compute networks subnets describe "$SUBNET" --region "$REGION" --format='value(privateIpGoogleAccess)' 2>/dev/null || true)"
if [ -z "$PGA" ]; then
  need "subnet $SUBNET in $REGION (network $NETWORK)" "gcloud compute networks subnets list --network $NETWORK   (or set NETWORK= / SUBNET=)"
elif [ "$PGA" != "True" ]; then
  need "Private Google Access on subnet $SUBNET (the dashboard reaches maia-be's internal address through it)" \
    "gcloud compute networks subnets update $SUBNET --region $REGION --enable-private-ip-google-access"
fi
[ "$MISSING" = 1 ] && { echo; echo "Nothing was deployed: run the commands above once, then this script again."; exit 1; }

MODEL_ENV="OPENAI_CHAT_MODEL=$CHAT_MODEL,OPENAI_ROUTER_MODEL=$ROUTER_MODEL,OPENAI_REASONING_EFFORT=$REASONING_EFFORT,OPENAI_ROUTER_REASONING_EFFORT=$ROUTER_REASONING_EFFORT"
# one request limit: Cloud Run cuts the request there, and maia-be plans its steps inside it (config.REQUEST_LIMIT_S)
REQUEST_LIMIT_S="${REQUEST_LIMIT_S:-300}"
ENV_VARS="$MODEL_ENV,MAIA_REQUEST_LIMIT_S=$REQUEST_LIMIT_S,MAIA_REQUIRE_LOGIN=1,MAIA_ROLES=${MAIA_ROLES-eu-admin eu-maia},USAGE_DIR=/opt/maia/usage,USAGE_REQUIRE_MOUNT=1,MAIA_COMMIT=$COMMIT,MAIA_VERSION=${VERSION:-untagged}"
SECRETS="OPENAI_API_KEY=maia-openai-api-key:latest,MAIA_DATABASE_URL=maia-read-url:latest,SESSION_SECRET=eu-session-secret:latest"

echo "Building and deploying $HERE to Cloud Run service '$SERVICE' in $REGION (internal only; answers $CHAT_MODEL, router $ROUTER_MODEL) ..."
gcloud run deploy "$SERVICE" \
  --source "$HERE" \
  --region "$REGION" \
  --ingress internal \
  --allow-unauthenticated \
  --network "$NETWORK" --subnet "$SUBNET" --vpc-egress private-ranges-only \
  --set-env-vars "$ENV_VARS" \
  --set-secrets "$SECRETS" \
  --add-volume "name=maia-usage,type=cloud-storage,bucket=$USAGE_BUCKET" --add-volume-mount "volume=maia-usage,mount-path=/opt/maia/usage" \
  --port 8080 \
  `# no index in memory (it is in Cloud SQL): 2 GB (MEMORY); at most 10 questions per instance, so a busy moment starts a second one` \
  --memory "${MEMORY:-2Gi}" --cpu 1 --concurrency 10 \
  `# 300 s: answers have no length cap (4 Dec 2026), so a long brief can stream past 120 s; billed only for the time used` \
  --timeout "$REQUEST_LIMIT_S" \
  --min-instances "$MIN_INSTANCES" --max-instances 3 \
  $REVISION_ARGS
# --allow-unauthenticated with --ingress internal: no Google sign-in in front (nginx can't make one), but only requests from inside
# the project's network get through, and every /api/ call still needs the dashboard's login cookie (app/main.py who_from_cookie).

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
REVISION="$(gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.latestReadyRevisionName)')"
echo
echo "Live: $REVISION (commit $COMMIT, version ${VERSION:-untagged}) at $URL (internal only)"
echo "Point the EU dashboard at it (its deploy adds the private network for you):"
echo "  MAIA_BE_URL=$URL AUTH0_DOMAIN=... AUTH0_CLIENT_ID=... bash EU_TPD_dashboard/hosting/deploy_cloudrun.sh"
if [ -n "$VERSION" ]; then
  echo "Tag the commit so this version can be found later:"
  echo "  git tag -a $VERSION ${COMMIT%%-*} -m \"Live as $REVISION\" && git push origin $VERSION"
fi
