#!/usr/bin/env bash
# Deploy the website service and the two analysis jobs to Cloud Run.
# Account: root@kannanindustrials.com
# Usage, from the repo root, after `gcloud auth login`:
#   ./deploy/gcp/deploy.sh
set -euo pipefail

ACCOUNT="${BIOUMBRELLA_GCP_ACCOUNT:-root@kannanindustrials.com}"
REGION="${BIOUMBRELLA_GCP_REGION:-us-central1}"
SERVICE="${BIOUMBRELLA_GCP_SERVICE:-bioumbrella}"
REPO="${BIOUMBRELLA_GCP_REPO:-bioumbrella}"

if ! command -v gcloud >/dev/null 2>&1; then
  echo "Install the Google Cloud SDK, then run: gcloud auth login ${ACCOUNT}" >&2
  exit 1
fi

ACTIVE="$(gcloud auth list --filter="account:${ACCOUNT}" --format='value(account)' || true)"
if [[ "${ACTIVE}" != "${ACCOUNT}" ]]; then
  echo "Sign in as ${ACCOUNT}:" >&2
  echo "  gcloud auth login ${ACCOUNT}" >&2
  exit 1
fi
gcloud config set account "${ACCOUNT}"

PROJECT="${BIOUMBRELLA_GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "${PROJECT}" || "${PROJECT}" == "(unset)" ]]; then
  echo "Set the GCP project owned by ${ACCOUNT}:" >&2
  echo "  gcloud config set project YOUR_PROJECT_ID" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT}"

echo "Project ${PROJECT}, region ${REGION}, account ${ACCOUNT}"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com --project "${PROJECT}"

if ! gcloud artifacts repositories describe "${REPO}" --location "${REGION}" --project "${PROJECT}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${REPO}" \
    --repository-format docker \
    --location "${REGION}" \
    --project "${PROJECT}" \
    --description "Bio Umbrella research images"
fi

IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/bioumbrella:latest"
WEB_IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/bioumbrella-web:latest"

gcloud builds submit --project "${PROJECT}" \
  --config deploy/gcp/cloudbuild.web.yaml \
  --substitutions "_IMAGE=${WEB_IMAGE}" .

gcloud builds submit --project "${PROJECT}" --tag "${IMAGE}" .

# Website: public research demo. 1 vCPU is enough to serve the snapshot.
gcloud run deploy "${SERVICE}" \
  --project "${PROJECT}" \
  --region "${REGION}" \
  --image "${WEB_IMAGE}" \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 1 \
  --memory 512Mi \
  --timeout 60 \
  --max-instances 2

# Analysis jobs use 8 vCPUs. There is no Apple GPU in Cloud Run.
for JOB in liver smoke; do
  if [[ "${JOB}" == "liver" ]]; then
    CONFIG="config/liver_transplant.yaml"
  else
    CONFIG="config/smoke_gse89632.yaml"
  fi
  gcloud run jobs deploy "bioumbrella-${JOB}" \
    --project "${PROJECT}" \
    --region "${REGION}" \
    --image "${IMAGE}" \
    --command python \
    --args "-m,bioumbrella,run,--config,${CONFIG}" \
    --cpu 8 \
    --memory 16Gi \
    --task-timeout 3600 \
    --max-retries 0
done

URL="$(gcloud run services describe "${SERVICE}" --project "${PROJECT}" --region "${REGION}" --format='value(status.url)')"
echo "Website: ${URL}"
echo "Rerun the liver cohort: gcloud run jobs execute bioumbrella-liver --region ${REGION} --project ${PROJECT}"
echo "Rerun the smoke cohort: gcloud run jobs execute bioumbrella-smoke --region ${REGION} --project ${PROJECT}"
