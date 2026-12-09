# Deployment & Operations Guide (`ndc-manifesto-bot`)

This directory documents production deployment of `ndc-manifesto-bot` to **Google Cloud Run** (`service.yaml`) and automated Gemini/Vertex Context Cache rotation via **Google Cloud Scheduler** (`deploy/cloud-scheduler.yaml`).

---

## 1. Prerequisites

Set your project and region variables:

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"
export REPO="ndc-manifesto-bot"
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/ndc-manifesto-bot:latest"
export SA_NAME="ndc-manifesto-bot-sa"
export SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
```

Enable required Google Cloud APIs:

```bash
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  secretmanager.googleapis.com \
  aiplatform.googleapis.com \
  cloudscheduler.googleapis.com \
  --project="${PROJECT_ID}"
```

Create the Artifact Registry repository and dedicated Cloud Run runtime service account:

```bash
gcloud artifacts repositories create "${REPO}" \
  --repository-format=docker \
  --location="${REGION}" \
  --project="${PROJECT_ID}"

gcloud iam service-accounts create "${SA_NAME}" \
  --display-name="NDC Manifesto Bot Cloud Run SA" \
  --project="${PROJECT_ID}"

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/secretmanager.secretAccessor"

gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/aiplatform.user"
```

---

## 2. Provision Secret Manager Secrets

`service.yaml` binds the following secrets via `secretKeyRef` (`key: latest`):

| Environment Variable | Secret Manager Secret Name |
| --- | --- |
| `GEMINI_API_KEY` | `gemini-api-key` |
| `UPSTASH_REDIS_REST_URL` | `upstash-redis-rest-url` |
| `UPSTASH_REDIS_REST_TOKEN` | `upstash-redis-rest-token` |
| `UPSTASH_VECTOR_REST_URL` | `upstash-vector-rest-url` |
| `UPSTASH_VECTOR_REST_TOKEN` | `upstash-vector-rest-token` |
| `CRON_SECRET` | `cron-secret` |

Create each secret (example using `openssl` for `cron-secret`):

```bash
for secret in gemini-api-key upstash-redis-rest-url upstash-redis-rest-token upstash-vector-rest-url upstash-vector-rest-token; do
  gcloud secrets create "${secret}" --replication-policy="automatic" --project="${PROJECT_ID}"
done

# Populate each secret value from stdin (avoid shell history exposure)
printf '%s' "${GEMINI_API_KEY}" | gcloud secrets versions add gemini-api-key --data-file=- --project="${PROJECT_ID}"
printf '%s' "${UPSTASH_REDIS_REST_URL}" | gcloud secrets versions add upstash-redis-rest-url --data-file=- --project="${PROJECT_ID}"
printf '%s' "${UPSTASH_REDIS_REST_TOKEN}" | gcloud secrets versions add upstash-redis-rest-token --data-file=- --project="${PROJECT_ID}"
printf '%s' "${UPSTASH_VECTOR_REST_URL}" | gcloud secrets versions add upstash-vector-rest-url --data-file=- --project="${PROJECT_ID}"
printf '%s' "${UPSTASH_VECTOR_REST_TOKEN}" | gcloud secrets versions add upstash-vector-rest-token --data-file=- --project="${PROJECT_ID}"

openssl rand -hex 32 | tr -d '\n' | \
  gcloud secrets create cron-secret --data-file=- --replication-policy="automatic" --project="${PROJECT_ID}"
```

---

## 3. Build & Push the Production Container

Ensure `data/manifesto_clean.md` and `data/top_100_faqs.json` exist locally before building (the multi-stage `Dockerfile` copies both into `/app/data` inside the `node:22-alpine` standalone runner).

```bash
gcloud builds submit --tag "${IMAGE}" --project="${PROJECT_ID}" .
```

Or locally with Docker:

```bash
docker build -t "${IMAGE}" .
docker push "${IMAGE}"
```

---

## 4. Deploy to Cloud Run (`service.yaml`)

`service.yaml` configures:
- `minScale: 2`, `maxScale: 50` (eliminates cold-start latency during voter spikes)
- `containerConcurrency: 100`, `timeoutSeconds: 300` (long-lived SSE streaming)
- `startupProbe` and `livenessProbe` on `GET /api/health` port `8080`
- Multi-region Vertex AI fallback via `VERTEX_REGIONS=us-central1,europe-west1,us-east4`

Deploy by substituting `PROJECT_ID`:

```bash
sed "s/PROJECT_ID/${PROJECT_ID}/g" service.yaml | \
  gcloud run services replace - --region="${REGION}" --project="${PROJECT_ID}"

gcloud run services add-iam-policy-binding ndc-manifesto-bot \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --member="allUsers" \
  --role="roles/run.invoker"

export SERVICE_URL=$(gcloud run services describe ndc-manifesto-bot \
  --region="${REGION}" --project="${PROJECT_ID}" --format='value(status.url)')
echo "Deployed at: ${SERVICE_URL}"
```

Verify health:

```bash
curl -fsS "${SERVICE_URL}/api/health"
```

---

## 5. Pre-warm the Semantic Cache

Populate Upstash Vector with embeddings and cited answers for `data/top_100_faqs.json` before opening public traffic:

```bash
node scripts/prewarm-cache.mjs
```

---

## 6. Configure Cloud Scheduler (`POST /api/internal/refresh-cache`)

`deploy/cloud-scheduler.yaml` defines a cron trigger running every 30 minutes (`*/30 * * * *`) that calls `POST /api/internal/refresh-cache` with the `X-Cron-Secret` header. This rotates the Vertex/Gemini Context Cache atomically in Redis before `CONTEXT_CACHE_MIN_REMAINING_SECONDS` (`1800s`) or `CONTEXT_CACHE_TTL_SECONDS` (`86400s`) expires.

Provision the job using the `cron-secret` stored in Secret Manager:

```bash
CRON_SECRET_VALUE=$(gcloud secrets versions access latest --secret="cron-secret" --project="${PROJECT_ID}")

gcloud scheduler jobs create http ndc-manifesto-cache-refresh \
  --location="${REGION}" \
  --project="${PROJECT_ID}" \
  --schedule="*/30 * * * *" \
  --time-zone="Etc/UTC" \
  --uri="${SERVICE_URL}/api/internal/refresh-cache" \
  --http-method="POST" \
  --headers="Content-Type=application/json,X-Cron-Secret=${CRON_SECRET_VALUE}" \
  --message-body="{}" \
  --attempt-deadline="180s" \
  --max-retry-attempts=3 \
  --min-backoff="5s" \
  --max-backoff="60s"
```

Trigger an immediate test run and confirm cache rotation:

```bash
gcloud scheduler jobs run ndc-manifesto-cache-refresh --location="${REGION}" --project="${PROJECT_ID}"
```

---

## 7. Local Sandbox Integration & Spike Load Testing

Start the zero-dependency mock upstream (`loadtest/mock-upstream.mjs`) on port `4010`, point Next.js env vars (`UPSTASH_REDIS_REST_URL`, `UPSTASH_VECTOR_REST_URL`, `GEMINI_API_BASE_URL`) at `http://127.0.0.1:4010`, start Next.js, and run:

1. End-to-end pipeline verification:
   ```bash
   node scripts/verify-pipeline.mjs
   ```
2. 200-VU spike load test (`75%` FAQ cache-hit / `25%` novel cache-miss):
   ```bash
   k6 run loadtest/spike.js
   ```
