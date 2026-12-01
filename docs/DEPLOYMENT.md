# Deployment Guide

## Local / demo deployment (Docker Compose)

This is the deployment target this repository is built and tested for.

### Prerequisites

- Docker Engine + Docker Compose v2 (`docker compose`, not the legacy `docker-compose`)
- An OpenAI API key with access to `gpt-4o-mini` and `text-embedding-3-small` (or whichever
  models you configure in `.env`)
- ~4GB of free RAM for the full stack (Postgres + Redis + Qdrant + API + worker + Flower); the
  reranker's cross-encoder model adds a modest amount of CPU/RAM on first use

### Steps

```bash
cp .env.example .env
# edit .env: set OPENAI_API_KEY at minimum. Change JWT_SECRET_KEY and Postgres
# credentials too if this will be reachable by anyone other than you.

docker compose up --build
```

Compose brings services up in this order (enforced via `depends_on` + healthchecks):

1. `postgres`, `redis`, `qdrant` start and must pass their healthchecks
2. `migrate` runs `alembic upgrade head` once, then exits (`service_completed_successfully`)
3. `api` and `worker` start once `migrate` has completed successfully
4. `flower` (Celery monitoring UI) starts alongside the worker

Verify everything is healthy:

```bash
curl http://localhost:8000/api/v1/health/ready
```

Expected:
```json
{"status": "ok", "checks": {"postgres": "ok", "redis": "ok", "qdrant": "ok"}}
```

### Stopping / resetting

```bash
docker compose down            # stop containers, keep data volumes
docker compose down -v         # stop containers AND wipe Postgres/Redis/Qdrant data
```

### Scaling the ingestion worker

Document ingestion (parsing + embedding) is CPU-bound and independent per-document, so it scales
horizontally trivially:

```bash
docker compose up --scale worker=3
```

Celery's `task_acks_late=True` + `worker_prefetch_multiplier=1` settings (see
`app/ingestion/celery_app.py`) mean a crashed worker mid-task redelivers the job to another
worker instead of losing it, and no single worker hoards the queue while others sit idle.

---

## Environment variables reference

See [.env.example](../.env.example) for the full, commented list. The ones most worth tuning:

| Variable | Default | Effect |
|---|---|---|
| `RETRIEVAL_TOP_K` | 25 | Candidates pulled from each retrieval leg before fusion |
| `RERANK_TOP_K` | 5 | Final chunk count sent to the LLM after reranking |
| `HYBRID_ALPHA` | 0.5 | Weight between vector (1.0) and keyword (0.0) search in RRF |
| `RERANKER_ENABLED` | true | Disable to skip the cross-encoder pass entirely (faster, less precise) |
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` | 400 / 60 | Chunking window size and overlap |
| `MEMORY_MAX_TURNS` / `MEMORY_TTL_SECONDS` | 20 / 7 days | Conversation memory retention |
| `MAX_UPLOAD_MB` | 50 | Upload size limit |

---

---

## Render deployment (managed production services)

The repository includes a Render Blueprint at [`render.yaml`](../render.yaml). It defines:

- **Web service:** FastAPI API, 1 CPU / 2 GB RAM, readiness check at `/api/v1/health/ready`.
- **Background worker:** Celery ingestion worker, 0.5 CPU / 512 MB RAM, one concurrent ingestion task.
- **Managed PostgreSQL:** Render Postgres, 0.5 CPU / 1 GB.
- **Managed Key Value:** Render's Redis-compatible service, 256 MB, private network access and journal/snapshot persistence.
- **External Qdrant Cloud:** managed vector database, accessed with its HTTPS URL and API key.
- **External S3-compatible object storage:** shared file storage for the API and worker, such as Cloudflare R2 or AWS S3.

The API and worker are separate Render services with separate filesystems. **Do not switch production uploads to local storage or rely on a Render persistent disk being shared between services.** Set `STORAGE_BACKEND=s3`; both services use the same bucket and server-generated object keys. Local Docker Compose keeps `STORAGE_BACKEND=local`.

### 1. Prepare the external resources

Before creating the Blueprint, create:

1. An OpenAI API key with access to the configured chat and embedding models.
2. A Qdrant Cloud cluster. Create or note its HTTPS cluster URL and API key. Use a vector size of **1536** for `text-embedding-3-small`.
3. A private S3-compatible bucket. Cloudflare R2 is supported; its endpoint normally has the form `https://<account-id>.r2.cloudflarestorage.com`. Create an access key scoped to this bucket.

Keep these values private. Do not put them in Git, a Docker image, or a public issue.

### 2. Create the Render resources from the Blueprint

1. Connect your GitHub account to Render.
2. In the Render Dashboard, choose **New → Blueprint**.
3. Select `sharanyasharma8/enterprise-rag`, branch `master`, and the repository-root `render.yaml`.
4. Review the resources and plans before applying the Blueprint. The API and worker are paid compute services; the Blueprint also provisions managed Postgres and Key Value in Singapore.
5. Wait for the managed Postgres and Key Value resources to become available.

The Blueprint wires the internal database and Redis-compatible connection strings into both services. It runs `alembic upgrade head` as the API's pre-deploy command before the new API instance starts.

### 3. Add external credentials to BOTH services

The Blueprint marks external credentials as `sync: false`. Add the values in the Environment tab of **both** `enterprise-rag-api` and `enterprise-rag-worker`:

| Variable | Value |
|---|---|
| `OPENAI_API_KEY` | Your OpenAI API key |
| `QDRANT_URL` | Your Qdrant Cloud HTTPS cluster URL |
| `QDRANT_API_KEY` | Your Qdrant Cloud API key |
| `S3_BUCKET` | Private bucket name |
| `S3_ENDPOINT_URL` | S3 endpoint; for R2 use your account endpoint |
| `S3_ACCESS_KEY_ID` | Bucket-scoped access key |
| `S3_SECRET_ACCESS_KEY` | Matching secret key |

The Blueprint sets `STORAGE_BACKEND=s3`, `S3_REGION=auto`, and `QDRANT_VECTOR_SIZE=1536`. For AWS S3, set `S3_REGION` to the bucket's actual region and leave `S3_ENDPOINT_URL` blank. For Cloudflare R2, keep `S3_REGION=auto` and set the account endpoint.

If a browser-based frontend will call the API, set `CORS_ALLOWED_ORIGINS` on the API to a JSON array of exact HTTPS origins, for example `["https://your-frontend.example"]`. Do not use `*`. The worker does not need browser CORS permissions.

Optional usage-cost reporting rates can be configured with `OPENAI_EMBEDDING_PRICE_PER_1M_USD`, `OPENAI_INPUT_PRICE_PER_1M_USD`, and `OPENAI_OUTPUT_PRICE_PER_1M_USD`. Enter the current prices for your account/model; the application intentionally does not hard-code volatile provider prices.

### 4. Verify the live deployment

After both the web service and worker have deployed:

```bash
export API_BASE_URL="https://<your-api-service>.onrender.com/api/v1"

curl -fsS "$API_BASE_URL/health"
curl -fsS "$API_BASE_URL/health/ready"
```

Readiness should report `postgres`, `redis`, and `qdrant` as `ok`. Then:

1. Open `https://<your-api-service>.onrender.com/docs`.
2. Register a test user and upload one PDF, DOCX, PPTX and XLSX document.
3. Confirm each upload reaches `completed` using `GET /api/v1/documents/{id}`.
4. Ask questions whose answers are present in those documents and inspect the returned citations.
5. Check the worker logs for successful ingestion and the API `/metrics` endpoint for retrieval, token and request metrics.

Do not mark the deployment complete until the worker has processed a real file from the shared bucket and a chat request has retrieved it from Qdrant/Postgres.

### 5. Run the RAG evaluation benchmark

The repository includes a fixed 20-question labelled dataset and synthetic PDF/DOCX/PPTX/XLSX corpus. The runner uploads test documents through the deployed API, but it also opens direct PostgreSQL and Qdrant clients to compare retrieval modes. **Run it from the deployed API service's Render Shell** so it automatically uses the same private database URL, Qdrant credentials and OpenAI key as the deployed application.

From the Render Dashboard, open the paid `enterprise-rag-api` service and start its **Shell** session. Then run:

```bash
cd /app
python -m evaluation.run --api-base-url "https://<your-api-service>.onrender.com/api/v1" --enable-llm-judge
```

The shell uses the service's configured environment, so the benchmark reads the same Postgres and Qdrant data that the worker populated. The Docker image includes the benchmark's PDF-generation dependency. The JSON report is written under `/app/evaluation/reports/`; copy it from the shell before the next deploy or instance restart because the application filesystem is ephemeral.

Alternatively, run the evaluator from your own machine. Install `requirements-dev.txt`, then set `RENDER_DATABASE_URL` to the database's **external** connection URL (not the private URL injected into Render), along with `QDRANT_URL`, `QDRANT_API_KEY`, and `OPENAI_API_KEY`. The external Postgres URL must allow connections from your current IP. Keep these values in your local environment or an untracked `.env` file, never in Git. Then run:

```bash
cd backend
pip install -r requirements-dev.txt
export RENDER_DATABASE_URL="<external Render Postgres URL>"
export QDRANT_URL="https://<your-qdrant-cluster>"
export QDRANT_API_KEY="<your-qdrant-api-key>"
export OPENAI_API_KEY="<your-openai-api-key>"
python -m evaluation.run --api-base-url "https://<your-api-service>.onrender.com/api/v1" --enable-llm-judge
```

It creates a temporary benchmark user, uploads the four evaluation documents, waits for ingestion, compares vector-only, keyword-only, hybrid and reranked retrieval, measures citation precision/recall and required-answer-term coverage, records provider-reported embedding/chat tokens and latency, and writes a JSON report under `evaluation/reports/`. It deletes the uploaded benchmark documents and temporary benchmark user afterwards unless `--keep-documents` is supplied. If an uploaded document cannot be deleted, it retains the owner record rather than cascading database rows and orphaning vector/object-store data.

The optional LLM judge is a secondary, subjective faithfulness signal, not ground truth. Cost estimates are calculated only when all three `OPENAI_*_PRICE_PER_1M_USD` variables are configured; they exclude document-ingestion embeddings performed in the separate worker and exclude judge calls. Inspect the per-question report rather than changing quality thresholds just to make a run pass.

### Render deployment constraints

- The Render Free tier is not a suitable production topology for this app: background workers are not available on Free compute, and Free Postgres databases expire. Use paid services for a continuous API/worker deployment.
- Render Key Value uses Redis-compatible connection URLs. The application uses separate logical database numbers for chat memory, Celery broker and Celery results.
- Qdrant Cloud and S3-compatible object storage are external services; their pricing and retention are separate from Render.
- The cross-encoder reranker loads in the API process. Its first use can download model weights; allow outbound access to Hugging Face or disable the reranker deliberately if that network path is unavailable.
- The Blueprint provisions resources in Singapore to keep the application, Postgres and Key Value together. Put Qdrant and object storage in nearby regions where possible.

## Additional production hardening

The Render Blueprint supplies managed Postgres/Key Value, external Qdrant Cloud, external
S3-compatible storage, TLS termination at Render's edge, and a worker separated from the API.
Before opening the service to untrusted public traffic, also plan and test:

- [ ] Add rate limiting on authentication, upload and chat endpoints.
- [ ] Add a WAF / abuse protection and quotas for expensive LLM operations.
- [ ] Add alerting and retention policies for application logs, metrics and object storage.
- [ ] Review backups, restore drills, data retention and deletion requirements for Postgres,
      Qdrant and the object bucket.
- [ ] Consider baking the reranker's cross-encoder weights into the Docker image to avoid a
      first-request model download.
- [ ] Complete a security review of tenant access controls, prompt injection and object storage
      IAM policies before using real enterprise documents.

---

## Troubleshooting

**`migrate` service exits non-zero / API never becomes healthy.**
Check `docker compose logs migrate`. The most common cause is Postgres not being ready yet
despite the healthcheck (rare) or a bad `POSTGRES_*` value mismatch between `.env` and what
Postgres was actually initialized with — if you change `POSTGRES_PASSWORD` after the volume
already exists, Postgres won't pick up the new password; run `docker compose down -v` to reset
the volume.

**Chat requests return quickly but with no citations / an "I don't have enough information"
answer.**
The document probably hasn't finished ingesting yet — check
`GET /api/v1/documents/{id}` for `status`. If it's `failed`, `error_message` will explain why
(commonly: a scanned/image-only PDF with no extractable text).

**First chat request is slow (multiple seconds beyond normal LLM latency).**
That's the cross-encoder reranker model downloading from Hugging Face Hub on first use (see
`app/retrieval/reranker.py`) — this only happens once per container lifetime. If your deployment
has no internet egress to Hugging Face, the reranker will log a warning and fall back to
hybrid-only ranking automatically; chat keeps working.

**`OPENAI_API_KEY` errors.**
Check `docker compose logs api worker` for the specific OpenAI error (invalid key, quota
exceeded, model not available on your account). The app does not silently swallow these — they
surface as a `failed` ingestion status or a `500` from `/chat`.
