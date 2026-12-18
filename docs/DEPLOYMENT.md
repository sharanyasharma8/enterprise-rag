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

See .env.example (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/.env.example) for the full, commented list. The ones most worth tuning:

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

## Render deployment (free-tier demo)

The repository's render.yaml (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/render.yaml) is a free-tier demo Blueprint, not a production topology. It creates only one Free FastAPI web service and one Free PostgreSQL database. It does not create a worker, Key Value/Redis, paid compute, persistent disk, or object-storage bucket.

For this profile:
- Upload ingestion runs as a FastAPI background task in the API process. Docker Compose and production settings retain the Celery worker path.
- Chat history uses PostgreSQL directly; Redis is disabled because it is only an optional cache.
- Source files are stored under /tmp on Render's ephemeral filesystem. Re-upload files after service restarts/redeploys if needed; parsed chunks and vectors are stored separately in Postgres and Qdrant.
- The cross-encoder reranker is disabled to reduce memory use. Render uses the lightweight backend/Dockerfile.demo image, which omits PyTorch and sentence-transformers; the full backend/Dockerfile remains unchanged for Compose/production.
- The in-process background task is not a durable queue. A restart during ingestion can interrupt it; check document status and re-upload any pending/failed document.

### External credentials and costs

Create a Qdrant Cloud Free cluster and obtain its HTTPS URL and API key. Its current Free plan provides 0.5 vCPU, 1 GB RAM and 4 GB disk; free clusters may be suspended after one week unused and deleted after four weeks inactive. This is for prototypes, not production.

An OpenAI API key is required for chat and embeddings. OpenAI API usage is billed separately and is not made free by this Render Blueprint. Set a provider spending limit before testing. Qdrant also has its own account and free-tier limits; review its pricing page before creating a cluster.

Keep all keys private. Do not put them in Git, a Docker image, a public issue, or a frontend bundle.

### Apply the free Blueprint

1. Connect your GitHub account to Render.
2. Choose New → Blueprint in the Render Dashboard.
3. Select sharanyasharma8/enterprise-rag, branch master, and the repository-root render.yaml.
4. Verify that the plan for every resource says Free. There must be only the web service and Postgres database; do not add a worker, paid database, Key Value, disk or paid compute.
5. Apply the Blueprint. The API startup command runs alembic upgrade head before starting Uvicorn.

Set these environment variables on enterprise-rag-api:
- OPENAI_API_KEY: your OpenAI API key (separately billable)
- QDRANT_URL: your Qdrant Cloud HTTPS URL
- QDRANT_API_KEY: your Qdrant Cloud API key

The Blueprint generates the JWT secret and wires the Postgres connection. Do not replace the generated secret with an example value. If a browser frontend calls the API, set CORS_ALLOWED_ORIGINS to a JSON array of exact HTTPS origins.

### Verify the demo

Open https://<your-api-service>.onrender.com/docs and test:
1. GET /api/v1/health returns {"status":"ok"}.
2. GET /api/v1/health/ready reports Postgres and Qdrant as ok (Redis is intentionally not checked).
3. Register a demo user and upload a small PDF, DOCX, PPTX or XLSX file.
4. Poll GET /api/v1/documents/{id} until status is completed.
5. Ask a question that is answered in the uploaded file and inspect the citations.

The free web service sleeps after inactivity, so the first request can be slow. It has no Shell access; run the evaluation runner locally using the database's external connection URL plus Qdrant/OpenAI credentials.

### Free-tier lifecycle limits

- Render Free web instances have 512 MB RAM, 750 free instance-hours per workspace per month, no persistent disk, no Shell/SSH and no one-off jobs. They may spin down after 15 minutes without inbound traffic and may restart at any time.
- Render Free Postgres is limited to 1 GB, has no backups and expires 30 days after creation. Export data before expiry; after the 14-day grace period Render deletes the database.
- Qdrant Cloud Free clusters can be suspended/deleted after inactivity as described above.
- OpenAI API usage remains a separate charge. Render outbound bandwidth and build-pipeline limits also apply.

This is a low-volume portfolio demo only. Do not store important, sensitive or irreplaceable documents here.

### Production architecture (not provisioned by this free Blueprint)

For continuous production hosting, use a paid topology with separate API and Celery worker services, durable shared object storage, persistent managed Postgres and Redis/Key Value. Docker Compose and the production settings retain that architecture; this free Blueprint does not provision it.

## Additional production hardening

The free Render Blueprint is a low-volume demo, not a production security or availability baseline.
For a separate paid production deployment with a dedicated API, Celery worker, managed data stores
and durable shared object storage, plan and test:

- [ ] Add rate limiting on authentication, upload and chat endpoints.
- [ ] Add WAF / abuse protection and quotas for expensive LLM operations.
- [ ] Add alerting and retention policies for application logs, metrics and object storage.
- [ ] Review backups, restore drills, data retention and deletion requirements for Postgres,
      Qdrant and the object bucket.
- [ ] Consider baking the reranker's cross-encoder weights into the production Docker image.
- [ ] Complete a security review of tenant access controls, prompt injection and object-storage
      IAM policies before using real enterprise documents.

---

## Troubleshooting

`migrate` service exits non-zero / API never becomes healthy.
Check `docker compose logs migrate`. The most common cause is Postgres not being ready yet
despite the healthcheck (rare) or a bad `POSTGRES_*` value mismatch between `.env` and what
Postgres was actually initialized with — if you change `POSTGRES_PASSWORD` after the volume
already exists, Postgres won't pick up the new password; run `docker compose down -v` to reset
the volume.

Chat requests return quickly but with no citations / an "I don't have enough information"
answer.
The document probably hasn't finished ingesting yet — check
`GET /api/v1/documents/{id}` for `status`. If it's `failed`, `error_message` will explain why
(commonly: a scanned/image-only PDF with no extractable text).

First chat request is slow (multiple seconds beyond normal LLM latency).
That's the cross-encoder reranker model downloading from Hugging Face Hub on first use (see
`app/retrieval/reranker.py`) — this only happens once per container lifetime. If your deployment
has no internet egress to Hugging Face, the reranker will log a warning and fall back to
hybrid-only ranking automatically; chat keeps working.

`OPENAI_API_KEY` errors.
Check `docker compose logs api worker` for the specific OpenAI error (invalid key, quota
exceeded, model not available on your account). The app does not silently swallow these — they
surface as a `failed` ingestion status or a `500` from `/chat`.
