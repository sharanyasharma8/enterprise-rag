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

## Production hardening checklist

Not implemented in this reference build (see
[docs/ARCHITECTURE.md#known-limitations--follow-up-work](ARCHITECTURE.md#known-limitations--follow-up-work)),
but this is what you'd add before running this for real users:

- [ ] Put the API behind a reverse proxy / ingress terminating TLS (nginx, Traefik, or a cloud
      load balancer) — this repo serves plain HTTP for local Compose use.
- [ ] Move uploaded file storage from the local `uploads_data` volume to S3/GCS/Azure Blob so the
      API and worker can scale beyond a single node.
- [ ] Add rate limiting (e.g. `slowapi`) on `/auth/*` and `/chat*`.
- [ ] Rotate `JWT_SECRET_KEY` out of `.env` and into a real secrets manager.
- [ ] Bake the reranker's cross-encoder weights into the Docker image at build time (instead of
      downloading on first request) for air-gapped or network-restricted deployments.
- [ ] Add a WAF / basic abuse protection in front of the upload endpoint.
- [ ] Point Postgres/Redis/Qdrant at managed services (RDS, ElastiCache/MemoryDB, Qdrant Cloud)
      instead of the Compose-local containers for anything beyond a demo.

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
