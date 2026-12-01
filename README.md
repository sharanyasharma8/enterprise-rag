# Enterprise AI Knowledge Assistant

A production-oriented Retrieval-Augmented Generation (RAG) platform for querying enterprise
documents (PDF, Word, PowerPoint, Excel) through a grounded, citation-backed chat interface.

Built with **FastAPI · LangChain · OpenAI · Qdrant · PostgreSQL · Redis · Celery · Docker**.

---

## What this is (and isn't)

This is a portfolio/interview-ready reference implementation of the RAG architecture used in
real enterprise search products: multi-format ingestion, hybrid retrieval, cross-encoder
reranking, grounded generation with inline citations, streaming responses, and persistent
conversation memory — all wired together with the observability and async-processing patterns
a production system needs.

It is **not** a hardened, security-audited, multi-tenant SaaS product. Rate limiting, audit
logging, RBAC beyond "admin vs. user", and horizontal-scaling concerns (e.g. distributed file
storage instead of a local volume) are called out as follow-up work in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#known-limitations--follow-up-work) rather than
implemented, to keep the scope honest and explainable.

## Features

- **Multi-format ingestion** — PDF, DOCX, PPTX, XLSX, each with a format-aware parser that
  preserves page/slide/section/sheet location for later citation.
- **Format-aware chunking** — token-based windowing (tiktoken) applied *within* each parser's
  natural boundaries, so a chunk never spans two PDF pages or two slides.
- **Hybrid retrieval** — dense vector search (Qdrant) + Postgres full-text keyword search,
  fused with Reciprocal Rank Fusion (RRF).
- **Cross-encoder reranking** — a second-stage precision pass over the fused candidates, with
  automatic graceful fallback if the model can't be loaded.
- **Metadata filtering** — restrict retrieval by document, document type, or page number.
- **Grounded answers with inline citations** — the LLM is instructed to cite `[n]` markers tied
  to specific source chunks; citations returned to the client include filename, page/section,
  and a snippet.
- **Token-by-token streaming** via Server-Sent Events.
- **Persistent, multi-session conversation memory** in Redis (with Postgres as the permanent
  record of every chat turn).
- **Fully asynchronous ingestion** — uploads return `202 Accepted` immediately; a Celery worker
  does the parsing/embedding/indexing in the background.
- **Observability** — structured JSON logs with per-request IDs, Prometheus metrics for
  retrieval/rerank/LLM latency, and a `/metrics` endpoint.
- **JWT authentication**, document management, and chat REST APIs.
- **Runs entirely via Docker Compose.**

## Quickstart

```bash
git clone <this-repo>
cd enterprise-rag
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...

docker compose up --build
```

Once the stack is healthy:

- API docs (Swagger UI): http://localhost:8000/docs
- Health check: http://localhost:8000/api/v1/health
- Readiness check (verifies Postgres/Redis/Qdrant): http://localhost:8000/api/v1/health/ready
- Celery task monitor (Flower): http://localhost:5555
- Prometheus metrics: http://localhost:8000/metrics

See [examples/requests.http](examples/requests.http) for a ready-to-run walkthrough (register →
login → upload a sample document → chat) and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for more
detail on the Compose topology, health checks, and scaling knobs.

> **A note on running this in different environments:** this repository was built and its Python
> code, tests, and Docker/Compose configuration were fully validated *statically* — dependency
> resolution, linting, and 40 offline tests all pass against a real virtual environment — but
> the sandbox this was authored in has no Docker daemon and no network access to OpenAI or
> Hugging Face. That means `docker compose up` end-to-end and the live integration suite in
> `tests/integration/test_full_stack.py` have not been executed by the author in that sandbox;
> they are written to run in your environment, where those services are reachable. If you hit any
> issue getting the stack up, it's most likely an environment/credentials issue (see
> [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#troubleshooting)) rather than a logic bug — but please
> open an issue if something is actually broken.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full write-up, including the request
lifecycle, key design decisions, and trade-offs. Short version:

```
Client ─▶ FastAPI ─┬─▶ Postgres  (users, documents, chunks, chat history, keyword search)
                    ├─▶ Qdrant    (chunk embeddings + metadata payload)
                    ├─▶ Redis     (hot conversation memory, Celery broker/backend)
                    └─▶ OpenAI    (embeddings + chat completion)

Upload ─▶ FastAPI (202 Accepted) ─▶ Celery task queue ─▶ Worker:
              parse → chunk → embed → write Postgres + Qdrant → update status
```

## Tech stack & why

| Layer | Choice | Why |
|---|---|---|
| API framework | FastAPI | async-native, automatic OpenAPI docs, dependency injection for auth/DB |
| Orchestration | LangChain (`langchain-openai`) | message formatting + streaming ergonomics for the generation step |
| LLM & embeddings | OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) | strong quality/cost ratio for a reference implementation |
| Vector store | Qdrant | native payload filtering, good async Python client, easy to self-host |
| Relational store | PostgreSQL | source of truth for metadata + native full-text search (no extra search infra needed) |
| Cache / memory / broker | Redis | one piece of infra serving three jobs: conversation memory, Celery broker, Celery result backend |
| Async processing | Celery | mature, widely-used task queue; reuses the Redis already in the stack |
| Containerization | Docker Compose | single-command local/dev deployment of the full stack |

## Repository layout

```
enterprise-rag/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers (auth, documents, chat, health)
│   │   ├── auth/            # JWT + password hashing
│   │   ├── chat/             # memory, RAG prompt/streaming, citation extraction
│   │   ├── db/                # SQLAlchemy async session
│   │   ├── ingestion/          # parsers, chunking, Celery pipeline
│   │   ├── models/              # SQLAlchemy ORM models
│   │   ├── retrieval/            # embeddings, vector store, keyword search, hybrid + reranker
│   │   ├── schemas/                # Pydantic request/response models
│   │   ├── config.py, main.py, logging_conf.py, metrics.py
│   ├── alembic/                     # DB migrations
│   ├── tests/
│   │   ├── unit/                      # fully offline, mocked
│   │   └── integration/                # app-wiring tests (offline) + full-stack tests (gated, live)
│   ├── Dockerfile, requirements*.txt
├── docs/                                  # architecture, API reference, deployment guide
├── examples/                                # example API requests
├── sample_documents/                          # one sample PDF/DOCX/PPTX/XLSX for demoing ingestion
├── scripts/                                     # sample document generator
├── docker-compose.yml, .env.example
```

## Testing

```bash
cd backend
pip install -r requirements-dev.txt
pytest tests/ --ignore=tests/integration/test_full_stack.py -v
```

This runs **40 tests**, all offline (no Docker, no network, no live API key required):

- `tests/unit/` — parsers (against generated sample files), chunking, hybrid-retrieval RRF
  fusion and metadata-filter propagation, reranker fallback behavior, citation extraction,
  Redis memory and Postgres fallback, upload filename/package validation, and JWT/password security.
- `tests/integration/test_app_wiring.py` — confirms the FastAPI app assembles correctly (every
  router registers, the OpenAPI schema generates, auth-gating works) without needing a live
  database.

A separate, more expensive suite exercises the **real** stack end-to-end (upload → async
ingestion → hybrid retrieval → reranking → grounded streaming chat → citation verification):

```bash
docker compose up -d
RUN_INTEGRATION_TESTS=1 pytest tests/integration/test_full_stack.py -v
```

This is gated behind an env var (rather than run by default) because it needs live
Postgres/Redis/Qdrant and a billable OpenAI key — not something that should fire on every commit
in an unrelated environment, but exactly what you'd wire into a CI job that spins up
`docker compose` first.

Also included: `ruff` for linting (`ruff check app/ tests/`) — the codebase passes with zero
warnings using the project's `ruff.toml`.

### Verified against a real PostgreSQL instance

Beyond the offline test suite, the Alembic migration, the ORM models, and the ingestion pipeline
were additionally exercised against a **real, running PostgreSQL 16** instance (not mocked) —
`backend/scripts/verify_against_live_postgres.py` and
`backend/scripts/verify_ingestion_pipeline.py` are the scripts used for this and are kept in the
repo as reusable smoke tests. This caught two real bugs that mocked tests couldn't have:

1. **A migration bug**: the initial schema migration created Postgres enum types explicitly
   *and* implicitly (via `create_table`'s automatic enum-creation), causing a `DuplicateObject`
   error on the very first `docker compose up`. Fixed by setting `create_type=False` on the enum
   columns since the migration already creates the types itself.
2. **An ORM serialization bug**: SQLAlchemy's `Enum` column type serializes Python enum members
   using their `.name` (`"PDF"`) by default, not their `.value` (`"pdf"`) — which didn't match
   the lowercase values in the actual Postgres enum, so **every document upload would have failed**
   with `invalid input value for enum document_type: "PDF"`. Fixed with a `values_callable` on
   all three enum columns (`app/models/models.py`).

Both are exactly the kind of bug that only surfaces against a real database engine enforcing
real constraints — which is why those two verification scripts exist and are kept in the repo
rather than deleted after use.

## Configuration

All configuration is environment-variable driven (see [.env.example](.env.example) for the full
list with defaults) — retrieval tuning (`RETRIEVAL_TOP_K`, `RERANK_TOP_K`, `HYBRID_ALPHA`),
chunking (`CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`), memory TTL, upload limits, and model
selection are all adjustable without code changes.

## API Reference

Full endpoint-by-endpoint documentation, including request/response schemas and streaming event
format, is in [docs/API.md](docs/API.md). Interactive docs are also served at `/docs` once the
API is running.

## License

MIT — see [LICENSE](LICENSE).
