# Enterprise AI Knowledge Assistant

A production-oriented Retrieval-Augmented Generation (RAG) platform for querying enterprise
documents (PDF, Word, PowerPoint, Excel) through a grounded, citation-backed chat interface.

Built with FastAPI · LangChain · OpenAI · Qdrant · PostgreSQL · Redis · Celery · Docker.

---

## What this is (and isn't)

This is a portfolio/interview-ready reference implementation of the RAG architecture used in
real enterprise search products: multi-format ingestion, hybrid retrieval, cross-encoder
reranking, grounded generation with inline citations, streaming responses, and persistent
conversation memory — all wired together with the observability and async-processing patterns
a production system needs.

It is not a security-audited, multi-tenant SaaS product. Rate limiting, fine-grained RBAC,
formal security review and operational alerting remain follow-up work. It supports the full local
Docker Compose stack, a constrained free Render demo profile, and S3-compatible storage for
separately scaled API/worker deployments.

## Features

- Multi-format ingestion — PDF, DOCX, PPTX, XLSX, each with a format-aware parser that
  preserves page/slide/section/sheet location for later citation.
- Format-aware chunking — token-based windowing (tiktoken) applied *within* each parser's
  natural boundaries, so a chunk never spans two PDF pages or two slides.
- Hybrid retrieval — dense vector search (Qdrant) + Postgres full-text keyword search,
  fused with weighted Reciprocal Rank Fusion (RRF-style ranking; tune with `HYBRID_ALPHA`).
- Cross-encoder reranking — a second-stage precision pass over the fused candidates, with
  automatic graceful fallback if the model can't be loaded.
- Metadata filtering — restrict retrieval by document, document type, or page number.
- Grounded answers with inline citations — the LLM is instructed to cite `[n]` markers tied
  to specific source chunks; citations returned to the client include filename, page/section,
  and a snippet.
- Token-by-token streaming via Server-Sent Events.
- Persistent, multi-session conversation memory in Postgres, with optional Redis hot-cache
  acceleration. Redis is disabled in the free Render demo.
- Document storage — local filesystem for Compose, ephemeral local storage for the free
  Render demo, or shared S3-compatible object storage for independently deployed API/worker services.
- Asynchronous ingestion — Compose/production uploads use Celery workers; the free Render
  demo schedules ingestion as an in-process FastAPI background task because Free has no workers.
- Observability — structured JSON logs with per-request IDs, Prometheus metrics for
  retrieval/rerank/LLM latency, and a `/metrics` endpoint.
- JWT authentication, document management, and chat REST APIs.
- Deployment targets — Docker Compose for the full stack and a free-tier Render demo
  Blueprint (one web service + temporary Postgres, with external Qdrant Cloud and OpenAI credentials).
- RAG evaluation — a labelled multi-format corpus and a live runner comparing vector,
  keyword, hybrid and reranked retrieval, citations, answer coverage, latency and token usage.
- Controlled retrieval experiments compare two embedding models, three chunking strategies, three chunk sizes and two overlap values on the same labelled questions.

## Quickstart

```bash
git clone <this-repo>
cd enterprise-rag
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...

docker compose up --build
```

Once the stack is healthy:

- API docs (Swagger UI): Link: http://localhost:8000/docs
- Health check: Link: http://localhost:8000/api/v1/health
- Readiness check (verifies Postgres/Redis/Qdrant): Link: http://localhost:8000/api/v1/health/ready
- Celery task monitor (Flower): Link: http://localhost:5555
- Prometheus metrics: Link: http://localhost:8000/metrics

See examples/requests.http (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/examples/requests.http) for a ready-to-run walkthrough (register →
login → upload a sample document → chat) and docs/DEPLOYMENT.md (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/docs/DEPLOYMENT.md) for more
detail on the Compose topology, health checks, and scaling knobs.

> GitHub Actions runs the offline test suite and Ruff linting on pushes and pull requests. Those checks do not start Postgres, Redis, or Qdrant and do not contact OpenAI or Hugging Face. The full `docker compose up` workflow and `tests/integration/test_full_stack.py` still need to be run in an environment with those services and an OpenAI API key.

## Architecture

See docs/ARCHITECTURE.md (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/docs/ARCHITECTURE.md) for the full write-up, including the request
lifecycle, key design decisions, and trade-offs. Short version:

```
Client ─▶ FastAPI ─┬─▶ Postgres  (users, documents, chunks, chat history, keyword search)
                    ├─▶ Qdrant    (chunk embeddings + metadata payload)
                    ├─▶ Redis     (optional cache/broker; disabled in free Render demo)
                    └─▶ OpenAI    (embeddings + chat completion)

Compose/production upload ─▶ Celery queue ─▶ Worker ─┐
Free Render demo upload ────▶ in-process background task ─┴─▶ parse → chunk → embed → store
```

## Tech stack & why

| Layer | Choice | Why |
|---|---|---|
| API framework | FastAPI | async-native, automatic OpenAPI docs, dependency injection for auth/DB |
| Orchestration | LangChain (`langchain-openai`) | message formatting + streaming ergonomics for the generation step |
| LLM & embeddings | OpenAI (`gpt-4o-mini`, `text-embedding-3-small`) | strong quality/cost ratio for a reference implementation |
| Vector store | Qdrant | native payload filtering, good async Python client, easy to self-host |
| Relational store | PostgreSQL | source of truth for metadata + native full-text search (no extra search infra needed) |
| Cache / memory / broker | Redis (optional) | hot chat cache and Celery broker/backend in Compose/production; Postgres-only memory in the free demo |
| Async processing | Celery + FastAPI BackgroundTasks | durable queue in Compose/production; lightweight in-process execution in the free demo |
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
│   │   ├── storage/               # local and S3-compatible document storage
│   │   ├── evaluation/            # metrics, synthetic corpus and labelled questions
│   │   ├── schemas/                # Pydantic request/response models
│   │   ├── config.py, main.py, logging_conf.py, metrics.py
│   ├── alembic/                     # DB migrations
│   ├── tests/
│   │   ├── unit/                      # fully offline, mocked
│   │   └── integration/                # app-wiring tests (offline) + full-stack tests (gated, live)
│   ├── Dockerfile, requirements*.txt
├── evaluation/                              # live evaluation runner and JSON output (reports ignored)
├── docs/                                  # architecture, API reference, deployment guide
├── examples/                                # example API requests
├── sample_documents/                          # one sample PDF/DOCX/PPTX/XLSX for demoing ingestion
├── scripts/                                     # sample document generator
├── docker-compose.yml, render.yaml, .env.example
```

## Testing

### Continuous integration

GitHub Actions starts disposable PostgreSQL 16, Redis 7 and Qdrant services and runs:

```bash
cd backend
pytest tests/ --ignore=tests/integration/test_full_stack.py -v --cov=app
ruff check app/ evaluation/ tests/
```

The service-backed tests cover Postgres full-text search, tenant/metadata filtering in Qdrant,
existing-collection payload-index upgrades, local/S3 storage behavior, Render configuration,
parsers, chunking, authentication, memory fallback, citation handling and retrieval metrics.
The workflow also compiles the Python modules and emits coverage output. The exact latest test
counts and results are available in the GitHub Actions run linked from the repository's Checks tab.

### Embedding and chunking experiments

See the [experiment methodology and automated CI guide](docs/EMBEDDING-EXPERIMENTS.md) for the matrix, metrics, baseline process and limitations.


The controlled experiment matrix compares:

- Embeddings: text-embedding-3-small and text-embedding-3-large.
- Chunk sizes: 200, 400 and 800 tokens.
- Overlap: 0 and 60 tokens.
- Strategies: the production parser-boundary token window, sentence packing and paragraph packing.

The runner uses the same four-format synthetic corpus and 20 labelled questions. It reports document-level HitRate@5, MRR@5 and nDCG@5, chunk counts, mean chunk length and embedding token usage. Identical text/model pairs are cached across configurations. Results include each model and all configuration parameters.

Run the matrix from the backend directory:

```bash
export OPENAI_API_KEY="your-key"
python -m evaluation.experiment_matrix --matrix evaluation/embedding-experiments.json
```

The matrix is a retrieval-only experiment: it does not generate answers or measure the live Qdrant/Postgres hybrid pipeline, reranking, citation quality or generation latency. The separate labelled RAG evaluation runner measures those parts of the deployed API.

### Automated RAG evaluation and regression

The dedicated RAG Quality and Embedding Experiments workflow is triggered by changes to ingestion, retrieval, chat, evaluation data, model configuration and relevant dependencies. When the repository secret OPENAI_API_KEY is available, it starts disposable PostgreSQL, Redis and Qdrant services, launches the API and Celery worker, runs the full 20-question RAG evaluation, compares the report with an approved baseline when one exists, and runs the complete embedding experiment matrix. Result JSON and Markdown are retained as a 90-day workflow artifact.

Without OPENAI_API_KEY, the workflow still compiles the code and runs the offline experiment/regression tests, but it explicitly skips live provider calls. The normal Backend CI workflow remains responsible for the full offline and service-backed test suite.

No approved RAG baseline is committed until a real run has been reviewed. Create the first baseline from a reviewed report:

```bash
cd backend
python -m evaluation.regression --report evaluation/reports/rag-evaluation-<run-id>.json --baseline evaluation/rag-baseline.json --write-baseline
```

A changed labelled-question dataset invalidates the comparison. Baselines are never updated automatically by CI. To deliberately replace an existing baseline after review, add --force.

### Live end-to-end validation

A separate suite exercises the full deployment path (register → upload → async worker ingestion
→ hybrid retrieval → reranking → generated answer → citation verification). It requires the full
Compose stack and a real OpenAI key, so it is intentionally not run on every CI push:

```bash
docker compose up -d
cd backend
RUN_INTEGRATION_TESTS=1 pytest tests/integration/test_full_stack.py -v
```

### RAG quality evaluation

The fixed evaluation dataset has 20 questions across PDF, DOCX, PPTX and XLSX. It compares
vector-only, keyword-only, hybrid and reranked retrieval using HitRate@5, MRR@5 and nDCG@5, and
reports citation precision/recall, required-answer-term coverage, p95 latency and provider-reported
token usage. An optional LLM judge adds a secondary faithfulness signal.

Run the benchmark from your own machine against the deployed API. The Render Free service has
no Shell access; configure the evaluator with the external Postgres connection URL plus Qdrant
and OpenAI credentials as described in docs/DEPLOYMENT.md:

```bash
cd backend
export RENDER_DATABASE_URL="postgresql://<external-render-postgres-url>"
export QDRANT_URL="https://<your-qdrant-cluster>"
export QDRANT_API_KEY="<your-qdrant-api-key>"
export OPENAI_API_KEY="<your-openai-api-key>"
python -m evaluation.run --api-base-url "https://YOUR-API.onrender.com/api/v1" --enable-llm-judge
```

The JSON report is written to the local evaluation/reports/ folder. Keep the report and credentials
out of Git. See docs/DEPLOYMENT.md (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/docs/DEPLOYMENT.md) for the external Render Postgres URL and
Qdrant Cloud setup steps.

The benchmark makes live OpenAI calls and writes a JSON report. Run it deliberately; it is not part
of normal CI. Cost estimates are emitted only when current per-million-token prices are supplied
through the optional `OPENAI_*_PRICE_PER_1M_USD` settings. They exclude document-ingestion embedding calls and optional judge calls.

## Configuration

All configuration is environment-variable driven (see .env.example (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/.env.example) for the full
list with defaults) — retrieval tuning (`RETRIEVAL_TOP_K`, `RERANK_TOP_K`, `HYBRID_ALPHA`),
chunking (`CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`), memory TTL, upload limits, and model
selection are all adjustable without code changes.

## API Reference

Full endpoint-by-endpoint documentation, including request/response schemas and streaming event
format, is in docs/API.md (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/docs/API.md). Interactive docs are also served at `/docs` once the
API is running.

## Research foundations

The architecture follows established work in retrieval-augmented generation and information retrieval. These papers informed the design choices below; this project is a practical application, not a reproduction of the papers' experiments or model training.

- RAG architecture and grounding: Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Link: https://arxiv.org/abs/2005.11401), *NeurIPS 2020*. Introduces generation conditioned on retrieved non-parametric knowledge. This project applies the retrieval-then-generate pattern to user-uploaded enterprise documents and returns source citations.
- Dense passage retrieval: Karpukhin et al. (2020), Dense Passage Retrieval for Open-Domain Question Answering (Link: https://aclanthology.org/2020.emnlp-main.550/), *EMNLP 2020*. Shows how learned dense representations retrieve relevant passages for QA. This project uses OpenAI text embeddings and Qdrant rather than training or deploying the DPR dual-encoder itself.
- Hybrid ranking fusion: Cormack, Clarke and Büttcher (2009), Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods (Link: https://doi.org/10.1145/1571941.1572114), *SIGIR 2009*. Motivates the RRF stage that combines independently ranked vector and PostgreSQL full-text results.
- Neural passage reranking: Nogueira and Cho (2019), Passage Re-ranking with BERT (Link: https://arxiv.org/abs/1901.04085). Motivates a second-stage cross-encoder that scores query/passage pairs after faster candidate retrieval. The app uses a pretrained sentence-transformers cross-encoder; it does not reproduce the paper's training setup.
- RAG evaluation dimensions: Es et al. (2023; revised 2025), RAGAS: Automated Evaluation of Retrieval Augmented Generation (Link: https://arxiv.org/abs/2309.15217). Highlights that retrieval relevance, context faithfulness and answer quality should be evaluated separately. This project uses a labelled 20-question benchmark, retrieval metrics, citation precision/recall and answer-term coverage; it does not claim to implement RAGAS.

### Render free-demo limits

The Render Blueprint is for a small demo, not production. Its lightweight backend/Dockerfile.demo image omits PyTorch and sentence-transformers because reranking is disabled. Free Render Postgres expires after 30 days, the web service has no persistent disk and may sleep/restart, and demo ingestion runs inside the API process rather than a durable worker. The demo also requires external Qdrant Cloud credentials and an OpenAI API key; OpenAI API usage can incur charges independently of Render. See docs/DEPLOYMENT.md (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/docs/DEPLOYMENT.md) before deploying.

## License

MIT — see LICENSE (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/LICENSE).
