# Architecture

## System diagram

```mermaid
flowchart TB
    subgraph Client
        U[User / API client]
    end

    subgraph API["FastAPI (api service)"]
        AUTH[Auth routes<br/>JWT issue/verify]
        DOCS[Document routes<br/>upload / list / delete]
        CHAT[Chat routes<br/>sync + SSE streaming]
        HEALTH[Health / readiness]
    end

    subgraph Worker["Celery worker service"]
        PARSE[Parse: PDF / DOCX / PPTX / XLSX]
        CHUNK[Chunk: token-windowed, boundary-aware]
        EMBED[Embed: OpenAI text-embedding-3-small]
        PERSIST[Persist: Postgres chunks + Qdrant vectors]
    end

    subgraph Data["Data layer"]
        PG[(PostgreSQL<br/>users, documents, chunks,<br/>chat_sessions, messages)]
        QD[(Qdrant<br/>chunk embeddings + payload)]
        RD[(Redis<br/>conversation memory<br/>+ Celery broker/backend)]
    end

    subgraph External
        OAI[OpenAI API<br/>embeddings + chat completion]
    end

    U -->|HTTPS| AUTH
    U -->|HTTPS| DOCS
    U -->|HTTPS SSE| CHAT

    DOCS -->|202 Accepted, enqueue task| RD
    RD -->|task pickup| PARSE
    PARSE --> CHUNK --> EMBED --> PERSIST
    EMBED -->|batched requests| OAI
    PERSIST --> PG
    PERSIST --> QD

    CHAT -->|1. embed query| OAI
    CHAT -->|2. vector search| QD
    CHAT -->|3. keyword search| PG
    CHAT -->|4. RRF fusion + rerank| CHAT
    CHAT -->|5. load/save history| RD
    CHAT -->|6. stream generation| OAI
    CHAT -->|7. persist turn| PG

    AUTH --> PG
    HEALTH --> PG
    HEALTH --> QD
    HEALTH --> RD
```

## Request lifecycles

### Document ingestion (async)

1. `POST /api/v1/documents/upload` validates extension + size and file structure, writes to a
   generated local staging path, and persists the file through the configured storage backend
   (local volume for Compose or S3-compatible object storage for Render). It inserts a
   `documents` row with `status=pending` and enqueues a Celery task —
   returning `202 Accepted` immediately. This is what keeps large uploads from blocking the API
   process or the client's request.
2. A Celery worker picks up the task, sets `status=processing`, and runs the pipeline:
   - **Parse** — format-specific parser extracts text with location metadata (PDF page, PPTX
     slide, DOCX section-via-heading, XLSX sheet+row-range).
   - **Chunk** — token-based windowing (tiktoken `cl100k_base`) *within* each parser-provided
     segment, so a chunk never spans two pages/slides/sections.
   - **Embed** — batched calls to `text-embedding-3-small`.
   - **Persist** — chunk rows written to Postgres (with `search_vector` populated for keyword
     search), embeddings + a metadata payload upserted into Qdrant keyed by the same chunk UUID.
3. On success, `status=completed` with `chunk_count`/`page_count` populated; on any failure,
   `status=failed` with `error_message` set — the document row is never left in `processing`
   indefinitely, and errors are visible to the API caller via `GET /documents/{id}`.

### Chat (retrieve → rerank → generate)

1. **Hybrid retrieval** — the user's message is embedded once, then used for both:
   - a Qdrant vector search (top `RETRIEVAL_TOP_K`, filtered by `owner_id` and any
     document/type/page filters the caller supplied), and
   - a Postgres full-text search (`ts_rank_cd` over a GIN-indexed `tsvector` column).

   Results are merged with **Reciprocal Rank Fusion** rather than a weighted score blend, because
   vector cosine similarity and `ts_rank` live on incomparable scales — RRF only uses each
   result's rank within its own list, sidestepping that problem entirely.
2. **Reranking** — a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) jointly scores
   `(query, chunk)` pairs for the fused candidate set and narrows it down to `RERANK_TOP_K`. This
   two-stage "retrieve wide, rerank narrow" pattern trades a small amount of latency for a
   meaningful precision gain, and is the standard shape of production RAG retrieval. If the model
   can't be loaded (e.g. no Hugging Face Hub access), the system logs a warning and falls back to
   the fused hybrid order — chat keeps working, just without the precision boost.
3. **Prompting** — the reranked chunks are rendered as a numbered source list; the system prompt
   instructs the LLM to answer *only* from those sources and to cite every claim with `[n]`
   markers.
4. **Generation** — `ChatOpenAI` (LangChain) streams the completion token-by-token over SSE (or
   returns it as one JSON payload on the non-streaming endpoint).
5. **Citation resolution** — once the full answer text is known, `[n]` markers actually present
   in the output are parsed and mapped back to concrete `(document_id, chunk_id, page/section,
   snippet)` records — chunks that were retrieved but never referenced by the LLM are not
   returned as citations.
6. **Memory** — both the user message and assistant answer are appended to Redis (hot, TTL'd,
   capped at `MEMORY_MAX_TURNS`, used to build the next prompt) and Postgres (`messages` table,
   the permanent audit record).

## Key design decisions

- **RRF over score blending for hybrid search.** Discussed above — avoids comparing
  incompatible similarity scales.
- **Two-stage retrieve-then-rerank instead of a single retrieval pass.** Broad recall is cheap
  to compute at scale (bi-encoder / BM25-style ranking); precision requires jointly encoding the
  query and each candidate, which is too expensive to run over an entire corpus but cheap over a
  narrowed candidate set.
- **Postgres full-text search instead of a dedicated search engine (e.g. Elasticsearch).** For
  the scale this reference implementation targets, Postgres's native `tsvector`/GIN indexing
  gives "real" keyword search without adding a fourth stateful service to operate. This is a
  documented trade-off, not an oversight — a very large corpus would eventually want a dedicated
  search engine.
- **Chunk boundaries respect parser-provided structure.** Chunking *within* a page/slide/section
  rather than across the whole document text keeps every chunk's citation metadata exact.
- **Redis serving three roles (memory, Celery broker, Celery result backend) via separate
  logical DBs.** Keeps the infra footprint small without conflating unrelated data — memory keys
  and Celery's internal bookkeeping never collide.
- **Celery worker with a process-local persistent asyncio loop.** Celery tasks are synchronous
  by contract, while the pipeline uses process-wide async SQLAlchemy, Qdrant and OpenAI clients.
  The worker reuses one event loop per worker process and closes async resources during shutdown,
  avoiding reuse of loop-bound connection pools across newly created event loops.
- **Local/S3 document storage abstraction.** Compose uses a local volume. Render's separate API
  and worker services use the same S3-compatible bucket because a local filesystem is not shared
  between services. Object keys are generated from server-side document IDs, not client filenames.
- **Reranker fails open, not closed.** A missing/unloadable cross-encoder model degrades
  retrieval quality slightly but never takes the chat endpoint down — a deliberate reliability
  choice for a component that depends on external model weights being reachable.
- **Citations are derived from the model's actual output, not just "top-k sent to the LLM".**
  Returning every retrieved chunk as a "citation" regardless of whether the model used it would
  overstate groundedness; parsing the `[n]` markers the model actually emitted ties citations to
  what was actually said.

## Known limitations / follow-up work

Documented explicitly rather than silently left out, in the interest of a fully honest scope:

- **No rate limiting** on auth, upload or chat endpoints — add a Redis-backed token bucket and
  abuse controls before opening the service to untrusted public traffic.
- **S3-compatible storage is a deployment option, not an object-store control plane.** Production
  operators still need to configure bucket access policies, encryption, backups, lifecycle and
  retention rules.
- **Single admin/user role split**, not fine-grained RBAC (e.g. per-document sharing/ACLs beyond
  "owner only").
- **No automatic retry/backoff on OpenAI rate limits** beyond the `tenacity` retry already on the
  embeddings call — the chat generation path does not currently retry on transient 429s.
- **Reranker model is downloaded at first use**, not baked into the Docker image — the first
  chat request after a fresh deploy pays a one-time model-download cost. Baking the model into
  the image is a reasonable production hardening step, deliberately left as a follow-up to keep
  the image build here simpler and network-independent at build time.
- **No support for scanned/image-only PDFs** (no OCR step) — `parse_pdf` raises a clear
  `ParsingError` in that case rather than silently returning nothing.
- **No multi-tenant document isolation beyond `owner_id`** — every document belongs to exactly
  one user; there's no "workspace" or "team" concept.
