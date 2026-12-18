# API Reference

Base URL: `http://localhost:8000/api/v1`

Interactive, always-up-to-date docs are also served at `/docs` (Swagger UI) and `/redoc` once the
API is running. This document is a narrative companion to those, focused on things the OpenAPI
schema doesn't convey well: auth flow, streaming event format, and filter semantics.

All endpoints except `/health`, `/auth/register`, and `/auth/login` require a bearer token:

```
Authorization: Bearer <access_token>
```

---

## Auth

### `POST /auth/register`

```json
{ "email": "alice@acme.com", "password": "SuperSecret123!", "full_name": "Alice Chen" }
```
→ `201 Created`, returns the created user (no password field).

### `POST /auth/login`

```json
{ "email": "alice@acme.com", "password": "SuperSecret123!" }
```
→ `200 OK`
```json
{ "access_token": "...", "refresh_token": "...", "token_type": "bearer" }
```
Access tokens expire after `ACCESS_TOKEN_EXPIRE_MINUTES` (default 60); refresh tokens after
`REFRESH_TOKEN_EXPIRE_MINUTES` (default 7 days).

### `POST /auth/refresh`
```json
{ "refresh_token": "..." }
```
→ new access + refresh token pair.

### `GET /auth/me`
→ the authenticated user's profile.

---

## Documents

### `POST /documents/upload`

`multipart/form-data`, field name `file`. Accepts `.pdf`, `.docx`, `.pptx`, `.xlsx` up to
`MAX_UPLOAD_MB` (default 50MB).

→ `202 Accepted`
```json
{ "document_id": "…", "filename": "handbook.pdf", "status": "pending", "message": "Document accepted and queued for asynchronous ingestion." }
```

The document is not searchable yet at this point — poll `GET /documents/{id}` until
`status == "completed"` (or `"failed"`, with `error_message` set).

### `GET /documents`

Query params: `status` (optional: `pending`/`processing`/`completed`/`failed`), `limit`
(default 50, max 200), `offset`.

### `GET /documents/{document_id}`

Returns full document metadata including `chunk_count`, `page_count`, and `error_message` if
ingestion failed.

### `DELETE /documents/{document_id}`

Removes the document, its chunks (Postgres cascade), its vectors (Qdrant), and the stored file.
→ `204 No Content`.

---

## Chat

### `POST /chat/sessions`
Creates a new empty chat session. → the session object. (Sessions are also created implicitly by
the first message in `/chat` or `/chat/stream` if `session_id` is omitted.)

### `GET /chat/sessions`
Lists the caller's chat sessions, most recently updated first.

### `GET /chat/sessions/{session_id}/messages`
Full durable message history for a session (from Postgres — the permanent record, as opposed to
the Redis "hot" memory used internally for prompting).

### `POST /chat`  — non-streaming

```json
{
  "session_id": "optional-existing-session-uuid",
  "message": "How many days of PTO do employees accrue per month?",
  "filters": {
    "document_ids": ["optional list of UUIDs to restrict retrieval to"],
    "doc_types": ["pdf", "docx"],
    "page_number": 2
  },
  "top_k": 5
}
```

→ `200 OK`
```json
{
  "session_id": "…",
  "answer": "Employees accrue 1.5 days of PTO per month [1].",
  "citations": [
    {
      "document_id": "…",
      "chunk_id": "…",
      "filename": "acme_employee_handbook.pdf",
      "page_number": 1,
      "section_title": null,
      "snippet": "All full-time employees accrue 1.5 days of PTO per month, capped at 24 days...",
      "score": 0.041
    }
  ],
  "latency_ms": { "retrieval_ms": 42.1, "rerank_ms": 118.6, "llm_ms": 934.2 }
}
```

`filters` are all optional and combine with AND semantics. `top_k` overrides `RERANK_TOP_K` for
this request only.

### `POST /chat/stream` — Server-Sent Events

Same request body as `/chat`. Response is `text/event-stream`:

```
event: token
data: {"text": "Employees"}

event: token
data: {"text": " accrue"}

...

event: done
data: {"session_id": "…", "citations": [...], "latency_ms": {...}}
```

Consume with any SSE client, e.g. in JS:

```js
const resp = await fetch("/api/v1/chat/stream", { method: "POST", headers: {...}, body: JSON.stringify(payload) });
const reader = resp.body.getReader();
// parse `event:`/`data:` lines as they arrive
```

If generation fails mid-stream, an `event: error` is emitted instead of `done` and no chat turn
is persisted.

---

## Health

### `GET /health`
Liveness only — the process is up. No dependency checks. Used for container orchestration
liveness probes.

### `GET /health/ready`
Checks Postgres, Redis, and Qdrant connectivity.
```json
{ "status": "ok", "checks": { "postgres": "ok", "redis": "ok", "qdrant": "ok" } }
```
`status` is `"degraded"` if any dependency check fails; the response still returns `200` with the
per-dependency detail so callers can distinguish a full outage from a partial one.

---

## Observability

- Every response includes `X-Request-ID` and `X-Process-Time-Ms` headers.
- `GET /metrics` (Prometheus format) exposes generic HTTP metrics (via
  `prometheus-fastapi-instrumentator`) plus RAG-pipeline-specific histograms:
  `rag_retrieval_latency_seconds`, `rag_rerank_latency_seconds`, `rag_llm_latency_seconds`, and
  counters `rag_chat_requests_total{status=...}`, `rag_ingestion_jobs_total{doc_type,status}`.
- Structured JSON logs are emitted to stdout with a `request_id` bound to every log line for a
  given request (via `structlog.contextvars`), so a single request's API/retrieval/LLM stages can
  be traced together in any log aggregator.

See examples/requests.http (Link: https://github.com/sharanyasharma8/enterprise-rag/blob/master/examples/requests.http) for a runnable end-to-end walkthrough.
