"""
Prometheus metrics. Exposed at /metrics (wired up in main.py via
prometheus-fastapi-instrumentator for the generic HTTP metrics), plus
hand-rolled histograms here for the RAG-pipeline-specific stages the
instrumentator can't see: retrieval time, rerank time, and LLM time.
"""
from prometheus_client import Counter, Histogram

RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_latency_seconds",
    "Time spent in hybrid retrieval (vector + keyword search + fusion)",
)
RERANK_LATENCY = Histogram(
    "rag_rerank_latency_seconds",
    "Time spent in cross-encoder reranking",
)
LLM_LATENCY = Histogram(
    "rag_llm_latency_seconds",
    "Time spent waiting on the LLM for a full generation",
)
CHAT_REQUESTS_TOTAL = Counter(
    "rag_chat_requests_total",
    "Total number of chat requests processed",
    labelnames=("status",),
)
INGESTION_JOBS_TOTAL = Counter(
    "rag_ingestion_jobs_total",
    "Total number of document ingestion jobs",
    labelnames=("doc_type", "status"),
)
