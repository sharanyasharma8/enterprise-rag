"""Run the labeled RAG benchmark against a live Enterprise RAG deployment.

Usage from the backend container:
    python -m evaluation.run --api-base-url http://localhost:8000/api/v1

This intentionally uses live embeddings and generation. It is not part of the
offline unit-test suite because it consumes API quota and needs live services.
"""

import argparse
import asyncio
import json
import statistics
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx
from sqlalchemy import select

from app.chat.citations import extract_cited_sources
from app.chat.rag_chain import generate_answer
from app.config import get_settings
from app.db.session import AsyncSessionLocal
from app.evaluation.corpus import build_corpus
from app.evaluation.metrics import (
    citation_precision_recall,
    hit_rate_at_k,
    ndcg_at_k,
    reciprocal_rank_at_k,
    term_coverage,
)
from app.models.models import Document, DocumentStatus
from app.retrieval.hybrid_retriever import hybrid_retrieve
from app.retrieval.reranker import rerank

settings = get_settings()
BACKEND_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = Path(__file__).with_name("questions.json")
MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


async def _wait_for_ingestion(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    document_id: str,
    timeout_seconds: int,
) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while asyncio.get_running_loop().time() < deadline:
        response = await client.get(f"/documents/{document_id}", headers=headers)
        response.raise_for_status()
        document = response.json()
        if document["status"] == DocumentStatus.COMPLETED.value:
            return document
        if document["status"] == DocumentStatus.FAILED.value:
            raise RuntimeError(
                f"Ingestion failed for {document['filename']}: {document.get('error_message')}"
            )
        await asyncio.sleep(2)
    raise TimeoutError(f"Document ingestion timed out: {document_id}")


async def run_benchmark(api_base_url: str, timeout_seconds: int, keep_documents: bool) -> dict:
    questions = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    run_id = uuid.uuid4().hex[:12]
    email = f"rag-eval-{run_id}@example.test"
    password = f"Eval-{uuid.uuid4().hex}-Pass9!"
    uploaded_ids: list[str] = []
    started_at = datetime.now(UTC)

    async with httpx.AsyncClient(base_url=api_base_url.rstrip("/"), timeout=120) as client:
        register = await client.post(
            "/auth/register",
            json={"email": email, "password": password, "full_name": "RAG Evaluation"},
        )
        register.raise_for_status()

        login = await client.post("/auth/login", json={"email": email, "password": password})
        login.raise_for_status()
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        me = await client.get("/auth/me", headers=headers)
        me.raise_for_status()
        owner_id = uuid.UUID(me.json()["id"])

        import tempfile

        with tempfile.TemporaryDirectory(prefix="enterprise-rag-eval-") as temp_dir:
            corpus_paths = build_corpus(temp_dir)
            for path in corpus_paths:
                response = await client.post(
                    "/documents/upload",
                    headers=headers,
                    files={
                        "file": (
                            path.name,
                            path.read_bytes(),
                            MIME_TYPES[path.suffix.lower()],
                        )
                    },
                )
                response.raise_for_status()
                document_id = response.json()["document_id"]
                uploaded_ids.append(document_id)
                await _wait_for_ingestion(client, headers, document_id, timeout_seconds)

        async with AsyncSessionLocal() as db:
            document_result = await db.execute(
                select(Document).where(
                    Document.owner_id == owner_id,
                    Document.filename.in_([path.name for path in corpus_paths]),
                )
            )
            documents = {document.filename: document for document in document_result.scalars().all()}

            missing = {path.name for path in corpus_paths} - set(documents)
            if missing:
                raise RuntimeError(f"Uploaded evaluation documents missing from Postgres: {sorted(missing)}")

            results = []
            for example in questions:
                query = example["query"]
                expected_source = example["expected_source"]
                relevant_sources = {expected_source}

                retrieval_started = asyncio.get_running_loop().time()
                candidates = await hybrid_retrieve(
                    db=db,
                    query=query,
                    owner_id=owner_id,
                    top_k=settings.RETRIEVAL_TOP_K,
                )
                hybrid_ms = (asyncio.get_running_loop().time() - retrieval_started) * 1000

                rerank_started = asyncio.get_running_loop().time()
                reranked = rerank(query, candidates, top_k=settings.RERANK_TOP_K)
                rerank_ms = (asyncio.get_running_loop().time() - rerank_started) * 1000

                generation_started = asyncio.get_running_loop().time()
                answer = await generate_answer([], query, reranked)
                generation_ms = (asyncio.get_running_loop().time() - generation_started) * 1000

                citations = extract_cited_sources(answer, reranked)
                hybrid_sources = [chunk.filename for chunk in candidates]
                reranked_sources = [chunk.filename for chunk in reranked]
                cited_sources = [citation.filename for citation in citations]
                citation_precision, citation_recall = citation_precision_recall(
                    cited_sources, relevant_sources
                )
                keyword_coverage = term_coverage(answer, example.get("required_terms", []))

                results.append(
                    {
                        "id": example["id"],
                        "query": query,
                        "expected_source": expected_source,
                        "hybrid_hit_at_5": hit_rate_at_k(hybrid_sources, relevant_sources, 5),
                        "hybrid_mrr_at_5": reciprocal_rank_at_k(hybrid_sources, relevant_sources, 5),
                        "hybrid_ndcg_at_5": ndcg_at_k(hybrid_sources, relevant_sources, 5),
                        "reranked_hit_at_5": hit_rate_at_k(reranked_sources, relevant_sources, 5),
                        "reranked_mrr_at_5": reciprocal_rank_at_k(reranked_sources, relevant_sources, 5),
                        "reranked_ndcg_at_5": ndcg_at_k(reranked_sources, relevant_sources, 5),
                        "citation_precision": citation_precision,
                        "citation_recall": citation_recall,
                        "answer_term_coverage": keyword_coverage,
                        "hybrid_sources": hybrid_sources[:5],
                        "reranked_sources": reranked_sources,
                        "cited_sources": cited_sources,
                        "answer": answer,
                        "latency_ms": {
                            "retrieval": round(hybrid_ms, 1),
                            "rerank": round(rerank_ms, 1),
                            "generation": round(generation_ms, 1),
                        },
                    }
                )

            def mean(key: str) -> float:
                values = [item[key] for item in results]
                return round(statistics.mean(values), 4) if values else 0.0

            latencies = sorted(
                item["latency_ms"]["retrieval"]
                + item["latency_ms"]["rerank"]
                + item["latency_ms"]["generation"]
                for item in results
            )
            p95_index = min(len(latencies) - 1, max(0, int(0.95 * len(latencies)) - 1))
            summary = {
                "question_count": len(results),
                "hybrid_hit_rate_at_5": mean("hybrid_hit_at_5"),
                "hybrid_mrr_at_5": mean("hybrid_mrr_at_5"),
                "hybrid_ndcg_at_5": mean("hybrid_ndcg_at_5"),
                "reranked_hit_rate_at_5": mean("reranked_hit_at_5"),
                "reranked_mrr_at_5": mean("reranked_mrr_at_5"),
                "reranked_ndcg_at_5": mean("reranked_ndcg_at_5"),
                "citation_precision": mean("citation_precision"),
                "citation_recall": mean("citation_recall"),
                "answer_term_coverage": mean("answer_term_coverage"),
                "total_latency_p95_ms": round(latencies[p95_index], 1) if latencies else 0.0,
            }

            report = {
                "run_id": run_id,
                "started_at": started_at.isoformat(),
                "completed_at": datetime.now(UTC).isoformat(),
                "api_base_url": api_base_url,
                "model": settings.OPENAI_CHAT_MODEL,
                "embedding_model": settings.OPENAI_EMBEDDING_MODEL,
                "reranker_enabled": settings.RERANKER_ENABLED,
                "summary": summary,
                "results": results,
            }

    reports_dir = Path("evaluation/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"rag-evaluation-{run_id}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)

    if not keep_documents and uploaded_ids:
        async with httpx.AsyncClient(base_url=api_base_url.rstrip("/"), timeout=60) as cleanup_client:
            cleanup_headers = {"Authorization": f"Bearer {token}"}
            for document_id in uploaded_ids:
                await cleanup_client.delete(f"/documents/{document_id}", headers=cleanup_headers)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Enterprise RAG retrieval and citations.")
    parser.add_argument(
        "--api-base-url",
        default="http://localhost:8000/api/v1",
        help="Base URL including the API prefix.",
    )
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--keep-documents", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    report = asyncio.run(run_benchmark(args.api_base_url, args.timeout_seconds, args.keep_documents))
    print(json.dumps({"summary": report["summary"], "report_path": report["report_path"]}, indent=2))

    if args.strict:
        summary = report["summary"]
        required = (
            summary["reranked_hit_at_5"] >= 0.80
            and summary["citation_precision"] >= 0.80
            and summary["answer_term_coverage"] >= 0.80
        )
        if not required:
            raise SystemExit("RAG quality gates failed. Inspect the report before changing thresholds.")


if __name__ == "__main__":
    main()
