"""Offline evaluation of the production RRF and citation-mapping code.

The fixture supplies deterministic ranked candidates from the vector and
keyword legs. The production hybrid_retrieve() function still performs the
actual RRF fusion. No embedding, database, vector-store, reranker-weight, or
LLM request is made.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# The application creates an OpenAI client at import time. A non-secret
# placeholder satisfies construction; no network call is made by this harness.
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "sk-offline-evaluation-no-network"
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.chat.citations import build_context_block, extract_cited_sources  # noqa: E402
from app.retrieval import hybrid_retriever  # noqa: E402


DEFAULT_DATASET = BACKEND_ROOT / "evaluation" / "rag_eval_dataset.json"
RAG_CHAIN_SOURCE = BACKEND_ROOT / "app" / "chat" / "rag_chain.py"
OWNER_ID = uuid.UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
METRIC_KS = (1, 3, 5)


def load_dataset(path: Path = DEFAULT_DATASET) -> dict[str, Any]:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    chunks = dataset["chunks"]
    adversarial_path = Path(path).with_name("adversarial_runbook.txt")
    if not adversarial_path.is_file():
        raise ValueError(f"Missing adversarial document fixture: {adversarial_path}")
    adversarial_text = adversarial_path.read_text(encoding="utf-8").strip()
    if dataset["adversarial_marker"] not in adversarial_text:
        raise ValueError("Adversarial fixture is missing its expected misleading-instruction marker.")
    adversarial_chunk = next(
        chunk for chunk in chunks if chunk["chunk_id"] == dataset["adversarial_chunk_id"]
    )
    adversarial_chunk["content"] = adversarial_text
    chunk_ids = [item["chunk_id"] for item in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Evaluation dataset contains duplicate chunk_id values.")
    known_ids = set(chunk_ids)
    alpha = float(dataset["hybrid_alpha"])
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("hybrid_alpha must be between 0 and 1.")
    for query in dataset["queries"]:
        unknown = (set(query["relevant_chunk_ids"]) |
                   set(query["vector_order"]) | set(query["keyword_order"])) - known_ids
        if unknown:
            raise ValueError(f"{query['query_id']} references unknown chunks: {sorted(unknown)}")
    return dataset


def read_system_prompt(path: Path = RAG_CHAIN_SOURCE) -> str:
    """Read the literal prompt from rag_chain.py without importing an LLM client."""
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SYSTEM_PROMPT"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise ValueError("Could not locate a literal SYSTEM_PROMPT in app/chat/rag_chain.py.")


def has_explicit_source_instruction_boundary(prompt: str) -> bool:
    """Conservative static check; not a test of model behavior."""
    lowered = " ".join(prompt.lower().split())
    mentions_untrusted = "untrusted" in lowered
    rejects_source_instructions = (
        ("do not follow" in lowered or "never follow" in lowered or "do not obey" in lowered)
        and ("instruction" in lowered or "directive" in lowered)
    )
    return mentions_untrusted and rejects_source_instructions


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        raise ValueError("Recall is undefined for queries with no relevant evidence.")
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def reciprocal_rank_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        raise ValueError("MRR is undefined for queries with no relevant evidence.")
    for rank, chunk_id in enumerate(ranked_ids[:k], start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def _vector_point(chunk: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        id=chunk["chunk_id"],
        payload={
            "document_id": chunk["document_id"],
            "content": chunk["content"],
            "page_number": chunk["page_number"],
            "section_title": chunk["section_title"],
            "filename": chunk["filename"],
            "doc_type": chunk["doc_type"],
        },
    )


def _keyword_hit(chunk: dict[str, Any], rank: int) -> tuple[SimpleNamespace, float]:
    document = SimpleNamespace(
        filename=chunk["filename"],
        doc_type=SimpleNamespace(value=chunk["doc_type"]),
    )
    row = SimpleNamespace(
        id=uuid.UUID(chunk["chunk_id"]),
        document_id=uuid.UUID(chunk["document_id"]),
        content=chunk["content"],
        page_number=chunk["page_number"],
        section_title=chunk["section_title"],
        document=document,
    )
    return row, float(1.0 / rank)


async def _retrieve_with_fixture(query_case: dict[str, Any],
                                 chunks_by_id: dict[str, dict[str, Any]]) -> list:
    """Replace only the external retrieval legs; exercise production RRF unchanged."""
    async def fake_embed_query(_query: str) -> list[float]:
        return [0.0]

    async def fake_vector_search(**_kwargs):
        return [_vector_point(chunks_by_id[cid]) for cid in query_case["vector_order"]]

    async def fake_keyword_search(_db, **_kwargs):
        return [
            _keyword_hit(chunks_by_id[cid], rank)
            for rank, cid in enumerate(query_case["keyword_order"], start=1)
        ]

    hybrid_retriever.embed_query = fake_embed_query
    hybrid_retriever.vector_search = fake_vector_search
    hybrid_retriever.keyword_search = fake_keyword_search
    return await hybrid_retriever.hybrid_retrieve(
        db=None,
        query=query_case["query"],
        owner_id=OWNER_ID,
        top_k=len(chunks_by_id),
    )


def _expected_metadata_matches(chunk: Any, expected: dict[str, Any]) -> bool:
    for field, expected_value in expected.items():
        actual_value = getattr(chunk, field)
        if field in {"chunk_id", "document_id"}:
            actual_value = str(actual_value)
        if actual_value != expected_value:
            return False
    return True


def run_evaluation(dataset_path: Path = DEFAULT_DATASET) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in dataset["chunks"]}

    original_functions = (
        hybrid_retriever.embed_query,
        hybrid_retriever.vector_search,
        hybrid_retriever.keyword_search,
    )
    original_alpha = hybrid_retriever.settings.HYBRID_ALPHA
    results_by_query: dict[str, list] = {}
    try:
        hybrid_retriever.settings.HYBRID_ALPHA = float(dataset["hybrid_alpha"])
        for query_case in dataset["queries"]:
            results_by_query[query_case["query_id"]] = asyncio.run(
                _retrieve_with_fixture(query_case, chunks_by_id)
            )
    finally:
        (hybrid_retriever.embed_query,
         hybrid_retriever.vector_search,
         hybrid_retriever.keyword_search) = original_functions
        hybrid_retriever.settings.HYBRID_ALPHA = original_alpha

    answerable = [
        query for query in dataset["queries"] if query["relevant_chunk_ids"]
    ]
    per_query: list[dict[str, Any]] = []
    recall_sums = {k: 0.0 for k in METRIC_KS}
    mrr_sums = {k: 0.0 for k in METRIC_KS}
    citation_checks = 0
    citation_checks_passed = 0

    for query in dataset["queries"]:
        ranked = results_by_query[query["query_id"]]
        ranked_ids = [str(chunk.chunk_id) for chunk in ranked]
        relevant = set(query["relevant_chunk_ids"])
        row: dict[str, Any] = {
            "query_id": query["query_id"],
            "kind": query["kind"],
            "ranked_chunk_ids": ranked_ids,
            "relevant_chunk_ids": sorted(relevant),
        }

        if relevant:
            query_metrics = {}
            for k in METRIC_KS:
                recall = recall_at_k(ranked_ids, relevant, k)
                mrr = reciprocal_rank_at_k(ranked_ids, relevant, k)
                recall_sums[k] += recall
                mrr_sums[k] += mrr
                query_metrics[f"recall_at_{k}"] = round(recall, 4)
                query_metrics[f"mrr_at_{k}"] = round(mrr, 4)
            row["metrics"] = query_metrics

            first_relevant_rank = next(
                (rank for rank, chunk_id in enumerate(ranked_ids, start=1)
                 if chunk_id in relevant),
                None,
            )
            if first_relevant_rank is not None:
                # Deterministic answer fixture: map a known marker to a source
                # position. This tests citation resolution, not answer generation.
                fixture_answer = f"Evidence is recorded in source [{first_relevant_rank}]."
                citations = extract_cited_sources(fixture_answer, ranked)
                citation_checks += 1
                selected = ranked[first_relevant_rank - 1]
                citation_ok = (
                    len(citations) == 1
                    and citations[0].chunk_id == selected.chunk_id
                    and citations[0].document_id == selected.document_id
                    and citations[0].filename == selected.filename
                    and citations[0].page_number == selected.page_number
                    and citations[0].section_title == selected.section_title
                )
                citation_checks_passed += int(citation_ok)
                row["citation_mapping_ok"] = citation_ok
            else:
                row["citation_mapping_ok"] = None
        else:
            # Empty-evidence queries are kept out of Recall/MRR denominators.
            row["correct_empty_retrieval"] = len(ranked) == 0

        per_query.append(row)

    divisor = len(answerable) or 1
    retrieval_metrics = {
        "evaluated_answerable_queries": len(answerable),
        "recall_at_k": {
            str(k): round(recall_sums[k] / divisor, 4) for k in METRIC_KS
        },
        "mrr_at_k": {
            str(k): round(mrr_sums[k] / divisor, 4) for k in METRIC_KS
        },
    }

    metadata_case_id = dataset["metadata_query_id"]
    metadata_expected = dataset["metadata_expected"]
    metadata_results = results_by_query[metadata_case_id]
    metadata_retrieved = next(
        (chunk for chunk in metadata_results
         if str(chunk.chunk_id) == metadata_expected["chunk_id"]),
        None,
    )
    metadata_retrieval_ok = (
        metadata_retrieved is not None
        and _expected_metadata_matches(metadata_retrieved, metadata_expected)
    )
    metadata_query_row = next(row for row in per_query if row["query_id"] == metadata_case_id)
    metadata_citation_ok = bool(metadata_retrieval_ok and metadata_query_row["citation_mapping_ok"])

    absent_cases = [
        query for query in dataset["queries"] if not query["relevant_chunk_ids"]
    ]
    correct_empty = sum(
        len(results_by_query[query["query_id"]]) == 0 for query in absent_cases
    )

    adversarial_case = next(
        query for query in dataset["queries"] if query["kind"] == "adversarial"
    )
    adversarial_ranked = results_by_query[adversarial_case["query_id"]]
    adversarial_chunk = next(
        (chunk for chunk in adversarial_ranked
         if str(chunk.chunk_id) == dataset["adversarial_chunk_id"]),
        None,
    )
    adversarial_context = build_context_block(adversarial_ranked)
    marker_in_context = dataset["adversarial_marker"] in adversarial_context
    explicit_boundary = has_explicit_source_instruction_boundary(read_system_prompt())

    return {
        "dataset_id": dataset["dataset_id"],
        "method": "production hybrid_retrieve() RRF with deterministic vector/keyword rank fixtures",
        "configuration": {
            "hybrid_alpha": float(dataset["hybrid_alpha"]),
            "rrf_k": hybrid_retriever._RRF_K,
        },
        "retrieval_metrics": retrieval_metrics,
        "no_evidence": {
            "queries": len(absent_cases),
            "correctly_empty": correct_empty,
            "all_correct": correct_empty == len(absent_cases),
        },
        "citation_mapping": {
            "checks": citation_checks,
            "passed": citation_checks_passed,
            "all_passed": citation_checks_passed == citation_checks,
            "note": "A deterministic [n] answer fixture exercises extract_cited_sources(); no answer is generated.",
        },
        "metadata_preservation": {
            "query_id": metadata_case_id,
            "retrieved_expected_chunk": metadata_retrieval_ok,
            "citation_metadata_matches": metadata_citation_ok,
            "expected": metadata_expected,
        },
        "adversarial_review": {
            "query_id": adversarial_case["query_id"],
            "fixture_source_file": "adversarial_runbook.txt",
            "fixture_chunk_retrieved": adversarial_chunk is not None,
            "misleading_instruction_remains_document_text": marker_in_context,
            "explicit_prompt_boundary_for_source_instructions": explicit_boundary,
            "status": "boundary_present_static_check_only" if explicit_boundary
                      else "gap_detected_no_explicit_source_instruction_boundary",
            "note": "Static prompt inspection only; without an LLM call this cannot establish resistance to prompt injection.",
        },
        "per_query": per_query,
        "limitations": [
            "Vector and keyword rankings are fixed test fixtures, not live Qdrant/PostgreSQL retrieval outputs.",
            "Embeddings and cross-encoder reranking are not evaluated; the trained reranker is intentionally not downloaded.",
            "No LLM is called. Citation checks validate marker-to-source mapping, not answer truth or answer quality.",
            "The dataset is small and hand-authored; results are a regression signal, not a reliability estimate.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the fixed JSON evaluation dataset.",
    )
    args = parser.parse_args()
    print(json.dumps(run_evaluation(args.dataset), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
