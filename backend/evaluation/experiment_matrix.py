"""Controlled embedding-model and chunking experiments for the labelled RAG corpus."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import statistics
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from openai import AsyncOpenAI

from app.evaluation.corpus import build_corpus
from app.evaluation.metrics import hit_rate_at_k, ndcg_at_k, reciprocal_rank_at_k
from app.ingestion.dispatch import doc_type_from_extension, parse_document
from app.ingestion.parsers.base import RawSegment

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = ROOT / "evaluation" / "embedding-experiments.json"
DEFAULT_QUESTIONS = ROOT / "app" / "evaluation" / "questions.json"
DEFAULT_OUTPUT = ROOT / "evaluation" / "reports" / "embedding-experiments"
STRATEGIES = {"production", "sentence", "paragraph"}


@dataclass(frozen=True)
class ExperimentChunk:
    content: str
    filename: str
    page_number: int | None
    section_title: str | None
    token_count: int


def load_encoding():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def _token_count(text: str, encoding: Any) -> int:
    return len(encoding.encode(text))


def _token_windows(text: str, size: int, overlap: int, encoding: Any) -> list[str]:
    tokens = encoding.encode(text)
    if not tokens:
        return []
    if len(tokens) <= size:
        return [text]
    pieces = []
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        pieces.append(encoding.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return pieces


def _pack_text_units(
    units: list[str],
    size: int,
    overlap: int,
    encoding: Any,
) -> list[str]:
    """Pack sentences/paragraphs without crossing parser-provided boundaries."""
    chunks = []
    start = 0
    while start < len(units):
        end = start
        current = []
        current_tokens = 0
        while end < len(units):
            unit_tokens = _token_count(units[end], encoding)
            if current and current_tokens + unit_tokens > size:
                break
            if unit_tokens > size:
                if current:
                    break
                chunks.extend(_token_windows(units[end], size, overlap, encoding))
                end += 1
                break
            current.append(units[end])
            current_tokens += unit_tokens
            end += 1
        if current:
            chunks.append("\n".join(current))
        if end >= len(units):
            break
        next_start = end
        overlap_tokens = 0
        while next_start > start and overlap_tokens < overlap:
            next_start -= 1
            overlap_tokens += _token_count(units[next_start], encoding)
        start = max(start + 1, next_start)
    return chunks


def chunk_segment(
    segment: RawSegment,
    *,
    strategy: str,
    size: int,
    overlap: int,
    encoding: Any,
) -> list[str]:
    if strategy == "production":
        return _token_windows(segment.text, size, overlap, encoding)
    if strategy == "sentence":
        units = [
            value.strip()
            for value in re.split(r"(?<=[.!?])\s+", segment.text.strip())
            if value.strip()
        ]
        return _pack_text_units(units or [segment.text], size, overlap, encoding)
    if strategy == "paragraph":
        units = [
            value.strip()
            for value in re.split(r"\n\s*\n|\r\n\s*\r\n", segment.text.strip())
            if value.strip()
        ]
        if len(units) == 1:
            units = [value.strip() for value in segment.text.splitlines() if value.strip()]
        return _pack_text_units(units or [segment.text], size, overlap, encoding)
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def build_chunks(
    documents: list[tuple[str, list[RawSegment]]],
    *,
    strategy: str,
    size: int,
    overlap: int,
    encoding: Any | None = None,
) -> list[ExperimentChunk]:
    if size < 1:
        raise ValueError("chunk size must be at least one token")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk overlap must be non-negative and smaller than chunk size")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    encoding = encoding or load_encoding()
    chunks = []
    for filename, segments in documents:
        for segment in segments:
            for text in chunk_segment(
                segment, strategy=strategy, size=size, overlap=overlap, encoding=encoding
            ):
                if text.strip():
                    chunks.append(
                        ExperimentChunk(
                            content=text,
                            filename=filename,
                            page_number=segment.page_number,
                            section_title=segment.section_title,
                            token_count=_token_count(text, encoding),
                        )
                    )
    return chunks


def load_documents(output_dir: Path) -> list[tuple[str, list[RawSegment]]]:
    paths = build_corpus(output_dir)
    documents = []
    for path in paths:
        doc_type = doc_type_from_extension(path.name)
        segments = parse_document(str(path), doc_type)
        documents.append((path.name, segments))
    return documents


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = math.fsum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(math.fsum(value * value for value in left))
    right_norm = math.sqrt(math.fsum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


async def _embed_missing(
    client: AsyncOpenAI,
    *,
    model: str,
    texts: list[str],
    cache: dict[tuple[str, str], list[float]],
    batch_size: int,
) -> int:
    missing = []
    seen = set()
    for text in texts:
        key = (model, hashlib.sha256(text.encode("utf-8")).hexdigest())
        if key not in cache and key not in seen:
            missing.append((key, text))
            seen.add(key)
    token_count = 0
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        response = await client.embeddings.create(
            model=model,
            input=[text for _, text in batch],
        )
        ordered_items = sorted(response.data, key=lambda item: item.index)
        for item, (key, _) in zip(ordered_items, batch, strict=True):
            cache[key] = item.embedding
        if response.usage is not None:
            token_count += int(response.usage.prompt_tokens)
    return token_count


def _cached_vector(
    cache: dict[tuple[str, str], list[float]],
    model: str,
    text: str,
) -> list[float]:
    key = (model, hashlib.sha256(text.encode("utf-8")).hexdigest())
    return cache[key]


def _evaluate_question(
    query: dict[str, Any],
    chunks: list[ExperimentChunk],
    chunk_vectors: list[list[float]],
    query_vector: list[float],
    top_k: int,
) -> dict[str, Any]:
    scored = [
        (index, _cosine_similarity(query_vector, vector))
        for index, vector in enumerate(chunk_vectors)
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    ranked_sources = []
    seen_sources = set()
    ranked_chunks = []
    for index, score in scored:
        chunk = chunks[index]
        ranked_chunks.append(
            {
                "filename": chunk.filename,
                "score": round(score, 6),
                "page_number": chunk.page_number,
                "section_title": chunk.section_title,
                "chunk_index": index,
            }
        )
        if chunk.filename not in seen_sources:
            ranked_sources.append(chunk.filename)
            seen_sources.add(chunk.filename)
        if len(ranked_sources) >= top_k:
            break

    relevant = {query["expected_source"]}
    return {
        "question_id": query["id"],
        "expected_source": query["expected_source"],
        "ranked_sources": ranked_sources,
        "top_chunks": ranked_chunks[:top_k],
        "hit_rate_at_5": hit_rate_at_k(ranked_sources, relevant, k=top_k),
        "mrr_at_5": reciprocal_rank_at_k(ranked_sources, relevant, k=top_k),
        "ndcg_at_5": ndcg_at_k(ranked_sources, relevant, k=top_k),
    }


def _validate_matrix(matrix: dict[str, Any]) -> dict[str, Any]:
    models = matrix.get("embedding_models")
    sizes = matrix.get("chunk_sizes")
    overlaps = matrix.get("overlaps")
    strategies = matrix.get("strategies")
    top_k = matrix.get("top_k", 5)
    batch_size = matrix.get("batch_size", 64)
    if not isinstance(models, list) or not models or any(not isinstance(x, str) or not x for x in models):
        raise ValueError("embedding_models must be a non-empty list of model names")
    if not isinstance(sizes, list) or not sizes or any(type(x) is not int or x < 1 for x in sizes):
        raise ValueError("chunk_sizes must be a non-empty list of positive integers")
    if not isinstance(overlaps, list) or not overlaps or any(type(x) is not int or x < 0 for x in overlaps):
        raise ValueError("overlaps must be a non-empty list of non-negative integers")
    if not isinstance(strategies, list) or not strategies or any(x not in STRATEGIES for x in strategies):
        raise ValueError(f"strategies must be selected from {sorted(STRATEGIES)}")
    for size in sizes:
        if any(overlap >= size for overlap in overlaps):
            raise ValueError(f"every overlap must be smaller than every chunk size (size={size})")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(batch_size) is not int or batch_size < 1 or batch_size > 2048:
        raise ValueError("batch_size must be between 1 and 2048")
    return {
        "embedding_models": models,
        "chunk_sizes": sizes,
        "overlaps": overlaps,
        "strategies": strategies,
        "top_k": top_k,
        "batch_size": batch_size,
    }


def _aggregate(per_question: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "hit_rate_at_5": round(statistics.fmean(row["hit_rate_at_5"] for row in per_question), 4),
        "mrr_at_5": round(statistics.fmean(row["mrr_at_5"] for row in per_question), 4),
        "ndcg_at_5": round(statistics.fmean(row["ndcg_at_5"] for row in per_question), 4),
    }


async def run_matrix(
    *,
    matrix_path: Path = DEFAULT_MATRIX,
    questions_path: Path = DEFAULT_QUESTIONS,
    output_dir: Path = DEFAULT_OUTPUT,
    run_id: str | None = None,
) -> dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required to run embedding experiments")
    matrix = _validate_matrix(json.loads(matrix_path.read_text(encoding="utf-8")))
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not questions or any(
        not isinstance(item.get("id"), str)
        or not isinstance(item.get("query"), str)
        or not isinstance(item.get("expected_source"), str)
        for item in questions
    ):
        raise ValueError("Evaluation questions need id, query and expected_source fields")

    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple[str, str], list[float]] = {}
    results = []
    total_embedding_tokens = {}
    started = time.perf_counter()

    import tempfile

    with tempfile.TemporaryDirectory(prefix="enterprise-rag-experiments-") as temp_dir:
        documents = load_documents(Path(temp_dir))
        client = AsyncOpenAI(api_key=api_key)
        try:
            for model in matrix["embedding_models"]:
                query_texts = [item["query"] for item in questions]
                query_tokens = await _embed_missing(
                    client,
                    model=model,
                    texts=query_texts,
                    cache=cache,
                    batch_size=matrix["batch_size"],
                )
                model_tokens = query_tokens

                for strategy in matrix["strategies"]:
                    for size in matrix["chunk_sizes"]:
                        for overlap in matrix["overlaps"]:
                            chunks = build_chunks(
                                documents,
                                strategy=strategy,
                                size=size,
                                overlap=overlap,
                            )
                            doc_tokens = await _embed_missing(
                                client,
                                model=model,
                                texts=[chunk.content for chunk in chunks],
                                cache=cache,
                                batch_size=matrix["batch_size"],
                            )
                            model_tokens += doc_tokens
                            vectors = [
                                _cached_vector(cache, model, chunk.content)
                                for chunk in chunks
                            ]
                            per_question = []
                            for question in questions:
                                query_vector = _cached_vector(cache, model, question["query"])
                                per_question.append(
                                    _evaluate_question(
                                        question,
                                        chunks,
                                        vectors,
                                        query_vector,
                                        matrix["top_k"],
                                    )
                                )
                            results.append(
                                {
                                    "embedding_model": model,
                                    "chunking_strategy": strategy,
                                    "chunk_size_tokens": size,
                                    "overlap_tokens": overlap,
                                    "document_chunk_count": len(chunks),
                                    "mean_chunk_tokens": round(
                                        statistics.fmean(chunk.token_count for chunk in chunks), 2
                                    ) if chunks else 0,
                                    "metrics": _aggregate(per_question),
                                    "questions": per_question,
                                }
                            )
                total_embedding_tokens[model] = model_tokens
        finally:
            await client.close()

    results.sort(
        key=lambda item: (
            item["embedding_model"],
            -item["metrics"]["ndcg_at_5"],
            -item["metrics"]["mrr_at_5"],
            -item["metrics"]["hit_rate_at_5"],
        )
    )
    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "dataset_path": str(questions_path),
        "dataset_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
        "question_count": len(questions),
        "matrix": matrix,
        "experiment_count": len(results),
        "embedding_tokens_by_model": total_embedding_tokens,
        "duration_seconds": round(time.perf_counter() - started, 2),
        "results": results,
        "limitations": [
            "This experiment compares embedding retrieval and chunking only; it does not generate answers.",
            "It uses the deterministic synthetic four-format corpus and its 20 labelled questions.",
            "It ranks retrieved chunks and de-duplicates source filenames before calculating document-level retrieval metrics.",
            "It does not measure Qdrant, PostgreSQL, hybrid fusion, reranking, citation quality, generation quality or production latency.",
            "No baseline or winning configuration is selected automatically; review the measured trade-offs before changing defaults.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{run_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Embedding and chunking experiment results",
        "",
        f"- Run: {run_id}",
        f"- Questions: {len(questions)}",
        f"- Experiments: {len(results)}",
        f"- Embedding token usage: {json.dumps(total_embedding_tokens, sort_keys=True)}",
        "",
        "| Embedding model | Strategy | Chunk size | Overlap | Chunks | HitRate@5 | MRR@5 | nDCG@5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        metrics = item["metrics"]
        lines.append(
            f"| {item['embedding_model']} | {item['chunking_strategy']} | "
            f"{item['chunk_size_tokens']} | {item['overlap_tokens']} | "
            f"{item['document_chunk_count']} | {metrics['hit_rate_at_5']:.4f} | "
            f"{metrics['mrr_at_5']:.4f} | {metrics['ndcg_at_5']:.4f} |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {line}" for line in summary["limitations"])
    (output_dir / f"{run_id}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare embedding models and chunking settings on the RAG evaluation corpus.")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    try:
        summary = asyncio.run(
            run_matrix(
                matrix_path=args.matrix,
                questions_path=args.questions,
                output_dir=args.output_dir,
                run_id=args.run_id,
            )
        )
    except Exception as exc:
        print(f"Embedding experiment failed: {type(exc).__name__}: {exc}")
        return 1
    print(json.dumps({"run_id": summary["run_id"], "experiments": summary["experiment_count"], "questions": summary["question_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
