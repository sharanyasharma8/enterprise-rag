"""Deterministic retrieval and answer-evaluation metrics."""

import math
import re
from collections.abc import Sequence


def hit_rate_at_k(ranked_sources: Sequence[str], relevant_sources: set[str], k: int = 5) -> float:
    if not relevant_sources:
        return 0.0
    return float(any(source in relevant_sources for source in ranked_sources[:k]))


def reciprocal_rank_at_k(
    ranked_sources: Sequence[str], relevant_sources: set[str], k: int = 5
) -> float:
    for rank, source in enumerate(ranked_sources[:k], start=1):
        if source in relevant_sources:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_sources: Sequence[str], relevant_sources: set[str], k: int = 5) -> float:
    if not relevant_sources:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, source in enumerate(ranked_sources[:k], start=1)
        if source in relevant_sources
    )
    ideal_count = min(len(relevant_sources), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def term_coverage(answer: str, required_terms: Sequence[str]) -> float:
    """Case-insensitive answer-keyword coverage; tolerate thousands separators."""
    if not required_terms:
        return 1.0
    normalized = re.sub(r"(?<=\d),(?=\d)", "", answer.casefold())
    found = sum(term.casefold() in normalized for term in required_terms)
    return found / len(required_terms)


def citation_precision_recall(
    cited_sources: Sequence[str], relevant_sources: set[str]
) -> tuple[float, float]:
    if not cited_sources:
        return 0.0, 0.0
    relevant_citations = sum(source in relevant_sources for source in cited_sources)
    precision = relevant_citations / len(cited_sources)
    recall = relevant_citations / len(relevant_sources) if relevant_sources else 0.0
    return precision, recall


def unsupported_claim_rate(unsupported_claim_count: int, factual_claim_count: int) -> float | None:
    """Return the judge-estimated unsupported share, or None when no claims were counted.

    This is an LLM-judge proxy, not a ground-truth hallucination rate.
    """
    if factual_claim_count < 0 or unsupported_claim_count < 0:
        raise ValueError("Claim counts cannot be negative.")
    if unsupported_claim_count > factual_claim_count:
        raise ValueError("Unsupported claims cannot exceed factual claims.")
    if factual_claim_count == 0:
        return None
    return round(unsupported_claim_count / factual_claim_count, 4)
