import math

import pytest

from app.evaluation.metrics import (
    citation_precision_recall,
    hit_rate_at_k,
    ndcg_at_k,
    reciprocal_rank_at_k,
    term_coverage,
)


def test_retrieval_metrics_reward_relevant_sources_at_higher_ranks():
    ranked = ["irrelevant.pdf", "policy.pdf", "other.pdf"]
    relevant = {"policy.pdf"}

    assert hit_rate_at_k(ranked, relevant, k=2) == 1.0
    assert reciprocal_rank_at_k(ranked, relevant, k=3) == 0.5
    assert ndcg_at_k(ranked, relevant, k=3) == pytest.approx(1 / math.log2(3))


def test_retrieval_metrics_return_zero_when_no_relevant_source_is_found():
    ranked = ["one.pdf", "two.pdf"]
    relevant = {"expected.pdf"}

    assert hit_rate_at_k(ranked, relevant) == 0.0
    assert reciprocal_rank_at_k(ranked, relevant) == 0.0
    assert ndcg_at_k(ranked, relevant) == 0.0


def test_term_coverage_and_citation_precision_recall():
    assert term_coverage("Meals are capped at USD 65.", ["65", "USD", "receipt"]) == pytest.approx(2 / 3)
    assert term_coverage("The Q2 amount is USD 135,000.", ["135000"]) == 1.0
    precision, recall = citation_precision_recall(
        ["policy.pdf", "irrelevant.pdf"], {"policy.pdf"}
    )
    assert precision == 0.5
    assert recall == 1.0


def test_empty_reference_terms_and_citations_are_handled():
    assert term_coverage("any answer", []) == 1.0
    assert citation_precision_recall([], {"policy.pdf"}) == (0.0, 0.0)
