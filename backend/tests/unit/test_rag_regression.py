from app.evaluation.regression import compare_metrics, compare_report


def test_quality_and_latency_regressions_are_detected():
    result = compare_metrics(
        {
            "reranked_hit_rate_at_5": 0.75,
            "citation_precision": 0.90,
            "total_latency_p95_ms": 900,
        },
        {
            "reranked_hit_rate_at_5": 0.85,
            "citation_precision": 0.90,
            "total_latency_p95_ms": 700,
        },
        {
            "reranked_hit_rate_at_5": 0.02,
            "citation_precision": 0.02,
            "total_latency_p95_ms": 100,
        },
    )

    assert {item["metric"] for item in result["regressions"]} == {
        "reranked_hit_rate_at_5",
        "total_latency_p95_ms",
    }


def test_missing_baseline_is_reported_not_fabricated(tmp_path):
    result = compare_report(
        {"summary": {"reranked_hit_rate_at_5": 0.9}, "dataset_sha256": "abc"},
        tmp_path / "missing.json",
    )

    assert result["status"] == "baseline_missing"


def test_changed_evaluation_dataset_invalidates_baseline(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        '{"dataset_sha256":"old","metrics":{"reranked_hit_rate_at_5":0.9}}',
        encoding="utf-8",
    )

    result = compare_report(
        {"dataset_sha256": "new", "summary": {"reranked_hit_rate_at_5": 0.9}},
        baseline,
    )

    assert result["status"] == "incompatible"
