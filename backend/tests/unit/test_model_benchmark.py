import json

import pytest

from app.evaluation.model_benchmark import load_benchmark_tasks, score_model_answer


def test_benchmark_loader_requires_frozen_context_and_unique_task_ids(tmp_path):
    path = tmp_path / "tasks.json"
    tasks = [{
        "id": "q1", "question": "What changed?",
        "context": [{"source_id": "report_1", "text": "Conversion increased."}],
        "expected_terms": ["conversion"], "expected_source_ids": ["report_1"],
    }]
    path.write_text(json.dumps(tasks), encoding="utf-8")
    assert load_benchmark_tasks(path)[0]["id"] == "q1"
    tasks.append(tasks[0])
    path.write_text(json.dumps(tasks), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_benchmark_tasks(path)


def test_model_answer_scoring_keeps_human_review_separate():
    task = {
        "expected_terms": ["conversion", "mobile"],
        "expected_source_ids": ["report_1"], "should_abstain": False,
    }
    result = score_model_answer("Mobile conversion increased [report_1].", task)
    assert result["required_term_coverage"] == 1
    assert result["citation_precision"] == 1
    assert result["citation_recall"] == 1
    assert result["human_review"]["faithfulness"] is None
