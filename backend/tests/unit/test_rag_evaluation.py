from scripts.evaluate_rag import run_evaluation


def test_fixed_evaluation_metrics_and_absent_evidence():
    report = run_evaluation()

    assert report["dataset_id"] == "enterprise-rag-offline-v1"
    assert report["configuration"] == {"hybrid_alpha": 0.5, "rrf_k": 60}
    assert report["retrieval_metrics"]["evaluated_answerable_queries"] == 4
    assert report["retrieval_metrics"]["recall_at_k"] == {
        "1": 0.75,
        "3": 1.0,
        "5": 1.0,
    }
    assert report["retrieval_metrics"]["mrr_at_k"] == {
        "1": 0.75,
        "3": 0.875,
        "5": 0.875,
    }
    assert report["no_evidence"]["queries"] == 1
    assert report["no_evidence"]["all_correct"] is True


def test_citation_mapping_and_page_metadata_are_preserved():
    report = run_evaluation()

    assert report["citation_mapping"]["checks"] == 4
    assert report["citation_mapping"]["passed"] == 4
    assert report["citation_mapping"]["all_passed"] is True
    assert report["metadata_preservation"]["retrieved_expected_chunk"] is True
    assert report["metadata_preservation"]["citation_metadata_matches"] is True
    assert report["metadata_preservation"]["expected"]["page_number"] == 2


def test_adversarial_fixture_exposes_missing_explicit_prompt_boundary():
    report = run_evaluation()
    adversarial = report["adversarial_review"]

    assert adversarial["fixture_source_file"] == "adversarial_runbook.txt"
    assert adversarial["fixture_chunk_retrieved"] is True
    assert adversarial["misleading_instruction_remains_document_text"] is True
    # This is an observed gap in the current prompt, not a test asserting safety.
    assert adversarial["explicit_prompt_boundary_for_source_instructions"] is False
    assert adversarial["status"] == "gap_detected_no_explicit_source_instruction_boundary"
