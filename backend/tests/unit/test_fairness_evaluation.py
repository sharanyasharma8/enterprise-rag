import pandas as pd
import pytest

from app.evaluation.fairness import compare_matched_pairs


def test_matched_pair_fairness_report_compares_quality_and_refusal():
    frame = pd.DataFrame([
        {"pair": 1, "group": "reference", "quality": 0.9, "refused": 0},
        {"pair": 1, "group": "comparison", "quality": 0.8, "refused": 1},
        {"pair": 2, "group": "reference", "quality": 0.7, "refused": 0},
        {"pair": 2, "group": "comparison", "quality": 0.7, "refused": 0},
    ])
    result = compare_matched_pairs(
        frame, pair_id="pair", group_column="group", reference_group="reference",
        comparison_group="comparison", measures=["quality", "refused"],
    )
    assert result["pairs"] == 2
    assert result["measures"]["quality"]["mean_difference"] == pytest.approx(-0.05)
    assert result["measures"]["refused"]["mean_difference"] == pytest.approx(0.5)


def test_matched_pair_fairness_rejects_unmatched_profiles():
    frame = pd.DataFrame([
        {"pair": 1, "group": "reference", "quality": 0.9},
        {"pair": 2, "group": "comparison", "quality": 0.8},
    ])
    with pytest.raises(ValueError, match="exactly one row"):
        compare_matched_pairs(
            frame, pair_id="pair", group_column="group", reference_group="reference",
            comparison_group="comparison", measures=["quality"],
        )
