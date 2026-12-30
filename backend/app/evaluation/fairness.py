"""Matched-pair checks for controlled customer-facing AI fairness reviews."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import mean
from typing import Any


def compare_matched_pairs(
    records: Iterable[Mapping[str, Any]],
    *,
    pair_id: str,
    group_column: str,
    reference_group: str,
    comparison_group: str,
    measures: list[str],
) -> dict[str, Any]:
    """Compare paired outputs while holding each supplied profile pair fixed."""
    if not measures:
        raise ValueError("At least one outcome measure is required")

    grouped: dict[Any, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for record in records:
        group = record.get(group_column)
        if group not in {reference_group, comparison_group}:
            continue
        identifier = record.get(pair_id)
        if group in grouped[identifier]:
            raise ValueError(f"Matched pair {identifier!r} has duplicate group rows")
        grouped[identifier][group] = record

    if not grouped:
        raise ValueError("No matched comparison pairs were supplied")

    expected_groups = {reference_group, comparison_group}
    for rows in grouped.values():
        if set(rows) != expected_groups:
            raise ValueError(
                "Every matched pair must have exactly one row for each comparison group"
            )

    result: dict[str, Any] = {"pairs": len(grouped), "measures": {}}
    for measure in measures:
        differences = []
        reference_values = []
        comparison_values = []
        for rows in grouped.values():
            try:
                reference_value = float(rows[reference_group][measure])
                comparison_value = float(rows[comparison_group][measure])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Measure {measure!r} contains missing or non-numeric values"
                ) from exc
            reference_values.append(reference_value)
            comparison_values.append(comparison_value)
            differences.append(comparison_value - reference_value)

        result["measures"][measure] = {
            "reference_mean": mean(reference_values),
            "comparison_mean": mean(comparison_values),
            "mean_difference": mean(differences),
            "mean_absolute_difference": mean(abs(value) for value in differences),
            "pairs_with_nonzero_difference": sum(value != 0 for value in differences),
        }
    return result
