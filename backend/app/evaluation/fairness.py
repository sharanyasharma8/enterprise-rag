"""Matched-pair checks for controlled customer-facing AI fairness reviews."""
from __future__ import annotations

from typing import Any

import pandas as pd


def compare_matched_pairs(
    records: pd.DataFrame,
    *,
    pair_id: str,
    group_column: str,
    reference_group: str,
    comparison_group: str,
    measures: list[str],
) -> dict[str, Any]:
    """Compare paired outputs while holding each supplied profile pair fixed."""
    required = {pair_id, group_column, *measures}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Fairness input is missing required columns: {sorted(missing)}")
    if not measures:
        raise ValueError("At least one outcome measure is required")
    subset = records.loc[
        records[group_column].isin([reference_group, comparison_group]),
        [pair_id, group_column, *measures],
    ].copy()
    counts = subset.groupby(pair_id)[group_column].agg(list)
    if counts.empty:
        raise ValueError("No matched comparison pairs were supplied")
    incomplete = counts.map(
        lambda values: len(values) != 2 or set(values) != {reference_group, comparison_group}
    )
    if incomplete.any():
        raise ValueError("Every matched pair must have exactly one row for each comparison group")

    result: dict[str, Any] = {"pairs": int(len(counts)), "measures": {}}
    for measure in measures:
        subset[measure] = pd.to_numeric(subset[measure], errors="coerce")
        if subset[measure].isna().any():
            raise ValueError(f"Measure {measure!r} contains missing or non-numeric values")
        pivot = subset.pivot(index=pair_id, columns=group_column, values=measure)
        difference = pivot[comparison_group] - pivot[reference_group]
        result["measures"][measure] = {
            "reference_mean": float(pivot[reference_group].mean()),
            "comparison_mean": float(pivot[comparison_group].mean()),
            "mean_difference": float(difference.mean()),
            "mean_absolute_difference": float(difference.abs().mean()),
            "pairs_with_nonzero_difference": int(difference.ne(0).sum()),
        }
    return result
