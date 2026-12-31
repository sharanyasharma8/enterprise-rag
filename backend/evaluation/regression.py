"""Compare a live RAG evaluation report with an explicitly approved baseline."""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "evaluation" / "rag-baseline.json"
DEFAULT_TOLERANCES = {
    "vector_hit_rate_at_5": 0.03,
    "keyword_hit_rate_at_5": 0.03,
    "hybrid_hit_rate_at_5": 0.03,
    "reranked_hit_rate_at_5": 0.03,
    "vector_mrr_at_5": 0.03,
    "keyword_mrr_at_5": 0.03,
    "hybrid_mrr_at_5": 0.03,
    "reranked_mrr_at_5": 0.03,
    "vector_ndcg_at_5": 0.03,
    "keyword_ndcg_at_5": 0.03,
    "hybrid_ndcg_at_5": 0.03,
    "reranked_ndcg_at_5": 0.03,
    "citation_precision": 0.03,
    "citation_recall": 0.03,
    "answer_term_coverage": 0.03,
    "llm_judge_mean_faithfulness_1_to_5": 0.2,
    "total_latency_p95_ms": 150.0,
}
HIGHER_IS_BETTER = {
    "vector_hit_rate_at_5",
    "keyword_hit_rate_at_5",
    "hybrid_hit_rate_at_5",
    "reranked_hit_rate_at_5",
    "vector_mrr_at_5",
    "keyword_mrr_at_5",
    "hybrid_mrr_at_5",
    "reranked_mrr_at_5",
    "vector_ndcg_at_5",
    "keyword_ndcg_at_5",
    "hybrid_ndcg_at_5",
    "reranked_ndcg_at_5",
    "citation_precision",
    "citation_recall",
    "answer_term_coverage",
    "llm_judge_mean_faithfulness_1_to_5",
}
LOWER_IS_BETTER = {"total_latency_p95_ms"}


def compare_metrics(
    current: dict[str, Any],
    baseline: dict[str, Any],
    tolerances: dict[str, float] | None = None,
) -> dict[str, Any]:
    tolerances = tolerances or DEFAULT_TOLERANCES
    regressions = []
    missing = []
    for metric, expected in baseline.items():
        if metric not in current:
            missing.append(metric)
            continue
        if expected is None:
            continue
        observed = current[metric]
        if isinstance(expected, bool) or not isinstance(expected, (int, float)):
            raise ValueError(f"Baseline metric {metric} must be numeric or null")
        if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not math.isfinite(observed):
            raise ValueError(f"Current metric {metric} must be a finite number")
        if metric not in HIGHER_IS_BETTER and metric not in LOWER_IS_BETTER:
            raise ValueError(f"No comparison direction is registered for metric {metric}")
        tolerance = tolerances.get(metric, 0.0)
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance < 0:
            raise ValueError(f"Tolerance for {metric} must be non-negative")
        direction = "higher" if metric in HIGHER_IS_BETTER else "lower"
        regressed = (
            observed < expected - tolerance
            if direction == "higher"
            else observed > expected + tolerance
        )
        if regressed:
            regressions.append(
                {
                    "metric": metric,
                    "direction": direction,
                    "baseline": expected,
                    "current": observed,
                    "tolerance": tolerance,
                    "change": observed - expected,
                }
            )
    return {"regressions": regressions, "missing_metrics": missing}


def write_baseline(report: dict[str, Any], destination: Path, *, force: bool = False) -> None:
    if destination.exists() and not force:
        raise FileExistsError("Baseline already exists; pass --force only after reviewing the change.")
    summary = report.get("summary")
    if not isinstance(summary, dict) or not summary:
        raise ValueError("RAG evaluation report does not contain summary metrics")
    metrics = {
        name: value
        for name, value in summary.items()
        if name in HIGHER_IS_BETTER | LOWER_IS_BETTER and value is not None
    }
    if not metrics:
        raise ValueError("RAG evaluation report contains no baseline-compatible metrics")
    payload = {
        "schema_version": 1,
        "approved_at": datetime.now(UTC).isoformat(),
        "source_run_id": report.get("run_id"),
        "chat_model": report.get("model"),
        "embedding_model": report.get("embedding_model"),
        "dataset": report.get("dataset"),
        "dataset_sha256": report.get("dataset_sha256"),
        "metrics": metrics,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def compare_report(report: dict[str, Any], baseline_path: Path) -> dict[str, Any]:
    if not baseline_path.is_file():
        return {"status": "baseline_missing", "reason": "No approved baseline file exists."}
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_metrics = baseline.get("metrics")
    if not isinstance(baseline_metrics, dict) or not any(value is not None for value in baseline_metrics.values()):
        return {"status": "baseline_missing", "reason": "The baseline has no approved metric values."}
    dataset_sha = report.get("dataset_sha256")
    baseline_dataset_sha = baseline.get("dataset_sha256")
    if not dataset_sha or dataset_sha != baseline_dataset_sha:
        return {
            "status": "incompatible",
            "reason": "The labelled question dataset changed; review and approve a new baseline.",
        }
    comparison = compare_metrics(report.get("summary", {}), baseline_metrics)
    return {
        "status": "regression" if comparison["regressions"] else (
            "failed" if comparison["missing_metrics"] else "passed"
        ),
        "baseline_chat_model": baseline.get("chat_model"),
        "current_chat_model": report.get("model"),
        "baseline_embedding_model": baseline.get("embedding_model"),
        "current_embedding_model": report.get("embedding_model"),
        **comparison,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare RAG quality with an approved baseline.")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.force and not args.write_baseline:
        parser.error("--force requires --write-baseline")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.write_baseline:
        try:
            write_baseline(report, args.baseline, force=args.force)
        except Exception as exc:
            print(f"Baseline update failed: {type(exc).__name__}: {exc}")
            return 1
        print(f"Approved baseline written to {args.baseline}")
        return 0

    result = compare_report(report, args.baseline)
    result["report"] = str(args.report)
    result["baseline"] = str(args.baseline)
    result_path = args.report.with_name(args.report.stem + "-regression.json")
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["status"] in {"regression", "failed", "incompatible"}:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
