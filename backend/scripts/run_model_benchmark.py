import argparse
import json
from pathlib import Path

from app.evaluation.model_benchmark import benchmark_models, load_benchmark_tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    tasks = load_benchmark_tasks(args.dataset)
    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
    report = benchmark_models(tasks, candidates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote model comparison report to {args.output}")


if __name__ == "__main__":
    main()
