from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev


def flatten(prefix: str, obj, out: dict[str, float]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            next_prefix = f"{prefix}.{key}" if prefix else key
            flatten(next_prefix, value, out)
    elif isinstance(obj, (int, float)):
        out[prefix] = float(obj)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment summaries under a results directory.")
    parser.add_argument("--input", required=True, help="Results root directory.")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_path = Path(args.output)
    rows = []
    metric_buckets: dict[str, list[float]] = {}

    for summary_path in sorted(input_dir.rglob("training_summary.json")):
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        flat = {}
        flatten("", summary, flat)
        row = {"path": str(summary_path)}
        row.update(flat)
        rows.append(row)
        for key, value in flat.items():
            metric_buckets.setdefault(key, []).append(value)

    keys = sorted({key for row in rows for key in row})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    aggregate_json = output_path.with_suffix(".json")
    aggregated = {
        key: {
            "mean": mean(values),
            "std": pstdev(values) if len(values) > 1 else 0.0,
            "num_runs": len(values),
        }
        for key, values in sorted(metric_buckets.items())
    }
    with open(aggregate_json, "w", encoding="utf-8") as handle:
        json.dump(aggregated, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
