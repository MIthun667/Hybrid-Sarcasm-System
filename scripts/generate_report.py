from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a simple markdown report from results artifacts.")
    parser.add_argument("--results", required=True, help="Results directory.")
    parser.add_argument("--output", required=True, help="Markdown output path.")
    args = parser.parse_args()

    results_dir = Path(args.results)
    output_path = Path(args.output)

    training_summaries = sorted(results_dir.rglob("training_summary.json"))
    router_summaries = sorted(results_dir.rglob("router_summary.json"))
    files = sorted(results_dir.rglob("final_metrics.json"))

    lines = [
        "# Final Hybrid Report",
        "",
        "## Result Summary",
        f"- training summaries: {len(training_summaries)}",
        f"- router summaries: {len(router_summaries)}",
        f"- final metrics files: {len(files)}",
        "",
        "## Key Artifacts",
    ]

    for path in training_summaries[:20]:
        lines.append(f"- `{path}`")

    aggregate_json = Path(args.results) / "summary.json"
    if aggregate_json.exists():
        lines.extend(["", "## Aggregated Metrics", "```json", aggregate_json.read_text(encoding="utf-8"), "```"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
