from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_ROOT = PROJECT_ROOT / "reports"


def parse_name_path(items: list[str] | None) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH format, got: {item}")
        name, path = item.split("=", 1)
        mapping[name] = PROJECT_ROOT / path
    return mapping


def resolve_prediction_path(path: Path) -> Path:
    if path.is_dir():
        candidates = [
            path / "validation_predictions.jsonl",
            path / "student" / "validation_predictions.jsonl",
            path / "student_task_a" / "validation_predictions.jsonl",
            path / "student_task_c" / "validation_predictions.jsonl",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No validation_predictions.jsonl found in {path} or common subdirectories")
    return path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required evaluation file: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def softmax(logits: list[float]) -> list[float]:
    arr = np.asarray(logits, dtype=np.float64)
    arr = arr - arr.max()
    probs = np.exp(arr)
    probs = probs / probs.sum()
    return probs.tolist()


def normalize_prediction_records(records: list[dict[str, Any]], split_name: str) -> pd.DataFrame:
    rows = []
    for record in records:
        task = record.get("task")
        if not task:
            task = "task_c" if "text_left" in record else "task_a"
        probs = softmax(record["logits"]) if "logits" in record else [None, None]
        row = {
            "split": split_name,
            "id": str(record["id"]),
            "task": task,
            "label": None if record.get("label") is None else int(record["label"]),
            "prediction": None if record.get("prediction") is None else int(record["prediction"]),
            "language": record.get("language"),
            "logits": record.get("logits"),
            "prob_0": probs[0],
            "prob_1": probs[1],
            "ranking_score": record.get("ranking_score"),
            "routing_distribution": record.get("routing_distribution"),
            "text": record.get("text"),
            "text_left": record.get("text_left"),
            "text_right": record.get("text_right"),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def normalize_router_records(records: list[dict[str, Any]], split_name: str) -> pd.DataFrame:
    rows = []
    for record in records:
        rows.append(
            {
                "split": split_name,
                "id": str(record["id"]),
                "task": record["task"],
                "label": record.get("label"),
                "language": record.get("language"),
                "top_expert": record.get("top_expert"),
                "pair_weight": float(record["router_weights"]["pair"]),
                "cue_weight": float(record["router_weights"]["cue"]),
                "subtle_weight": float(record["router_weights"]["subtle"]),
                "soft_prediction": record["ensemble"]["soft"]["prediction"],
                "hard_prediction": record["ensemble"]["hard"]["prediction"],
                "uniform_prediction": record["ensemble"]["uniform"]["prediction"],
                "teachers": record["teachers"],
                "feature_summary": record.get("feature_summary", {}),
            }
        )
    return pd.DataFrame(rows)


def task_a_metrics(df: pd.DataFrame, threshold: float) -> dict[str, float]:
    scored = df.copy()
    scored["threshold_prediction"] = (scored["prob_1"] >= threshold).astype(int)
    labels = scored["label"].to_numpy(dtype=np.int64)
    preds = scored["threshold_prediction"].to_numpy(dtype=np.int64)

    tp = int(((labels == 1) & (preds == 1)).sum())
    fp = int(((labels == 0) & (preds == 1)).sum())
    fn = int(((labels == 1) & (preds == 0)).sum())
    tn = int(((labels == 0) & (preds == 0)).sum())

    precision_pos = tp / (tp + fp) if (tp + fp) else 0.0
    recall_pos = tp / (tp + fn) if (tp + fn) else 0.0
    f1_pos = 0.0 if (precision_pos + recall_pos) == 0 else (2 * precision_pos * recall_pos) / (precision_pos + recall_pos)

    precision_neg = tn / (tn + fn) if (tn + fn) else 0.0
    recall_neg = tn / (tn + fp) if (tn + fp) else 0.0
    f1_neg = 0.0 if (precision_neg + recall_neg) == 0 else (2 * precision_neg * recall_neg) / (precision_neg + recall_neg)

    return {
        "sarcastic_precision": precision_pos,
        "sarcastic_recall": recall_pos,
        "sarcastic_f1": f1_pos,
        "macro_f1": (f1_pos + f1_neg) / 2.0,
    }


def task_c_metrics(df: pd.DataFrame) -> dict[str, float]:
    labels = df["label"].to_numpy(dtype=np.int64)
    preds = df["prediction"].to_numpy(dtype=np.int64)
    return {"accuracy": float((labels == preds).mean())}


def tune_task_a_threshold(df: pd.DataFrame) -> tuple[float, dict[str, float]]:
    candidate_thresholds = sorted(set(df["prob_1"].round(6).tolist() + [0.5]))
    best_threshold = 0.5
    best_metrics = task_a_metrics(df, best_threshold)
    for threshold in candidate_thresholds:
        metrics = task_a_metrics(df, float(threshold))
        if (
            metrics["sarcastic_f1"] > best_metrics["sarcastic_f1"]
            or (
                metrics["sarcastic_f1"] == best_metrics["sarcastic_f1"]
                and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)
            )
        ):
            best_threshold = float(threshold)
            best_metrics = metrics
    return best_threshold, best_metrics


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([header_line, divider, *body])


def leaderboard_rows(system_metrics: dict[str, dict[str, Any]], task: str, language: str) -> list[list[Any]]:
    rows = []
    for system_name, payload in sorted(system_metrics.items()):
        key = f"{task}:{language}"
        if key not in payload:
            continue
        metrics = payload[key]
        if task == "task_a":
            rows.append(
                [
                    system_name,
                    f"{metrics['sarcastic_f1']:.4f}",
                    f"{metrics['sarcastic_precision']:.4f}",
                    f"{metrics['sarcastic_recall']:.4f}",
                    f"{metrics['macro_f1']:.4f}",
                    f"{metrics['threshold']:.4f}",
                    metrics["split"],
                ]
            )
        else:
            rows.append([system_name, f"{metrics['accuracy']:.4f}", metrics["split"]])
    return rows


def ablation_rows(results_root: Path) -> list[dict[str, Any]]:
    rows = []
    for summary_path in results_root.glob("*/aggregate/summary.json"):
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        metrics = summary.get("metrics", {})
        candidate_task_a = None
        candidate_task_c = None
        for key, value in metrics.items():
            if key.endswith("best_validation_metrics.task_a.sarcastic_f1") and candidate_task_a is None:
                candidate_task_a = value
            if key.endswith("best_validation_metrics.task_c.accuracy") and candidate_task_c is None:
                candidate_task_c = value
        rows.append(
            {
                "experiment_id": summary["experiment_id"],
                "group": summary["group"],
                "language_mode": summary["language_mode"],
                "ablations": ",".join([k for k, v in summary["ablations"].items() if v]) or "default",
                "task_a_f1_mean": None if candidate_task_a is None else candidate_task_a["mean"],
                "task_a_f1_std": None if candidate_task_a is None else candidate_task_a["std"],
                "task_c_acc_mean": None if candidate_task_c is None else candidate_task_c["mean"],
                "task_c_acc_std": None if candidate_task_c is None else candidate_task_c["std"],
            }
        )
    return sorted(rows, key=lambda row: row["experiment_id"])


def save_clean_predictions(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True, force_ascii=False)


def error_analysis(
    *,
    system_name: str,
    predictions: pd.DataFrame,
    task_a_threshold: float,
    router_df: pd.DataFrame | None,
    report_dir: Path,
    top_k: int,
    pair_weight_threshold: float,
) -> None:
    error_dir = report_dir / "errors" / system_name
    error_dir.mkdir(parents=True, exist_ok=True)

    task_a_df = predictions.loc[(predictions["task"] == "task_a") & predictions["label"].notna()].copy()
    if not task_a_df.empty:
        task_a_df["pred_threshold"] = (task_a_df["prob_1"] >= task_a_threshold).astype(int)
        fp = task_a_df.loc[(task_a_df["label"] == 0) & (task_a_df["pred_threshold"] == 1)].head(top_k)
        fn = task_a_df.loc[(task_a_df["label"] == 1) & (task_a_df["pred_threshold"] == 0)].head(top_k)
        save_clean_predictions(fp, error_dir / "task_a_false_positives.jsonl")
        save_clean_predictions(fn, error_dir / "task_a_false_negatives.jsonl")

    if router_df is not None and not router_df.empty:
        disagreement_rows = []
        high_pair_rows = []
        student_beats_ensemble_rows = []
        router_map = router_df.set_index("id").to_dict(orient="index")
        for _, row in predictions.iterrows():
            info = router_map.get(str(row["id"]))
            if info is None:
                continue
            teacher_preds = {
                name: int(info["teachers"][name]["prediction"])
                for name in ("cue", "subtle", "pair")
            }
            if len(set(teacher_preds.values())) > 1:
                disagreement_rows.append({**row.to_dict(), **info, "teacher_predictions": teacher_preds})
            if float(info["pair_weight"]) >= pair_weight_threshold:
                high_pair_rows.append({**row.to_dict(), **info, "teacher_predictions": teacher_preds})
            if row.get("label") is not None:
                student_correct = int(row["prediction"]) == int(row["label"])
                ensemble_correct = int(info["soft_prediction"]) == int(row["label"])
                if student_correct and not ensemble_correct:
                    student_beats_ensemble_rows.append({**row.to_dict(), **info, "teacher_predictions": teacher_preds})

        save_clean_predictions(pd.DataFrame(disagreement_rows).head(top_k), error_dir / "teacher_disagreement.jsonl")
        save_clean_predictions(pd.DataFrame(high_pair_rows).head(top_k), error_dir / "high_pair_weight.jsonl")
        save_clean_predictions(pd.DataFrame(student_beats_ensemble_rows).head(top_k), error_dir / "student_beats_ensemble.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and report hybrid sarcasm system results.")
    parser.add_argument("--system", action="append", required=True, help="NAME=PATH to dev predictions JSONL or a dir containing validation_predictions.jsonl.")
    parser.add_argument("--test-system", action="append", default=None, help="Optional NAME=PATH to test predictions JSONL.")
    parser.add_argument("--router-system", action="append", default=None, help="Optional NAME=PATH to router output JSONL.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--report-dir", default="reports/hybrid_eval")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--pair-weight-threshold", type=float, default=0.6)
    args = parser.parse_args()

    systems = parse_name_path(args.system)
    test_systems = parse_name_path(args.test_system)
    router_systems = parse_name_path(args.router_system)
    report_dir = PROJECT_ROOT / args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    overall_metrics: dict[str, dict[str, Any]] = {}
    threshold_info: dict[str, float] = {}

    for system_name, dev_path in systems.items():
        dev_records = load_jsonl(resolve_prediction_path(dev_path))
        dev_df = normalize_prediction_records(dev_records, split_name="dev")
        save_clean_predictions(dev_df, report_dir / "predictions" / f"{system_name}_dev_clean.jsonl")

        router_df = None
        if system_name in router_systems:
            router_records = load_jsonl(router_systems[system_name])
            router_df = normalize_router_records(router_records, split_name="dev")
            save_clean_predictions(router_df, report_dir / "predictions" / f"{system_name}_router_clean.jsonl")

        system_bucket: dict[str, Any] = {}
        task_a_dev = dev_df.loc[(dev_df["task"] == "task_a") & dev_df["label"].notna()].copy()
        if not task_a_dev.empty:
            for language in sorted(task_a_dev["language"].dropna().unique()):
                lang_df = task_a_dev.loc[task_a_dev["language"] == language].copy()
                threshold, metrics = tune_task_a_threshold(lang_df)
                threshold_info[f"{system_name}:{language}"] = threshold
                eval_df = lang_df
                split_name = "dev"
                if system_name in test_systems:
                    test_df = normalize_prediction_records(load_jsonl(resolve_prediction_path(test_systems[system_name])), split_name="test")
                    test_lang_df = test_df.loc[(test_df["task"] == "task_a") & (test_df["language"] == language) & test_df["label"].notna()].copy()
                    if not test_lang_df.empty:
                        eval_df = test_lang_df
                        split_name = "test"
                        save_clean_predictions(test_df, report_dir / "predictions" / f"{system_name}_test_clean.jsonl")
                final_metrics = task_a_metrics(eval_df, threshold)
                final_metrics["threshold"] = threshold
                final_metrics["split"] = split_name
                system_bucket[f"task_a:{language}"] = final_metrics

        task_c_eval = dev_df.loc[(dev_df["task"] == "task_c") & dev_df["label"].notna()].copy()
        if not task_c_eval.empty:
            for language in sorted(task_c_eval["language"].dropna().unique()):
                lang_df = task_c_eval.loc[task_c_eval["language"] == language].copy()
                eval_df = lang_df
                split_name = "dev"
                if system_name in test_systems:
                    test_df = normalize_prediction_records(load_jsonl(resolve_prediction_path(test_systems[system_name])), split_name="test")
                    test_lang_df = test_df.loc[(test_df["task"] == "task_c") & (test_df["language"] == language) & test_df["label"].notna()].copy()
                    if not test_lang_df.empty:
                        eval_df = test_lang_df
                        split_name = "test"
                        save_clean_predictions(test_df, report_dir / "predictions" / f"{system_name}_test_clean.jsonl")
                metrics = task_c_metrics(eval_df)
                metrics["split"] = split_name
                system_bucket[f"task_c:{language}"] = metrics

        overall_metrics[system_name] = system_bucket
        error_analysis(
            system_name=system_name,
            predictions=dev_df,
            task_a_threshold=min([value for key, value in threshold_info.items() if key.startswith(f"{system_name}:")] or [0.5]),
            router_df=router_df,
            report_dir=report_dir,
            top_k=args.top_k,
            pair_weight_threshold=args.pair_weight_threshold,
        )

    with open(report_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(overall_metrics, handle, ensure_ascii=False, indent=2)

    ablations = ablation_rows(PROJECT_ROOT / args.results_root)
    with open(report_dir / "ablations.json", "w", encoding="utf-8") as handle:
        json.dump(ablations, handle, ensure_ascii=False, indent=2)

    leaderboard_sections = {
        "English Task A": markdown_table(
            ["System", "Sarcastic F1", "Precision", "Recall", "Macro-F1", "Threshold", "Split"],
            leaderboard_rows(overall_metrics, "task_a", "en"),
        ),
        "Arabic Task A": markdown_table(
            ["System", "Sarcastic F1", "Precision", "Recall", "Macro-F1", "Threshold", "Split"],
            leaderboard_rows(overall_metrics, "task_a", "ar"),
        ),
        "English Task C": markdown_table(
            ["System", "Accuracy", "Split"],
            leaderboard_rows(overall_metrics, "task_c", "en"),
        ),
        "Arabic Task C": markdown_table(
            ["System", "Accuracy", "Split"],
            leaderboard_rows(overall_metrics, "task_c", "ar"),
        ),
    }

    ablation_table = markdown_table(
        ["Experiment", "Group", "Language", "Ablations", "Task A F1 Mean", "Task A F1 Std", "Task C Acc Mean", "Task C Acc Std"],
        [
            [
                row["experiment_id"],
                row["group"],
                row["language_mode"],
                row["ablations"],
                "" if row["task_a_f1_mean"] is None else f"{row['task_a_f1_mean']:.4f}",
                "" if row["task_a_f1_std"] is None else f"{row['task_a_f1_std']:.4f}",
                "" if row["task_c_acc_mean"] is None else f"{row['task_c_acc_mean']:.4f}",
                "" if row["task_c_acc_std"] is None else f"{row['task_c_acc_std']:.4f}",
            ]
            for row in ablations
        ],
    )

    report_lines = ["# Hybrid Evaluation Report", ""]
    for title, table in leaderboard_sections.items():
        report_lines.append(f"## {title}")
        report_lines.append(table)
        report_lines.append("")
    report_lines.append("## Ablations")
    report_lines.append(ablation_table)
    report_lines.append("")
    report_lines.append("## Threshold Tuning")
    report_lines.append("Task A thresholds are tuned on dev by scanning candidate probability cutoffs and selecting the threshold that maximizes sarcastic-class F1. If test predictions are provided, the tuned dev threshold is applied unchanged to test.")
    report_lines.append("")
    with open(report_dir / "overview.md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(report_lines))

    with open(report_dir / "ablations.md", "w", encoding="utf-8") as handle:
        handle.write("# Ablation Report\n\n" + ablation_table + "\n")


if __name__ == "__main__":
    main()
