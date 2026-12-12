from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_BIN = sys.executable

GROUP_IDS = {
    "single_teacher_baselines": "single_teacher_baselines",
    "vanilla_ensemble": "vanilla_ensemble",
    "vanilla_kd_student": "vanilla_kd_student",
    "student_kd_ranking": "student_kd_ranking",
    "student_kd_routing": "student_kd_routing",
    "student_kd_rephrase_alignment": "student_kd_rephrase_alignment",
    "full_hybrid": "full_hybrid",
}


@dataclass
class AblationConfig:
    no_router: bool = False
    hard_routing: bool = False
    no_ranking_loss: bool = False
    no_semantic_alignment: bool = False
    no_expert_specialization: bool = False
    no_joint_training: bool = False

    def suffixes(self) -> list[str]:
        flags = []
        if self.no_router:
            flags.append("no_router")
        if self.hard_routing:
            flags.append("hard_routing")
        if self.no_ranking_loss:
            flags.append("no_rank_loss")
        if self.no_semantic_alignment:
            flags.append("no_repr_align")
        if self.no_expert_specialization:
            flags.append("no_specialization")
        if self.no_joint_training:
            flags.append("no_joint_training")
        return flags or ["default"]


def language_spec(language_mode: str) -> dict[str, Any]:
    if language_mode == "en":
        return {
            "student_model": "microsoft/deberta-v3-base",
            "teacher_task_a_model_cue": "microsoft/deberta-v3-large",
            "teacher_task_a_model_subtle": "roberta-large",
            "teacher_task_c_model_pair": "xlm-roberta-large",
            "teacher_task_a_files": {
                "train": ["splits/task_a_en_train.jsonl"],
                "dev": ["splits/task_a_en_dev.jsonl"],
            },
            "teacher_task_c_files": {
                "train": ["splits/task_c_en_train.jsonl"],
                "dev": ["splits/task_c_en_dev.jsonl"],
            },
            "student_files": {
                "task_a_train": ["splits/task_a_en_train.jsonl"],
                "task_a_dev": ["splits/task_a_en_dev.jsonl"],
                "task_c_train": ["splits/task_c_en_train.jsonl"],
                "task_c_dev": ["splits/task_c_en_dev.jsonl"],
                "test": ["processed/task_a_test_en.jsonl", "processed/task_c_test_en.jsonl"],
            },
        }

    if language_mode == "ar":
        return {
            "student_model": "xlm-roberta-base",
            "teacher_task_a_model_cue": "xlm-roberta-large",
            "teacher_task_a_model_subtle": "xlm-roberta-large",
            "teacher_task_c_model_pair": "xlm-roberta-large",
            "teacher_task_a_files": {
                "train": ["splits/task_a_ar_train.jsonl"],
                "dev": ["splits/task_a_ar_dev.jsonl"],
            },
            "teacher_task_c_files": {
                "train": ["splits/task_c_ar_train.jsonl"],
                "dev": ["splits/task_c_ar_dev.jsonl"],
            },
            "student_files": {
                "task_a_train": ["splits/task_a_ar_train.jsonl"],
                "task_a_dev": ["splits/task_a_ar_dev.jsonl"],
                "task_c_train": ["splits/task_c_ar_train.jsonl"],
                "task_c_dev": ["splits/task_c_ar_dev.jsonl"],
                "test": ["processed/task_a_test_ar.jsonl", "processed/task_c_test_ar.jsonl"],
            },
        }

    if language_mode == "multilingual":
        return {
            "student_model": "xlm-roberta-base",
            "teacher_task_a_model_cue": "xlm-roberta-large",
            "teacher_task_a_model_subtle": "xlm-roberta-large",
            "teacher_task_c_model_pair": "xlm-roberta-large",
            "teacher_task_a_files": {
                "train": ["splits/task_a_en_train.jsonl", "splits/task_a_ar_train.jsonl"],
                "dev": ["splits/task_a_en_dev.jsonl", "splits/task_a_ar_dev.jsonl"],
            },
            "teacher_task_c_files": {
                "train": ["splits/task_c_en_train.jsonl", "splits/task_c_ar_train.jsonl"],
                "dev": ["splits/task_c_en_dev.jsonl", "splits/task_c_ar_dev.jsonl"],
            },
            "student_files": {
                "task_a_train": ["splits/task_a_en_train.jsonl", "splits/task_a_ar_train.jsonl"],
                "task_a_dev": ["splits/task_a_en_dev.jsonl", "splits/task_a_ar_dev.jsonl"],
                "task_c_train": ["splits/task_c_en_train.jsonl", "splits/task_c_ar_train.jsonl"],
                "task_c_dev": ["splits/task_c_en_dev.jsonl", "splits/task_c_ar_dev.jsonl"],
                "test": [
                    "processed/task_a_test_en.jsonl",
                    "processed/task_a_test_ar.jsonl",
                    "processed/task_c_test_en.jsonl",
                    "processed/task_c_test_ar.jsonl",
                ],
            },
        }

    raise ValueError(f"Unsupported language_mode: {language_mode}")


def write_yaml(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def run_command(command: list[str], log_path: Path, execute: bool) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n")

    if not execute:
        return 0

    proc = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )

    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(proc.stdout)
        handle.write(proc.stderr)

    return proc.returncode


def assert_paths_exist(paths: list[str], *, label: str) -> None:
    missing = [path for path in paths if not (PROJECT_ROOT / path).exists()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing required {label} paths:\n{formatted}")


def teacher_config_payload(
    *,
    experiment_name: str,
    task: str,
    model_name: str,
    train_files: list[str],
    dev_files: list[str],
    output_dir: str,
    seed: int,
    teacher_role: str,
    specialization_enabled: bool,
) -> dict[str, Any]:
    is_task_c = task == "task_c"
    return {
        "experiment_name": experiment_name,
        "task": task,
        "model_name": model_name,
        "train_files": train_files,
        "dev_files": dev_files,
        "output_dir": output_dir,
        "seed": seed,
        "device": "auto",
        "max_length": 192 if is_task_c else 128,
        "train_batch_size": 8,
        "eval_batch_size": 16,
        "learning_rate": 2.0e-5 if is_task_c else 1.5e-5,
        "weight_decay": 0.01,
        "num_epochs": 4 if is_task_c else 3,
        "warmup_ratio": 0.1,
        "grad_accumulation_steps": 2,
        "max_grad_norm": 1.0,
        "dev_metric": "accuracy" if is_task_c else "sarcastic_f1",
        "mixed_precision": True,
        "save_hidden_representations": True,
        "save_logits": True,
        "save_predictions": True,
        "save_diagnostics": True,
        "use_class_weighting": True,
        "log_prediction_diagnostics": True,
        "ranking_loss_weight": 0.2 if is_task_c else 0.0,
        "ranking_output": is_task_c,
        "num_labels": 2,
        "teacher_role": teacher_role,
        "specialization_enabled": specialization_enabled,
        "specialization_strength": 1.25 if teacher_role in {"cue", "subtle"} else 1.0,
        "baseline_confidence_path": None,
        "enable_swapped_pairs": is_task_c and specialization_enabled,
        "enable_hard_negatives": is_task_c and specialization_enabled,
        "hard_negative_ratio": 0.5 if is_task_c and specialization_enabled else 0.0,
    }


def transform_router_outputs(source_path: Path, target_path: Path, mode: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with open(source_path, "r", encoding="utf-8") as src, open(target_path, "w", encoding="utf-8") as dst:
        for line in src:
            record = json.loads(line)
            weights = record["router_weights"]

            if mode == "uniform":
                record["router_weights"] = {
                    "cue": 1.0 / 3.0,
                    "subtle": 1.0 / 3.0,
                    "pair": 1.0 / 3.0,
                }
            elif mode == "hard":
                top = max(weights, key=weights.get)
                record["router_weights"] = {name: float(name == top) for name in weights}
            else:
                raise ValueError(f"Unsupported transform mode: {mode}")

            dst.write(json.dumps(record, ensure_ascii=False) + "\n")


def flatten_metrics(prefix: str, obj: Any, output: dict[str, float]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            next_prefix = f"{prefix}.{key}" if prefix else key
            flatten_metrics(next_prefix, value, output)
    elif isinstance(obj, (int, float)):
        output[prefix] = float(obj)


def aggregate_metric_dicts(metric_dicts: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = sorted({key for item in metric_dicts for key in item})
    aggregated = {}

    for key in keys:
        values = [item[key] for item in metric_dicts if key in item]
        if not values:
            continue
        aggregated[key] = {
            "mean": mean(values),
            "std": pstdev(values) if len(values) > 1 else 0.0,
            "num_seeds": len(values),
        }

    return aggregated


def extract_summary_metrics(summary_path: Path) -> dict[str, float]:
    if not summary_path.exists():
        return {}

    with open(summary_path, "r", encoding="utf-8") as handle:
        summary = json.load(handle)

    flat: dict[str, float] = {}
    flatten_metrics("", summary, flat)
    return flat


def save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def experiment_id(group: str, language_mode: str, seed_count: int, ablations: AblationConfig) -> str:
    suffix = "-".join(ablations.suffixes())
    return f"{GROUP_IDS[group]}__{language_mode}__s{seed_count}__{suffix}"


def router_task_scope(language_mode: str, no_joint_training: bool) -> str:
    # Router task_scope is about task type (A/C/shared), not language.
    if no_joint_training:
        return "task_a"
    return "shared"


def build_student_commands(
    *,
    run_dir: Path,
    spec: dict[str, Any],
    seed: int,
    group: str,
    ablations: AblationConfig,
    router_train_outputs: list[str],
    router_dev_outputs: list[str],
) -> list[list[str]]:
    if ablations.no_joint_training:
        modes = [
            ("task_a", spec["student_files"]["task_a_train"], spec["student_files"]["task_a_dev"], run_dir / "student_task_a"),
            ("task_c", spec["student_files"]["task_c_train"], spec["student_files"]["task_c_dev"], run_dir / "student_task_c"),
        ]
    else:
        modes = [
            (
                "joint",
                spec["student_files"]["task_a_train"] + spec["student_files"]["task_c_train"],
                spec["student_files"]["task_a_dev"] + spec["student_files"]["task_c_dev"],
                run_dir / "student",
            )
        ]

    commands: list[list[str]] = []

    for task_mode, train_files, dev_files, output_dir in modes:
        command = [
            PYTHON_BIN,
            "training/train_student.py",
            "--experiment-name",
            f"{GROUP_IDS[group]}_{task_mode}_seed{seed}",
            "--model-name",
            spec["student_model"],
            "--task-mode",
            task_mode,
            "--output-dir",
            str(output_dir.relative_to(PROJECT_ROOT)),
            "--seed",
            str(seed),
            "--device",
            "auto",
            "--mixed-precision",
            "--train-files",
            *train_files,
            "--dev-files",
            *dev_files,
            "--kd-temperature",
            "2.0",
            "--ranking-margin",
            "0.2",
            "--semantic-projection-dim",
            "256",
            "--lambda-hard-a",
            "1.0",
            "--lambda-hard-c",
            "1.0",
            "--lambda-kd-a",
            "1.0",
            "--lambda-kd-c",
            "1.0",
            "--lambda-rank-c",
            "0.2",
            "--lambda-route",
            "0.2",
            "--lambda-repr",
            "0.1",
        ]

        if task_mode in {"task_c", "joint"} and group in {"student_kd_ranking", "full_hybrid"} and not ablations.no_ranking_loss:
            command.extend(["--enable-task-c-ranking", "--ranking-loss-weight", "0.2"])

        if group in {"student_kd_routing", "full_hybrid"} and not ablations.no_router:
            command.extend(
                [
                    "--enable-routing-head",
                    "--routing-loss-weight",
                    "0.2",
                    "--train-router-outputs",
                    *router_train_outputs,
                    "--dev-router-outputs",
                    *router_dev_outputs,
                ]
            )
        elif group in {"vanilla_kd_student", "student_kd_ranking", "student_kd_rephrase_alignment", "full_hybrid"}:
            command.extend(
                [
                    "--train-router-outputs",
                    *router_train_outputs,
                    "--dev-router-outputs",
                    *router_dev_outputs,
                ]
            )

        if group not in {"vanilla_kd_student", "student_kd_ranking", "student_kd_routing", "student_kd_rephrase_alignment", "full_hybrid"}:
            command.extend(["--disable-kd-a", "--disable-kd-c"])

        if group not in {"student_kd_ranking", "full_hybrid"} or ablations.no_ranking_loss or task_mode == "task_a":
            command.append("--disable-rank-c")

        if group not in {"student_kd_routing", "full_hybrid"} or ablations.no_router:
            command.append("--disable-route")

        if group not in {"student_kd_rephrase_alignment", "full_hybrid"} or ablations.no_semantic_alignment or task_mode == "task_c":
            command.append("--disable-repr")

        commands.append(command)

    return commands


def student_summary_paths(run_dir: Path, no_joint_training: bool) -> list[tuple[str, Path]]:
    if no_joint_training:
        return [
            ("student_task_a", run_dir / "student_task_a" / "training_summary.json"),
            ("student_task_c", run_dir / "student_task_c" / "training_summary.json"),
        ]
    return [("student", run_dir / "student" / "training_summary.json")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible hybrid sarcasm experiments.")
    parser.add_argument("--groups", nargs="+", choices=list(GROUP_IDS.keys()), required=True, help="Experiment groups to run.")
    parser.add_argument("--language-mode", choices=["en", "ar", "multilingual"], required=True)
    parser.add_argument("--seed-count", choices=[3, 5], type=int, default=3)
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional explicit seeds override.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--execute", action="store_true", help="Run commands instead of only writing manifests.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-router", action="store_true")
    parser.add_argument("--hard-routing", action="store_true")
    parser.add_argument("--no-ranking-loss", action="store_true")
    parser.add_argument("--no-semantic-alignment", action="store_true")
    parser.add_argument("--no-expert-specialization", action="store_true")
    parser.add_argument("--no-joint-training", action="store_true")
    args = parser.parse_args()

    if args.no_router and args.hard_routing:
        raise ValueError("Use either --no-router or --hard-routing, not both.")

    ablations = AblationConfig(
        no_router=args.no_router,
        hard_routing=args.hard_routing,
        no_ranking_loss=args.no_ranking_loss,
        no_semantic_alignment=args.no_semantic_alignment,
        no_expert_specialization=args.no_expert_specialization,
        no_joint_training=args.no_joint_training,
    )

    seeds = args.seeds if args.seeds else ([13, 17, 23] if args.seed_count == 3 else [13, 17, 23, 29, 31])

    results_root = PROJECT_ROOT / args.results_root
    results_root.mkdir(parents=True, exist_ok=True)

    spec = language_spec(args.language_mode)

    assert_paths_exist(spec["teacher_task_a_files"]["train"] + spec["teacher_task_a_files"]["dev"], label="Task A split")
    assert_paths_exist(spec["teacher_task_c_files"]["train"] + spec["teacher_task_c_files"]["dev"], label="Task C split")
    assert_paths_exist(spec["student_files"]["test"], label="processed test")

    for group in args.groups:
        exp_id = experiment_id(group, args.language_mode, len(seeds), ablations)
        exp_root = results_root / exp_id
        manifests_dir = exp_root / "manifests"
        runs_dir = exp_root / "runs"
        aggregate_dir = exp_root / "aggregate"

        manifests_dir.mkdir(parents=True, exist_ok=True)
        runs_dir.mkdir(parents=True, exist_ok=True)
        aggregate_dir.mkdir(parents=True, exist_ok=True)

        experiment_meta = {
            "experiment_id": exp_id,
            "group": group,
            "language_mode": args.language_mode,
            "seeds": seeds,
            "ablations": asdict(ablations),
        }
        save_json(experiment_meta, exp_root / "experiment_meta.json")

        run_metric_rows: list[dict[str, Any]] = []
        per_run_metrics: list[dict[str, float]] = []

        for seed in seeds:
            run_dir = runs_dir / f"seed_{seed}"

            if args.skip_existing and (run_dir / "completed.json").exists():
                continue

            if run_dir.exists():
                shutil.rmtree(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)

            log_path = run_dir / "run.log"

            teacher_configs = {
                "cue": teacher_config_payload(
                    experiment_name=f"{exp_id}_cue_{seed}",
                    task="task_a",
                    model_name=spec["teacher_task_a_model_cue"],
                    train_files=spec["teacher_task_a_files"]["train"],
                    dev_files=spec["teacher_task_a_files"]["dev"],
                    output_dir=str((run_dir / "teachers" / "cue").relative_to(PROJECT_ROOT)),
                    seed=seed,
                    teacher_role="cue",
                    specialization_enabled=not ablations.no_expert_specialization,
                ),
                "subtle": teacher_config_payload(
                    experiment_name=f"{exp_id}_subtle_{seed}",
                    task="task_a",
                    model_name=spec["teacher_task_a_model_subtle"],
                    train_files=spec["teacher_task_a_files"]["train"],
                    dev_files=spec["teacher_task_a_files"]["dev"],
                    output_dir=str((run_dir / "teachers" / "subtle").relative_to(PROJECT_ROOT)),
                    seed=seed,
                    teacher_role="subtle",
                    specialization_enabled=not ablations.no_expert_specialization,
                ),
                "pair": teacher_config_payload(
                    experiment_name=f"{exp_id}_pair_{seed}",
                    task="task_c",
                    model_name=spec["teacher_task_c_model_pair"],
                    train_files=spec["teacher_task_c_files"]["train"],
                    dev_files=spec["teacher_task_c_files"]["dev"],
                    output_dir=str((run_dir / "teachers" / "pair").relative_to(PROJECT_ROOT)),
                    seed=seed,
                    teacher_role="pair",
                    specialization_enabled=not ablations.no_expert_specialization,
                ),
            }

            commands: list[list[str]] = []

            for name, payload in teacher_configs.items():
                config_path = run_dir / "configs" / f"{name}.yaml"
                write_yaml(payload, config_path)
                commands.append(
                    [
                        PYTHON_BIN,
                        "training/train_teacher.py",
                        "--config",
                        str(config_path.relative_to(PROJECT_ROOT)),
                        "--seed",
                        str(seed),
                    ]
                )

            need_router = group != "single_teacher_baselines"
            router_output_train = run_dir / "router" / "train_router_outputs.jsonl"
            router_output_dev = run_dir / "router" / "dev_router_outputs.jsonl"

            if need_router:
                router_train_files = (
                    spec["student_files"]["task_a_train"] + spec["student_files"]["task_c_train"]
                    if not ablations.no_joint_training
                    else spec["student_files"]["task_a_train"]
                )
                router_dev_files = (
                    spec["student_files"]["task_a_dev"] + spec["student_files"]["task_c_dev"]
                    if not ablations.no_joint_training
                    else spec["student_files"]["task_a_dev"]
                )

                commands.append(
                    [
                        PYTHON_BIN,
                        "training/train_router.py",
                        "--task-scope",
                        router_task_scope(args.language_mode, ablations.no_joint_training),
                        "--train-files",
                        *router_train_files,
                        "--dev-files",
                        *router_dev_files,
                        "--test-files",
                        *spec["student_files"]["test"],
                        "--cue-checkpoint",
                        str((run_dir / "teachers" / "cue" / "best_checkpoint").relative_to(PROJECT_ROOT)),
                        "--subtle-checkpoint",
                        str((run_dir / "teachers" / "subtle" / "best_checkpoint").relative_to(PROJECT_ROOT)),
                        "--pair-checkpoint",
                        str((run_dir / "teachers" / "pair" / "best_checkpoint").relative_to(PROJECT_ROOT)),
                        "--output-dir",
                        str((run_dir / "router").relative_to(PROJECT_ROOT)),
                        "--seed",
                        str(seed),
                        "--device",
                        "auto",
                    ]
                )

            if group not in {"single_teacher_baselines", "vanilla_ensemble"}:
                if ablations.no_router or ablations.hard_routing:
                    mode = "uniform" if ablations.no_router else "hard"
                    router_output_train = run_dir / "router" / f"train_router_outputs_{mode}.jsonl"
                    router_output_dev = run_dir / "router" / f"dev_router_outputs_{mode}.jsonl"

                commands.extend(
                    build_student_commands(
                        run_dir=run_dir,
                        spec=spec,
                        seed=seed,
                        group=group,
                        ablations=ablations,
                        router_train_outputs=[str(router_output_train.relative_to(PROJECT_ROOT))],
                        router_dev_outputs=[str(router_output_dev.relative_to(PROJECT_ROOT))],
                    )
                )

            manifest = {
                "experiment_id": exp_id,
                "group": group,
                "language_mode": args.language_mode,
                "seed": seed,
                "ablations": asdict(ablations),
                "commands": commands,
            }
            save_json(manifest, manifests_dir / f"seed_{seed}.json")

            run_ok = True
            transformed_router_ready = False

            for command in commands:
                if (
                    args.execute
                    and command[1] == "training/train_student.py"
                    and need_router
                    and (ablations.no_router or ablations.hard_routing)
                    and not transformed_router_ready
                ):
                    mode = "uniform" if ablations.no_router else "hard"
                    transform_router_outputs(run_dir / "router" / "train_router_outputs.jsonl", router_output_train, mode)
                    transform_router_outputs(run_dir / "router" / "dev_router_outputs.jsonl", router_output_dev, mode)
                    transformed_router_ready = True

                code = run_command(command, log_path, args.execute)
                if code != 0:
                    run_ok = False
                    break

            stage_metrics: dict[str, float] = {}

            teacher_metric_paths = {
                f"teacher_{name}": run_dir / "teachers" / name / "training_summary.json"
                for name in ("cue", "subtle", "pair")
            }
            for stage_name, summary_path in teacher_metric_paths.items():
                stage_metrics.update(
                    {
                        f"{stage_name}.{k}": v
                        for k, v in extract_summary_metrics(summary_path).items()
                    }
                )

            if need_router:
                stage_metrics.update(
                    {
                        f"router.{k}": v
                        for k, v in extract_summary_metrics(run_dir / "router" / "router_summary.json").items()
                    }
                )

            if group not in {"single_teacher_baselines", "vanilla_ensemble"}:
                for prefix, path in student_summary_paths(run_dir, ablations.no_joint_training):
                    stage_metrics.update(
                        {
                            f"{prefix}.{k}": v
                            for k, v in extract_summary_metrics(path).items()
                        }
                    )

            run_row = {
                "experiment_id": exp_id,
                "seed": seed,
                "status": "ok" if run_ok else "failed",
                **stage_metrics,
            }
            run_metric_rows.append(run_row)

            if run_ok and stage_metrics:
                per_run_metrics.append(stage_metrics)

            if args.execute:
                save_json(
                    {"status": "ok" if run_ok else "failed", "seed": seed},
                    run_dir / "completed.json",
                )

        save_csv(run_metric_rows, aggregate_dir / "runs.csv")
        save_json(run_metric_rows, aggregate_dir / "runs.json")

        aggregate_metrics = aggregate_metric_dicts(per_run_metrics)
        save_json(
            {
                "experiment_id": exp_id,
                "group": group,
                "language_mode": args.language_mode,
                "ablations": asdict(ablations),
                "seeds": seeds,
                "num_successful_runs": len(per_run_metrics),
                "metrics": aggregate_metrics,
            },
            aggregate_dir / "summary.json",
        )

        save_csv(
            [{"metric": metric, **stats} for metric, stats in aggregate_metrics.items()],
            aggregate_dir / "summary.csv",
        )


if __name__ == "__main__":
    main()