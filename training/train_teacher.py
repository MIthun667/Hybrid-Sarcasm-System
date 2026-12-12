from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.teacher_core import load_config, train_teacher


def resolve_config_path(config_path: str) -> Path:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Config path is not a file: {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a sarcasm teacher model for Task A or Task C."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a YAML config file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for the config seed.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for the config output_dir.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cpu", "cuda"],
        help="Optional override for the config device.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional override for the config experiment_name.",
    )
    args = parser.parse_args()

    try:
        config_path = resolve_config_path(args.config)
        config = load_config(config_path)

        overrides: dict[str, object] = {}

        if args.seed is not None:
            config.seed = args.seed
            overrides["seed"] = args.seed

        if args.output_dir is not None:
            config.output_dir = args.output_dir
            overrides["output_dir"] = args.output_dir

        if args.device is not None:
            config.device = args.device
            overrides["device"] = args.device

        if args.experiment_name is not None:
            config.experiment_name = args.experiment_name
            overrides["experiment_name"] = args.experiment_name

        startup_payload = {
            "config_path": str(config_path),
            "experiment_name": config.experiment_name,
            "task": config.task,
            "model_name": config.model_name,
            "seed": config.seed,
            "output_dir": config.output_dir,
            "device": getattr(config, "device", "auto"),
            "overrides": overrides,
        }
        print(json.dumps(startup_payload, ensure_ascii=False))

        summary = train_teacher(config)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    except Exception as exc:
        error_payload = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        print(json.dumps(error_payload, ensure_ascii=False, indent=2), file=sys.stderr)
        raise


if __name__ == "__main__":
    main()