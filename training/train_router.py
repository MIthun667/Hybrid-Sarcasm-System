from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.router import (
    EXPERT_ORDER,
    SoftRouter,
    build_router_batch,
    ensemble_probabilities,
    router_loss,
    summarize_router_metrics,
)
from training.teacher_core import load_teacher_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl_files(paths: list[str]) -> pd.DataFrame:
    missing = [path for path in paths if not (PROJECT_ROOT / path).exists()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing required router input files:\n{formatted}")

    frames = [pd.read_json(PROJECT_ROOT / path, orient="records", lines=True) for path in paths]
    if not frames:
        raise ValueError("No files provided.")
    return pd.concat(frames, ignore_index=True)


def infer_task(row: pd.Series) -> str:
    if "text_left" in row.index and pd.notna(row.get("text_left")):
        return "task_c"
    return "task_a"


def normalize_frame_tasks(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["__task__"] = frame.apply(infer_task, axis=1)
    return frame


def filter_frame_by_task_scope(frame: pd.DataFrame, task_scope: str) -> pd.DataFrame:
    frame = normalize_frame_tasks(frame)
    if task_scope == "shared":
        return frame.reset_index(drop=True)
    filtered = frame[frame["__task__"] == task_scope].reset_index(drop=True)
    if filtered.empty:
        raise ValueError(f"No rows remain after filtering for task_scope={task_scope!r}.")
    return filtered


def summarize_frame(frame: pd.DataFrame, split_name: str) -> dict[str, Any]:
    task_counts = Counter(frame["__task__"].tolist()) if "__task__" in frame.columns else Counter()
    label_counts = (
        Counter(int(x) for x in frame["label"].dropna().tolist())
        if "label" in frame.columns
        else Counter()
    )
    language_counts = Counter(str(x) for x in frame["language"].fillna("unknown").tolist()) if "language" in frame.columns else Counter()

    return {
        "split": split_name,
        "num_rows": int(len(frame)),
        "task_counts": dict(sorted(task_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
    }


class TeacherInferenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer: Any, teacher_format: str, max_length: int = 192) -> None:
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.teacher_format = teacher_format
        self.max_length = max_length
        self.sep = getattr(tokenizer, "sep_token", None) or "</s>"

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        task = row["__task__"] if "__task__" in row.index else infer_task(row)

        if self.teacher_format == "single":
            if task == "task_a":
                encoded = self.tokenizer(
                    row["text"],
                    truncation=True,
                    max_length=self.max_length,
                    padding=False,
                    return_tensors=None,
                )
            else:
                text = f'{row["text_left"]} {self.sep} {row["text_right"]}'
                encoded = self.tokenizer(
                    text,
                    truncation=True,
                    max_length=self.max_length,
                    padding=False,
                    return_tensors=None,
                )
        elif self.teacher_format == "pair":
            if task == "task_c":
                left, right = row["text_left"], row["text_right"]
            else:
                rephrase = row.get("rephrase")
                left = row["text"]
                if pd.isna(rephrase) or str(rephrase).strip() == "":
                    # safer fallback than silently pretending this is a true pair task
                    # keep lexical diversity by using a lightly perturbed alternative
                    right = f"{row['text']} {self.sep} [NO_REPHRASE]"
                else:
                    right = str(rephrase)
            encoded = self.tokenizer(
                left,
                right,
                truncation=True,
                max_length=self.max_length,
                padding=False,
                return_tensors=None,
            )
        else:
            raise ValueError(f"Unsupported teacher_format: {self.teacher_format}")

        return {
            "id": str(row["id"]),
            "task": task,
            "label": None if "label" not in row or pd.isna(row.get("label")) else int(row["label"]),
            **encoded,
        }


class TeacherCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        ids = [item.pop("id") for item in batch]
        tasks = [item.pop("task") for item in batch]
        labels = [item.pop("label") for item in batch]
        encoded = self.tokenizer.pad(batch, padding=True, return_tensors="pt")
        encoded["ids"] = ids
        encoded["tasks"] = tasks
        encoded["labels"] = labels
        return encoded


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return probs


def run_teacher_inference(
    *,
    frame: pd.DataFrame,
    checkpoint_dir: str,
    teacher_format: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    model, tokenizer, _ = load_teacher_checkpoint(PROJECT_ROOT / checkpoint_dir, device=device)
    dataset = TeacherInferenceDataset(frame, tokenizer=tokenizer, teacher_format=teacher_format)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=TeacherCollator(tokenizer))

    outputs: dict[str, dict[str, Any]] = {}
    pred_counter = Counter()

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Inference: {checkpoint_dir}", leave=False):
            model_inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if isinstance(value, torch.Tensor)
            }
            result = model(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                token_type_ids=model_inputs.get("token_type_ids"),
            )
            logits = result["logits"].detach().cpu().numpy()
            probs = softmax_numpy(logits)

            for idx, example_id in enumerate(batch["ids"]):
                pred = int(np.argmax(probs[idx]))
                pred_counter[pred] += 1
                label = batch["labels"][idx]
                outputs[example_id] = {
                    "id": example_id,
                    "task": batch["tasks"][idx],
                    "label": None if label is None else int(label),
                    "logits": logits[idx].tolist(),
                    "probs": probs[idx].tolist(),
                    "prediction": pred,
                    "confidence": float(np.max(probs[idx])),
                    "entropy": float(-(probs[idx] * np.log(np.clip(probs[idx], 1e-8, 1.0))).sum()),
                }

    print(
        json.dumps(
            {
                "checkpoint": checkpoint_dir,
                "teacher_format": teacher_format,
                "num_examples": len(outputs),
                "pred_label_counts": dict(sorted(pred_counter.items())),
            },
            ensure_ascii=False,
        )
    )
    return outputs


def compute_split_teacher_outputs(
    frame: pd.DataFrame,
    cue_checkpoint: str,
    subtle_checkpoint: str,
    pair_checkpoint: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        "cue": run_teacher_inference(
            frame=frame,
            checkpoint_dir=cue_checkpoint,
            teacher_format="single",
            batch_size=batch_size,
            device=device,
        ),
        "subtle": run_teacher_inference(
            frame=frame,
            checkpoint_dir=subtle_checkpoint,
            teacher_format="single",
            batch_size=batch_size,
            device=device,
        ),
        "pair": run_teacher_inference(
            frame=frame,
            checkpoint_dir=pair_checkpoint,
            teacher_format="pair",
            batch_size=batch_size,
            device=device,
        ),
    }


def train_router_model(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    dev_features: np.ndarray,
    dev_targets: np.ndarray,
    *,
    seed: int,
    hidden_dim: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    num_epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[SoftRouter, list[dict[str, float]], float]:
    set_seed(seed)

    model = SoftRouter(
        input_dim=train_features.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    train_x = torch.tensor(train_features, dtype=torch.float32)
    train_y = torch.tensor(train_targets, dtype=torch.float32)
    dev_x = torch.tensor(dev_features, dtype=torch.float32, device=device)
    dev_y = torch.tensor(dev_targets, dtype=torch.float32, device=device)

    best_dev_loss = float("inf")
    best_state: dict[str, Any] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, num_epochs + 1):
        model.train()
        order = torch.randperm(train_x.size(0))
        epoch_loss = 0.0
        batches = 0

        train_bar = tqdm(range(0, train_x.size(0), batch_size), desc=f"Epoch {epoch}", leave=True)
        for start in train_bar:
            batch_idx = order[start : start + batch_size]
            features = train_x[batch_idx].to(device)
            targets = train_y[batch_idx].to(device)

            logits = model(features)
            loss = router_loss(logits, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            batches += 1

            if batches % 10 == 0:
                train_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        model.eval()
        with torch.no_grad():
            dev_logits = model(dev_x)
            dev_loss = float(router_loss(dev_logits, dev_y).item())

        mean_train_loss = epoch_loss / max(1, batches)
        history.append(
            {
                "epoch": epoch,
                "train_loss": mean_train_loss,
                "dev_loss": dev_loss,
            }
        )

        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": round(mean_train_loss, 6),
                    "dev_loss": round(dev_loss, 6),
                },
                ensure_ascii=False,
            )
        )

        if dev_loss <= best_dev_loss:
            best_dev_loss = dev_loss
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Router training did not produce a best state.")

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model, history, best_dev_loss


def predict_router(router: SoftRouter, features: np.ndarray, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        logits = router(torch.tensor(features, dtype=torch.float32, device=device))
        weights = torch.softmax(logits, dim=-1).cpu().numpy()
    return weights


def build_output_records(batch, router_weights: np.ndarray, split_name: str) -> list[dict[str, Any]]:
    records = []
    for idx, analysis in enumerate(batch.analysis_records):
        weights = router_weights[idx]
        ensemble = {}

        for mode in ("soft", "hard", "uniform"):
            probs = ensemble_probabilities(weights, analysis["teachers"], mode)
            ensemble[mode] = {
                "probs": probs.tolist(),
                "prediction": int(np.argmax(probs)),
            }

        record = {
            "split": split_name,
            "id": analysis["id"],
            "task": analysis["task"],
            "label": analysis["label"],
            "language": analysis["language"],
            "feature_summary": analysis["feature_summary"],
            "router_weights": {expert: float(weights[i]) for i, expert in enumerate(EXPERT_ORDER)},
            "top_expert": EXPERT_ORDER[int(np.argmax(weights))],
            "teachers": analysis["teachers"],
            "ensemble": ensemble,
        }

        if batch.pseudo_targets is not None:
            record["pseudo_target"] = {
                expert: float(batch.pseudo_targets[idx][i])
                for i, expert in enumerate(EXPERT_ORDER)
            }

        records.append(record)

    return records


def summarize_router_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    top_expert_counts = Counter(record["top_expert"] for record in records)
    task_counts = Counter(record["task"] for record in records)
    label_counts = Counter(record["label"] for record in records if record["label"] is not None)

    return {
        "num_records": len(records),
        "top_expert_counts": dict(sorted(top_expert_counts.items())),
        "task_counts": dict(sorted(task_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a soft router over cue, subtle, and pair sarcasm teachers.")
    parser.add_argument("--task-scope", choices=["task_a", "task_c", "shared"], required=True)
    parser.add_argument("--train-files", nargs="+", required=True)
    parser.add_argument("--dev-files", nargs="+", required=True)
    parser.add_argument("--test-files", nargs="*", default=[])
    parser.add_argument("--cue-checkpoint", required=True)
    parser.add_argument("--subtle-checkpoint", required=True)
    parser.add_argument("--pair-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--pseudo-target-mode", choices=["gold_probability", "correctness_confidence"], default="gold_probability")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--teacher-batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    set_seed(args.seed)

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(vars(args), output_dir / "router_args.json")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        print(json.dumps({"warning": "CUDA requested but unavailable, falling back to CPU"}))
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    train_frame = filter_frame_by_task_scope(read_jsonl_files(args.train_files), args.task_scope)
    dev_frame = filter_frame_by_task_scope(read_jsonl_files(args.dev_files), args.task_scope)
    test_frame = filter_frame_by_task_scope(read_jsonl_files(args.test_files), args.task_scope) if args.test_files else None

    data_summary = {
        "train": summarize_frame(train_frame, "train"),
        "dev": summarize_frame(dev_frame, "dev"),
        "test": None if test_frame is None else summarize_frame(test_frame, "test"),
    }
    save_json(data_summary, output_dir / "data_summary.json")
    print(json.dumps({"device": str(device), "task_scope": args.task_scope, "data_summary": data_summary}, ensure_ascii=False))

    teacher_outputs = {
        "train": compute_split_teacher_outputs(
            train_frame,
            args.cue_checkpoint,
            args.subtle_checkpoint,
            args.pair_checkpoint,
            args.teacher_batch_size,
            device,
        ),
        "dev": compute_split_teacher_outputs(
            dev_frame,
            args.cue_checkpoint,
            args.subtle_checkpoint,
            args.pair_checkpoint,
            args.teacher_batch_size,
            device,
        ),
    }

    if test_frame is not None:
        teacher_outputs["test"] = compute_split_teacher_outputs(
            test_frame,
            args.cue_checkpoint,
            args.subtle_checkpoint,
            args.pair_checkpoint,
            args.teacher_batch_size,
            device,
        )

    train_batch = build_router_batch(
        train_frame,
        teacher_outputs["train"],
        pseudo_target_mode=args.pseudo_target_mode,
    )
    dev_batch = build_router_batch(
        dev_frame,
        teacher_outputs["dev"],
        pseudo_target_mode=args.pseudo_target_mode,
    )

    if train_batch.pseudo_targets is None or dev_batch.pseudo_targets is None:
        raise ValueError("Router train/dev files must include labels for pseudo-target construction.")

    print(
        json.dumps(
            {
                "train_feature_shape": list(train_batch.features.shape),
                "dev_feature_shape": list(dev_batch.features.shape),
                "pseudo_target_mode": args.pseudo_target_mode,
            },
            ensure_ascii=False,
        )
    )

    router, history, best_dev_loss = train_router_model(
        train_features=train_batch.features,
        train_targets=train_batch.pseudo_targets,
        dev_features=dev_batch.features,
        dev_targets=dev_batch.pseudo_targets,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        device=device,
    )

    torch.save(
        {
            "state_dict": router.state_dict(),
            "input_dim": int(train_batch.features.shape[1]),
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "expert_order": EXPERT_ORDER,
            "task_scope": args.task_scope,
        },
        output_dir / "router_model.pt",
    )

    split_batches = {"train": train_batch, "dev": dev_batch}
    if test_frame is not None:
        split_batches["test"] = build_router_batch(
            test_frame,
            teacher_outputs["test"],
            pseudo_target_mode=None,
        )

    split_summaries = {}
    for split_name, batch in split_batches.items():
        router_weights = predict_router(router, batch.features, device=device)
        records = build_output_records(batch, router_weights, split_name=split_name)
        save_jsonl(records, output_dir / f"{split_name}_router_outputs.jsonl")

        split_summaries[split_name] = {
            "router_metrics": summarize_router_metrics(records),
            "record_summary": summarize_router_records(records),
        }

    summary = {
        "task_scope": args.task_scope,
        "seed": args.seed,
        "pseudo_target_mode": args.pseudo_target_mode,
        "device": str(device),
        "best_dev_router_loss": float(best_dev_loss),
        "history": history,
        "split_metrics": split_summaries,
        "outputs": {
            "train": str(output_dir / "train_router_outputs.jsonl"),
            "dev": str(output_dir / "dev_router_outputs.jsonl"),
            "test": None if test_frame is None else str(output_dir / "test_router_outputs.jsonl"),
        },
    }

    save_json(summary, output_dir / "router_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()