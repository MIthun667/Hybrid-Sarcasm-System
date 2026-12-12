from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.hybrid_student import HybridStudentModel
from losses.hybrid_losses import (
    masked_cross_entropy_loss,
    router_imitation_kl_loss,
    semantic_alignment_loss,
    task_c_margin_ranking_loss,
    temperature_scaled_kd_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class StudentConfig:
    experiment_name: str
    model_name: str
    train_files: list[str]
    dev_files: list[str]
    output_dir: str

    task_mode: str = "joint"
    seed: int = 13
    max_length: int = 192
    train_batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 4
    warmup_ratio: float = 0.1
    grad_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    mixed_precision: bool = True
    device: str = "auto"

    enable_task_c_ranking: bool = False
    ranking_loss_weight: float = 0.0
    enable_routing_head: bool = False
    routing_loss_weight: float = 0.0

    train_router_outputs: list[str] | None = None
    dev_router_outputs: list[str] | None = None

    kd_temperature: float = 2.0
    ranking_margin: float = 0.2
    semantic_projection_dim: int = 256

    lambda_hard_a: float = 1.0
    lambda_hard_c: float = 1.0
    lambda_kd_a: float = 1.0
    lambda_kd_c: float = 1.0
    lambda_rank_c: float = 0.2
    lambda_route: float = 0.2
    lambda_repr: float = 0.1

    use_hard_a: bool = True
    use_hard_c: bool = True
    use_kd_a: bool = True
    use_kd_c: bool = True
    use_rank_c: bool = True
    use_route: bool = True
    use_repr: bool = True

    use_task_a_class_weighting: bool = True
    use_task_a_weighted_sampler: bool = False
    save_diagnostics: bool = True

    @property
    def resolved_output_dir(self) -> Path:
        return PROJECT_ROOT / self.output_dir

    @property
    def resolved_train_files(self) -> list[Path]:
        return [PROJECT_ROOT / path for path in self.train_files]

    @property
    def resolved_dev_files(self) -> list[Path]:
        return [PROJECT_ROOT / path for path in self.dev_files]

    @property
    def resolved_train_router_outputs(self) -> list[Path]:
        return [] if not self.train_router_outputs else [PROJECT_ROOT / path for path in self.train_router_outputs]

    @property
    def resolved_dev_router_outputs(self) -> list[Path]:
        return [] if not self.dev_router_outputs else [PROJECT_ROOT / path for path in self.dev_router_outputs]

    @property
    def resolved_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            print(json.dumps({"warning": "CUDA requested but unavailable, falling back to CPU"}))
            return torch.device("cpu")
        return torch.device(self.device)


def load_config(path: str | Path) -> StudentConfig:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return StudentConfig(**raw)


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl_files(paths: list[Path]) -> pd.DataFrame:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing required student JSONL input files:\n{formatted}")
    frames = [pd.read_json(path, orient="records", lines=True) for path in paths]
    if not frames:
        raise ValueError("No JSONL files provided.")
    return pd.concat(frames, ignore_index=True)


def read_router_outputs(paths: list[Path]) -> dict[str, dict[str, Any]]:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing required router output files for student distillation:\n{formatted}")

    merged: dict[str, dict[str, Any]] = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                merged[str(record["id"])] = {
                    "router_weights": [
                        float(record["router_weights"]["cue"]),
                        float(record["router_weights"]["subtle"]),
                        float(record["router_weights"]["pair"]),
                    ],
                    "teacher_logits": {
                        "cue": [float(x) for x in record["teachers"]["cue"]["logits"]],
                        "subtle": [float(x) for x in record["teachers"]["subtle"]["logits"]],
                        "pair": [float(x) for x in record["teachers"]["pair"]["logits"]],
                    },
                }
    return merged


def infer_task_from_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["task_name"] = "task_a"
    if "text_left" in frame.columns:
        mask = frame["text_left"].notna()
        frame.loc[mask, "task_name"] = "task_c"
    return frame


def filter_frame_for_task_mode(frame: pd.DataFrame, task_mode: str) -> pd.DataFrame:
    frame = infer_task_from_frame(frame)
    if task_mode == "joint":
        return frame.reset_index(drop=True)
    if task_mode == "task_a":
        return frame.loc[frame["task_name"] == "task_a"].reset_index(drop=True)
    if task_mode == "task_c":
        return frame.loc[frame["task_name"] == "task_c"].reset_index(drop=True)
    raise ValueError(f"Unsupported task_mode: {task_mode}")


def summarize_frame(frame: pd.DataFrame, split_name: str) -> dict[str, Any]:
    task_counts = Counter(frame["task_name"].tolist()) if "task_name" in frame.columns else Counter()
    label_counts = Counter(int(x) for x in frame["label"].tolist()) if "label" in frame.columns else Counter()
    language_counts = Counter(str(x) for x in frame["language"].fillna("unknown").tolist()) if "language" in frame.columns else Counter()
    return {
        "split": split_name,
        "num_rows": int(len(frame)),
        "task_counts": dict(sorted(task_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
    }


def compute_task_a_class_weights(frame: pd.DataFrame, enabled: bool) -> list[float] | None:
    if not enabled:
        return None
    task_a_frame = frame.loc[frame["task_name"] == "task_a"]
    if task_a_frame.empty:
        return None
    counts = task_a_frame["label"].value_counts().to_dict()
    total = int(len(task_a_frame))
    num_labels = 2
    weights = []
    for label in range(num_labels):
        count = int(counts.get(label, 0))
        if count == 0:
            weights.append(1.0)
        else:
            weights.append(total / (num_labels * count))
    return [float(x) for x in weights]


def build_joint_sample_weights(frame: pd.DataFrame, enabled: bool) -> np.ndarray | None:
    if not enabled:
        return None
    weights = np.ones(len(frame), dtype=np.float64)
    if "task_name" not in frame.columns or "label" not in frame.columns:
        return weights

    task_a_mask = frame["task_name"] == "task_a"
    task_a = frame.loc[task_a_mask]
    if task_a.empty:
        return weights

    counts = task_a["label"].value_counts().to_dict()
    total = int(len(task_a))
    for idx, row in frame.iterrows():
        if row["task_name"] == "task_a":
            label = int(row["label"])
            count = int(counts.get(label, 1))
            weights[idx] = total / (2.0 * count)
        else:
            weights[idx] = 1.0
    return weights


class StudentDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizer: AutoTokenizer,
        max_length: int,
        teacher_targets: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.teacher_targets = teacher_targets or {}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        task_name = row["task_name"]

        if task_name == "task_a":
            encoded = self.tokenizer(
                row["text"],
                truncation=True,
                max_length=self.max_length,
                padding=False,
                return_tensors=None,
            )
            text_payload = {"text": row["text"], "text_left": None, "text_right": None}
            task_id = 0
        else:
            encoded = self.tokenizer(
                row["text_left"],
                row["text_right"],
                truncation=True,
                max_length=self.max_length,
                padding=False,
                return_tensors=None,
            )
            text_payload = {
                "text": None,
                "text_left": row["text_left"],
                "text_right": row["text_right"],
            }
            task_id = 1

        teacher_target = self.teacher_targets.get(str(row["id"]), {})
        return {
            "id": str(row["id"]),
            "task_name": task_name,
            "task_id": task_id,
            "label": int(row["label"]),
            "language": str(row["language"]),
            "routing_target": teacher_target.get("router_weights"),
            "teacher_logits": teacher_target.get("teacher_logits"),
            "rephrase_text": None if "rephrase" not in row or pd.isna(row.get("rephrase")) else row.get("rephrase"),
            **text_payload,
            **encoded,
        }


class StudentCollator:
    def __init__(self, tokenizer: AutoTokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        ids = [item.pop("id") for item in batch]
        task_names = [item.pop("task_name") for item in batch]
        task_ids = torch.tensor([item.pop("task_id") for item in batch], dtype=torch.long)
        labels = torch.tensor([item.pop("label") for item in batch], dtype=torch.long)
        languages = [item.pop("language") for item in batch]
        routing_targets_raw = [item.pop("routing_target") for item in batch]
        teacher_logits_raw = [item.pop("teacher_logits") for item in batch]
        rephrase_texts = [item.pop("rephrase_text") for item in batch]

        text_payload = {
            "text": [item.pop("text") for item in batch],
            "text_left": [item.pop("text_left") for item in batch],
            "text_right": [item.pop("text_right") for item in batch],
            "rephrase_text": rephrase_texts,
        }

        encoded = self.tokenizer.pad(batch, padding=True, return_tensors="pt")
        encoded["ids"] = ids
        encoded["task_names"] = task_names
        encoded["task_ids"] = task_ids
        encoded["labels"] = labels
        encoded["languages"] = languages

        if all(target is not None for target in routing_targets_raw):
            encoded["routing_targets"] = torch.tensor(routing_targets_raw, dtype=torch.float32)

        if all(target is not None for target in teacher_logits_raw):
            encoded["teacher_logits"] = {
                "cue": torch.tensor([target["cue"] for target in teacher_logits_raw], dtype=torch.float32),
                "subtle": torch.tensor([target["subtle"] for target in teacher_logits_raw], dtype=torch.float32),
                "pair": torch.tensor([target["pair"] for target in teacher_logits_raw], dtype=torch.float32),
            }

        encoded.update(text_payload)
        return encoded


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        elif isinstance(value, dict):
            moved[key] = {
                sub_key: sub_value.to(device) if isinstance(sub_value, torch.Tensor) else sub_value
                for sub_key, sub_value in value.items()
            }
        else:
            moved[key] = value
    return moved


def mix_teacher_logits(
    teacher_logits: dict[str, torch.Tensor] | None,
    router_targets: torch.Tensor | None,
) -> torch.Tensor | None:
    if teacher_logits is None or router_targets is None:
        return None
    stacked = torch.stack(
        [
            teacher_logits["cue"],
            teacher_logits["subtle"],
            teacher_logits["pair"],
        ],
        dim=1,
    )
    return (stacked * router_targets.unsqueeze(-1)).sum(dim=1)


def compute_task_a_metrics(labels: list[int], preds: list[int]) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        labels=[1],
        average=None,
        zero_division=0,
    )
    return {
        "sarcastic_precision": float(precision[0]),
        "sarcastic_recall": float(recall[0]),
        "sarcastic_f1": float(f1[0]),
    }


def compute_task_c_metrics(labels: list[int], preds: list[int]) -> dict[str, float]:
    return {"accuracy": float(accuracy_score(labels, preds))}


def compute_confusion_counts(labels: list[int], preds: list[int]) -> dict[str, int]:
    tp = sum(1 for y, p in zip(labels, preds, strict=False) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds, strict=False) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds, strict=False) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds, strict=False) if y == 1 and p == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def _get_autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=enabled)
    return torch.autocast(device_type=device.type, enabled=False)


def evaluate(
    model: HybridStudentModel,
    dataloader: DataLoader,
    device: torch.device,
    mixed_precision: bool,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    model.eval()

    task_a_labels: list[int] = []
    task_a_preds: list[int] = []
    task_a_positive_probs: list[float] = []

    task_c_labels: list[int] = []
    task_c_preds: list[int] = []

    records: list[dict[str, Any]] = []
    pooled_outputs: list[np.ndarray] = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            batch = move_batch_to_device(batch, device)
            ranking_labels = batch["labels"].float()

            with _get_autocast_context(device, mixed_precision and device.type == "cuda"):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch.get("token_type_ids"),
                    task_ids=batch["task_ids"],
                    labels=batch["labels"],
                    ranking_labels=ranking_labels,
                    routing_targets=batch.get("routing_targets"),
                )

            pooled_outputs.append(outputs.pooled_output.detach().cpu().numpy())

            task_a_logits = outputs.task_a_logits
            task_c_logits = outputs.task_c_logits
            routing_probs = torch.softmax(outputs.routing_logits, dim=-1) if outputs.routing_logits is not None else None

            for idx, example_id in enumerate(batch["ids"]):
                task_name = batch["task_names"][idx]
                label = int(batch["labels"][idx].item())
                record = {
                    "id": example_id,
                    "task": task_name,
                    "label": label,
                    "language": batch["languages"][idx],
                }

                if task_name == "task_a":
                    logits = task_a_logits[idx]
                    probs = torch.softmax(logits, dim=-1)
                    pred = int(torch.argmax(logits).item())
                    task_a_labels.append(label)
                    task_a_preds.append(pred)
                    task_a_positive_probs.append(float(probs[1].detach().cpu().item()))
                    record["logits"] = logits.detach().cpu().tolist()
                    record["prediction"] = pred
                    record["positive_probability"] = float(probs[1].detach().cpu().item())
                    record["text"] = batch["text"][idx]
                else:
                    logits = task_c_logits[idx]
                    pred = int(torch.argmax(logits).item())
                    task_c_labels.append(label)
                    task_c_preds.append(pred)
                    record["logits"] = logits.detach().cpu().tolist()
                    record["prediction"] = pred
                    record["text_left"] = batch["text_left"][idx]
                    record["text_right"] = batch["text_right"][idx]
                    if outputs.task_c_ranking_scores is not None:
                        record["ranking_score"] = float(outputs.task_c_ranking_scores[idx].detach().cpu().item())

                if routing_probs is not None:
                    record["routing_distribution"] = routing_probs[idx].detach().cpu().tolist()

                records.append(record)

    metrics: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, Any] = {}

    if task_a_labels:
        metrics["task_a"] = compute_task_a_metrics(task_a_labels, task_a_preds)
        diagnostics["task_a"] = {
            "true_label_counts": dict(sorted(Counter(task_a_labels).items())),
            "pred_label_counts": dict(sorted(Counter(task_a_preds).items())),
            "positive_prediction_rate": float(sum(1 for p in task_a_preds if p == 1) / len(task_a_preds)),
            "positive_probability_mean": float(np.mean(task_a_positive_probs)) if task_a_positive_probs else 0.0,
            "positive_probability_std": float(np.std(task_a_positive_probs)) if task_a_positive_probs else 0.0,
            "confusion": compute_confusion_counts(task_a_labels, task_a_preds),
        }

    if task_c_labels:
        metrics["task_c"] = compute_task_c_metrics(task_c_labels, task_c_preds)
        diagnostics["task_c"] = {
            "true_label_counts": dict(sorted(Counter(task_c_labels).items())),
            "pred_label_counts": dict(sorted(Counter(task_c_preds).items())),
        }

    pooled = np.concatenate(pooled_outputs, axis=0) if pooled_outputs else np.empty((0, 0), dtype=np.float32)
    return metrics, records, pooled, diagnostics


def compute_tracking_metric(metrics: dict[str, dict[str, float]]) -> float:
    score = 0.0
    if "task_a" in metrics:
        score += float(metrics["task_a"]["sarcastic_f1"])
    if "task_c" in metrics:
        score += float(metrics["task_c"]["accuracy"])
    return score


def train_student(config: StudentConfig) -> dict[str, Any]:
    set_seed(config.seed)

    output_dir = config.resolved_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "resolved_config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False, allow_unicode=True)

    train_frame = filter_frame_for_task_mode(read_jsonl_files(config.resolved_train_files), config.task_mode)
    dev_frame = filter_frame_for_task_mode(read_jsonl_files(config.resolved_dev_files), config.task_mode)

    train_router_outputs = read_router_outputs(config.resolved_train_router_outputs) if config.resolved_train_router_outputs else {}
    dev_router_outputs = read_router_outputs(config.resolved_dev_router_outputs) if config.resolved_dev_router_outputs else {}

    dataset_summary = {
        "train": summarize_frame(train_frame, "train"),
        "dev": summarize_frame(dev_frame, "dev"),
        "router_targets_available_train": int(sum(1 for row_id in train_frame["id"].astype(str).tolist() if row_id in train_router_outputs)),
        "router_targets_available_dev": int(sum(1 for row_id in dev_frame["id"].astype(str).tolist() if row_id in dev_router_outputs)),
    }
    save_json(dataset_summary, output_dir / "dataset_summary.json")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    train_dataset = StudentDataset(train_frame, tokenizer, config.max_length, teacher_targets=train_router_outputs)
    dev_dataset = StudentDataset(dev_frame, tokenizer, config.max_length, teacher_targets=dev_router_outputs)
    collator = StudentCollator(tokenizer)

    sampler = None
    shuffle = True
    sample_weights = build_joint_sample_weights(train_frame, config.use_task_a_weighted_sampler)
    if sample_weights is not None:
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=shuffle,
        sampler=sampler,
        collate_fn=collator,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    device = config.resolved_device
    amp_enabled = config.mixed_precision and device.type == "cuda"

    task_a_class_weights = compute_task_a_class_weights(train_frame, config.use_task_a_class_weighting)
    task_a_class_weights_tensor = (
        torch.tensor(task_a_class_weights, dtype=torch.float32, device=device)
        if task_a_class_weights is not None
        else None
    )

    model = HybridStudentModel(
        model_name=config.model_name,
        enable_task_a=config.task_mode in {"task_a", "joint"},
        enable_task_c=config.task_mode in {"task_c", "joint"},
        enable_task_c_ranking=config.enable_task_c_ranking,
        enable_routing_head=config.enable_routing_head,
        ranking_loss_weight=config.ranking_loss_weight,
        routing_loss_weight=config.routing_loss_weight,
        semantic_projection_dim=config.semantic_projection_dim,
    ).to(device)

    model = model.float()

    no_decay = {"bias", "LayerNorm.weight"}
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and not any(term in n for term in no_decay)],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if p.requires_grad and any(term in n for term in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=config.learning_rate)

    updates_per_epoch = math.ceil(len(train_loader) / max(1, config.grad_accumulation_steps))
    total_steps = max(1, updates_per_epoch * config.num_epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * config.warmup_ratio),
        num_training_steps=total_steps,
    )

    scaler = torch.amp.GradScaler(enabled=amp_enabled)

    startup_info = {
        "device": str(device),
        "amp_enabled": amp_enabled,
        "task_mode": config.task_mode,
        "task_a_class_weights": task_a_class_weights,
        "use_task_a_weighted_sampler": config.use_task_a_weighted_sampler,
        "dataset_summary": dataset_summary,
    }
    print(json.dumps(startup_info, ensure_ascii=False))

    best_metric = float("-inf")
    best_summary: dict[str, Any] | None = None
    best_diagnostics: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_components = {
            "hard_a": 0.0,
            "hard_c": 0.0,
            "kd_a": 0.0,
            "kd_c": 0.0,
            "rank_c": 0.0,
            "route": 0.0,
            "repr": 0.0,
        }

        train_bar = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            desc=f"Epoch {epoch}",
            leave=True,
        )

        for step, batch in train_bar:
            batch = move_batch_to_device(batch, device)
            task_a_mask = batch["task_ids"] == 0
            task_c_mask = batch["task_ids"] == 1

            with _get_autocast_context(device, amp_enabled):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch.get("token_type_ids"),
                    task_ids=batch["task_ids"],
                    labels=None,
                    ranking_labels=None,
                    routing_targets=None,
                )

                hard_a = torch.zeros((), device=device)
                if config.use_hard_a and outputs.task_a_logits is not None and torch.any(task_a_mask):
                    task_a_logits = outputs.task_a_logits
                    task_a_labels = batch["labels"]
                    if task_a_class_weights_tensor is not None:
                        hard_a = torch.nn.functional.cross_entropy(
                            task_a_logits[task_a_mask],
                            task_a_labels[task_a_mask],
                            weight=task_a_class_weights_tensor,
                        )
                    else:
                        hard_a = masked_cross_entropy_loss(task_a_logits, task_a_labels, task_a_mask)

                hard_c = (
                    masked_cross_entropy_loss(outputs.task_c_logits, batch["labels"], task_c_mask)
                    if config.use_hard_c and outputs.task_c_logits is not None and torch.any(task_c_mask)
                    else torch.zeros((), device=device)
                )

                mixed_teacher_logits = mix_teacher_logits(batch.get("teacher_logits"), batch.get("routing_targets"))

                kd_a = (
                    temperature_scaled_kd_loss(outputs.task_a_logits, mixed_teacher_logits, task_a_mask, config.kd_temperature)
                    if config.use_kd_a and outputs.task_a_logits is not None and mixed_teacher_logits is not None and torch.any(task_a_mask)
                    else torch.zeros((), device=device)
                )

                kd_c = (
                    temperature_scaled_kd_loss(outputs.task_c_logits, mixed_teacher_logits, task_c_mask, config.kd_temperature)
                    if config.use_kd_c and outputs.task_c_logits is not None and mixed_teacher_logits is not None and torch.any(task_c_mask)
                    else torch.zeros((), device=device)
                )

                rank_c = (
                    task_c_margin_ranking_loss(outputs.task_c_ranking_scores, batch["labels"], task_c_mask, config.ranking_margin)
                    if config.use_rank_c and config.enable_task_c_ranking and outputs.task_c_ranking_scores is not None and torch.any(task_c_mask)
                    else torch.zeros((), device=device)
                )

                route = (
                    router_imitation_kl_loss(outputs.routing_logits, batch.get("routing_targets"))
                    if config.use_route and config.enable_routing_head and outputs.routing_logits is not None and batch.get("routing_targets") is not None
                    else torch.zeros((), device=device)
                )

                repr_loss = torch.zeros((), device=device)
                if config.use_repr and outputs.semantic_projection is not None:
                    valid_repr_mask_list = [
                        task_name == "task_a" and rephrase is not None and str(rephrase).strip() != ""
                        for task_name, rephrase in zip(batch["task_names"], batch["rephrase_text"])
                    ]
                    valid_repr_mask = torch.tensor(valid_repr_mask_list, dtype=torch.bool, device=device)

                    if torch.any(valid_repr_mask):
                        rephrase_texts = [
                            text for text, valid in zip(batch["rephrase_text"], valid_repr_mask_list)
                            if valid
                        ]
                        rephrase_inputs = tokenizer(
                            rephrase_texts,
                            truncation=True,
                            max_length=config.max_length,
                            padding=True,
                            return_tensors="pt",
                        )
                        rephrase_inputs = {k: v.to(device) for k, v in rephrase_inputs.items()}

                        rephrase_task_ids = torch.zeros(len(rephrase_texts), dtype=torch.long, device=device)

                        rephrase_outputs = model(
                            input_ids=rephrase_inputs["input_ids"],
                            attention_mask=rephrase_inputs["attention_mask"],
                            token_type_ids=rephrase_inputs.get("token_type_ids"),
                            task_ids=rephrase_task_ids,
                            labels=None,
                            ranking_labels=None,
                            routing_targets=None,
                        )

                        reference_projection = torch.zeros_like(outputs.semantic_projection)
                        reference_projection[valid_repr_mask] = rephrase_outputs.semantic_projection
                        repr_loss = semantic_alignment_loss(
                            outputs.semantic_projection,
                            reference_projection,
                            valid_repr_mask,
                        )

                total_loss = (
                    config.lambda_hard_a * hard_a
                    + config.lambda_hard_c * hard_c
                    + config.lambda_kd_a * kd_a
                    + config.lambda_kd_c * kd_c
                    + config.lambda_rank_c * rank_c
                    + config.lambda_route * route
                    + config.lambda_repr * repr_loss
                )
                loss = total_loss / config.grad_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item())
            running_components["hard_a"] += float(hard_a.item())
            running_components["hard_c"] += float(hard_c.item())
            running_components["kd_a"] += float(kd_a.item())
            running_components["kd_c"] += float(kd_c.item())
            running_components["rank_c"] += float(rank_c.item())
            running_components["route"] += float(route.item())
            running_components["repr"] += float(repr_loss.item())

            if step % config.grad_accumulation_steps == 0 or step == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)

                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 10 == 0:
                train_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        metrics, val_records, pooled, diagnostics = evaluate(model, dev_loader, device, config.mixed_precision)
        tracked_metric = compute_tracking_metric(metrics)

        history_item = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(train_loader)),
            "loss_components": {key: value / max(1, len(train_loader)) for key, value in running_components.items()},
            "metrics": metrics,
            "diagnostics": diagnostics,
            "tracking_metric": tracked_metric,
        }
        history.append(history_item)
        print(json.dumps(history_item, ensure_ascii=False))

        if tracked_metric >= best_metric:
            best_metric = tracked_metric
            best_summary = metrics
            best_diagnostics = diagnostics

            checkpoint_dir = output_dir / "best_checkpoint"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            model.encoder.save_pretrained(checkpoint_dir / "encoder")
            tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
            torch.save(model.state_dict(), checkpoint_dir / "model_state.pt")
            torch.save(
                {
                    "model_name": config.model_name,
                    "task_mode": config.task_mode,
                    "enable_task_c_ranking": config.enable_task_c_ranking,
                    "enable_routing_head": config.enable_routing_head,
                    "ranking_loss_weight": config.ranking_loss_weight,
                    "routing_loss_weight": config.routing_loss_weight,
                    "task_a_class_weights": task_a_class_weights,
                },
                checkpoint_dir / "head_config.pt",
            )

            save_jsonl(val_records, output_dir / "validation_predictions.jsonl")
            np.savez_compressed(output_dir / "validation_hidden_representations.npz", pooled=pooled)

            if config.save_diagnostics:
                save_json(diagnostics, output_dir / "validation_diagnostics.json")

    summary = {
        "experiment_name": config.experiment_name,
        "model_name": config.model_name,
        "task_mode": config.task_mode,
        "seed": config.seed,
        "device": str(device),
        "best_metric": float(best_metric),
        "best_validation_metrics": best_summary,
        "best_validation_diagnostics": best_diagnostics,
        "history": history,
    }
    save_json(summary, output_dir / "training_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a hybrid multitask student for sarcasm Task A/Task C.")
    parser.add_argument("--config", default=None, help="Optional YAML config path.")
    parser.add_argument("--experiment-name", default="hybrid_student")
    parser.add_argument("--model-name", default="xlm-roberta-base")
    parser.add_argument("--task-mode", choices=["task_a", "task_c", "joint"], default="joint")
    parser.add_argument("--train-files", nargs="+", default=None)
    parser.add_argument("--dev-files", nargs="+", default=None)
    parser.add_argument("--output-dir", default="outputs/students/default")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-epochs", type=int, default=4)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--grad-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--enable-task-c-ranking", action="store_true")
    parser.add_argument("--ranking-loss-weight", type=float, default=0.0)
    parser.add_argument("--enable-routing-head", action="store_true")
    parser.add_argument("--routing-loss-weight", type=float, default=0.0)
    parser.add_argument("--train-router-outputs", nargs="*", default=None)
    parser.add_argument("--dev-router-outputs", nargs="*", default=None")
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument("--ranking-margin", type=float, default=0.2)
    parser.add_argument("--semantic-projection-dim", type=int, default=256)
    parser.add_argument("--lambda-hard-a", type=float, default=1.0)
    parser.add_argument("--lambda-hard-c", type=float, default=1.0)
    parser.add_argument("--lambda-kd-a", type=float, default=1.0)
    parser.add_argument("--lambda-kd-c", type=float, default=1.0)
    parser.add_argument("--lambda-rank-c", type=float, default=0.2)
    parser.add_argument("--lambda-route", type=float, default=0.2)
    parser.add_argument("--lambda-repr", type=float, default=0.1)
    parser.add_argument("--disable-hard-a", action="store_true")
    parser.add_argument("--disable-hard-c", action="store_true")
    parser.add_argument("--disable-kd-a", action="store_true")
    parser.add_argument("--disable-kd-c", action="store_true")
    parser.add_argument("--disable-rank-c", action="store_true")
    parser.add_argument("--disable-route", action="store_true")
    parser.add_argument("--disable-repr", action="store_true")
    parser.add_argument("--disable-task-a-class-weighting", action="store_true")
    parser.add_argument("--enable-task-a-weighted-sampler", action="store_true")
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config)
    else:
        if not args.train_files or not args.dev_files:
            raise ValueError("--train-files and --dev-files are required when --config is not used.")

        config = StudentConfig(
            experiment_name=args.experiment_name,
            model_name=args.model_name,
            train_files=args.train_files,
            dev_files=args.dev_files,
            output_dir=args.output_dir,
            task_mode=args.task_mode,
            seed=args.seed,
            max_length=args.max_length,
            train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            num_epochs=args.num_epochs,
            warmup_ratio=args.warmup_ratio,
            grad_accumulation_steps=args.grad_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            mixed_precision=args.mixed_precision,
            device=args.device,
            enable_task_c_ranking=args.enable_task_c_ranking,
            ranking_loss_weight=args.ranking_loss_weight,
            enable_routing_head=args.enable_routing_head,
            routing_loss_weight=args.routing_loss_weight,
            train_router_outputs=args.train_router_outputs,
            dev_router_outputs=args.dev_router_outputs,
            kd_temperature=args.kd_temperature,
            ranking_margin=args.ranking_margin,
            semantic_projection_dim=args.semantic_projection_dim,
            lambda_hard_a=args.lambda_hard_a,
            lambda_hard_c=args.lambda_hard_c,
            lambda_kd_a=args.lambda_kd_a,
            lambda_kd_c=args.lambda_kd_c,
            lambda_rank_c=args.lambda_rank_c,
            lambda_route=args.lambda_route,
            lambda_repr=args.lambda_repr,
            use_hard_a=not args.disable_hard_a,
            use_hard_c=not args.disable_hard_c,
            use_kd_a=not args.disable_kd_a,
            use_kd_c=not args.disable_kd_c,
            use_rank_c=not args.disable_rank_c,
            use_route=not args.disable_route,
            use_repr=not args.disable_repr,
            use_task_a_class_weighting=not args.disable_task_a_class_weighting,
            use_task_a_weighted_sampler=args.enable_task_a_weighted_sampler,
        )

    summary = train_student(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()