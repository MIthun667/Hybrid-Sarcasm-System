from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from data.expert_sampling import save_expert_stats, specialize_training_frame


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TeacherConfig:
    experiment_name: str
    task: str
    model_name: str
    train_files: list[str]
    dev_files: list[str]
    output_dir: str

    seed: int = 13
    max_length: int = 128
    train_batch_size: int = 8
    eval_batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    grad_accumulation_steps: int = 1
    max_grad_norm: float = 1.0

    dev_metric: str | None = None
    mixed_precision: bool = True
    save_hidden_representations: bool = True
    save_logits: bool = True
    save_predictions: bool = True

    ranking_loss_weight: float = 0.0
    ranking_output: bool = False
    num_labels: int = 2

    teacher_role: str = "generic"
    specialization_enabled: bool = False
    specialization_strength: float = 1.0
    baseline_confidence_path: str | None = None
    enable_swapped_pairs: bool = True
    enable_hard_negatives: bool = True
    hard_negative_ratio: float = 0.5

    # new/debugging-related options
    device: str = "auto"
    use_class_weighting: bool = True
    log_prediction_diagnostics: bool = True
    save_diagnostics: bool = True

    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def resolved_dev_metric(self) -> str:
        if self.dev_metric:
            return self.dev_metric
        return "sarcastic_f1" if self.task == "task_a" else "accuracy"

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
    def resolved_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            print(json.dumps({"warning": "CUDA requested but unavailable, falling back to CPU"}))
            return torch.device("cpu")
        return torch.device(self.device)


def load_config(path: str | Path) -> TeacherConfig:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    known_keys = {
        "experiment_name",
        "task",
        "model_name",
        "train_files",
        "dev_files",
        "output_dir",
        "seed",
        "max_length",
        "train_batch_size",
        "eval_batch_size",
        "learning_rate",
        "weight_decay",
        "num_epochs",
        "warmup_ratio",
        "grad_accumulation_steps",
        "max_grad_norm",
        "dev_metric",
        "mixed_precision",
        "save_hidden_representations",
        "save_logits",
        "save_predictions",
        "ranking_loss_weight",
        "ranking_output",
        "num_labels",
        "teacher_role",
        "specialization_enabled",
        "specialization_strength",
        "baseline_confidence_path",
        "enable_swapped_pairs",
        "enable_hard_negatives",
        "hard_negative_ratio",
        "device",
        "use_class_weighting",
        "log_prediction_diagnostics",
        "save_diagnostics",
    }

    extra = {key: value for key, value in raw.items() if key not in known_keys}
    return TeacherConfig(**{**raw, "extra": extra})


def save_config(config: TeacherConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False, allow_unicode=True)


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
        raise FileNotFoundError(f"Missing required JSONL input files:\n{formatted}")

    frames = [pd.read_json(path, orient="records", lines=True) for path in paths]
    if not frames:
        raise ValueError("No input files were provided.")

    frame = pd.concat(frames, ignore_index=True)
    if "label" not in frame.columns:
        raise ValueError("Input frame must contain a 'label' column.")
    return frame


def summarize_label_distribution(frame: pd.DataFrame, split_name: str) -> dict[str, Any]:
    counts = frame["label"].value_counts(dropna=False).sort_index().to_dict()
    total = int(len(frame))
    ratios = {str(k): float(v / total) if total > 0 else 0.0 for k, v in counts.items()}
    return {
        "split": split_name,
        "num_rows": total,
        "label_counts": {str(k): int(v) for k, v in counts.items()},
        "label_ratios": ratios,
    }


class TaskADataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer: AutoTokenizer, max_length: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        encoded = self.tokenizer(
            row["text"],
            padding=False,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        return {
            "id": str(row["id"]),
            "text": row["text"],
            "labels": int(row["label"]),
            "language": str(row["language"]),
            **encoded,
        }


class TaskCDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer: AutoTokenizer, max_length: int) -> None:
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        encoded = self.tokenizer(
            row["text_left"],
            row["text_right"],
            padding=False,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        return {
            "id": str(row["id"]),
            "text_left": row["text_left"],
            "text_right": row["text_right"],
            "labels": int(row["label"]),
            "language": str(row["language"]),
            **encoded,
        }


def build_dataset(config: TeacherConfig, frame: pd.DataFrame, tokenizer: AutoTokenizer) -> Dataset:
    if config.task == "task_a":
        return TaskADataset(frame, tokenizer, config.max_length)
    if config.task == "task_c":
        return TaskCDataset(frame, tokenizer, config.max_length)
    raise ValueError(f"Unsupported task: {config.task}")


class BatchCollator:
    def __init__(self, tokenizer: AutoTokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        labels = torch.tensor([item.pop("labels") for item in batch], dtype=torch.long)
        ids = [item.pop("id") for item in batch]
        languages = [item.pop("language") for item in batch]

        text_payload: dict[str, Any] = {}
        if "text" in batch[0]:
            text_payload["text"] = [item.pop("text") for item in batch]
        else:
            text_payload["text_left"] = [item.pop("text_left") for item in batch]
            text_payload["text_right"] = [item.pop("text_right") for item in batch]

        encoded = self.tokenizer.pad(batch, padding=True, return_tensors="pt")
        encoded["labels"] = labels
        encoded["ids"] = ids
        encoded["languages"] = languages
        encoded.update(text_payload)
        return encoded


class TeacherModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_labels: int = 2,
        ranking_output: bool = False,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        dropout_prob = getattr(self.backbone.config, "hidden_dropout_prob", 0.1)
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.ranking_head = nn.Linear(hidden_size, 1) if ranking_output else None

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.clone().detach().float())
        else:
            self.class_weights = None

    def _pooled_output(self, outputs: Any, attention_mask: torch.Tensor | None) -> torch.Tensor:
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output

        last_hidden = outputs.last_hidden_state
        if attention_mask is None:
            return last_hidden[:, 0]

        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        summed = (last_hidden * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return summed / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        ranking_labels: torch.Tensor | None = None,
        ranking_loss_weight: float = 0.0,
    ) -> dict[str, torch.Tensor | None]:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        pooled = self.dropout(self._pooled_output(outputs, attention_mask))
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits,
                labels,
                weight=self.class_weights if self.class_weights is not None else None,
            )

        rank_scores = None
        if self.ranking_head is not None:
            rank_scores = self.ranking_head(pooled).squeeze(-1)
            if ranking_labels is not None and ranking_loss_weight > 0.0:
                ranking_loss = nn.functional.binary_cross_entropy_with_logits(
                    rank_scores,
                    ranking_labels.float(),
                )
                loss = (
                    ranking_loss * ranking_loss_weight
                    if loss is None
                    else loss + (ranking_loss_weight * ranking_loss)
                )

        return {
            "loss": loss,
            "logits": logits,
            "rank_scores": rank_scores,
            "hidden": pooled,
        }


def load_teacher_checkpoint(
    checkpoint_dir: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[TeacherModel, AutoTokenizer, dict[str, Any]]:
    checkpoint_path = Path(checkpoint_dir)
    device = torch.device(device)

    head_config = torch.load(checkpoint_path / "head_config.pt", map_location="cpu")
    class_weights = head_config.get("class_weights")
    class_weights_tensor = None
    if class_weights is not None:
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

    model = TeacherModel(
        model_name=str(checkpoint_path / "backbone"),
        num_labels=int(head_config["num_labels"]),
        ranking_output=bool(head_config["ranking_output"]),
        class_weights=class_weights_tensor,
    )
    state_dict = torch.load(checkpoint_path / "model_state.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path / "tokenizer", use_fast=True)
    return model, tokenizer, head_config


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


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


def compute_metrics(task: str, labels: list[int], preds: list[int]) -> dict[str, float]:
    if task == "task_a":
        return compute_task_a_metrics(labels, preds)
    if task == "task_c":
        return compute_task_c_metrics(labels, preds)
    raise ValueError(f"Unsupported task: {task}")


def build_optimizer_and_scheduler(
    model: nn.Module,
    config: TeacherConfig,
    total_train_steps: int,
) -> tuple[torch.optim.Optimizer, Any]:
    no_decay = {"bias", "LayerNorm.weight"}
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(term in n for term in no_decay)
            ],
            "weight_decay": config.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(term in n for term in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=config.learning_rate)
    warmup_steps = int(total_train_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )
    return optimizer, scheduler


def _get_autocast_context(device: torch.device, enabled: bool):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=enabled)
    return torch.autocast(device_type=device.type, enabled=False)


def compute_class_weights(
    frame: pd.DataFrame,
    num_labels: int,
    enabled: bool,
) -> list[float] | None:
    if not enabled:
        return None

    counts = frame["label"].value_counts().to_dict()
    total = int(len(frame))
    if total == 0:
        return None

    weights = []
    for label in range(num_labels):
        count = int(counts.get(label, 0))
        if count == 0:
            weights.append(1.0)
        else:
            weights.append(total / (num_labels * count))

    return [float(w) for w in weights]


def compute_confusion_counts(labels: list[int], preds: list[int]) -> dict[str, int]:
    tp = sum(1 for y, p in zip(labels, preds, strict=False) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds, strict=False) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds, strict=False) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds, strict=False) if y == 1 and p == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def evaluate(
    model: TeacherModel,
    dataloader: DataLoader,
    device: torch.device,
    config: TeacherConfig,
) -> tuple[dict[str, float], list[dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    model.eval()

    all_labels: list[int] = []
    all_preds: list[int] = []
    all_positive_probs: list[float] = []
    prediction_records: list[dict[str, Any]] = []
    logits_list: list[np.ndarray] = []
    hidden_list: list[np.ndarray] = []
    rank_list: list[np.ndarray] = []
    eval_losses: list[float] = []

    autocast_enabled = config.mixed_precision and device.type == "cuda"

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            batch = move_batch_to_device(batch, device)

            ranking_labels = (
                batch["labels"].float()
                if config.task == "task_c" and config.ranking_output
                else None
            )

            with _get_autocast_context(device, autocast_enabled):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch.get("token_type_ids"),
                    labels=batch["labels"],
                    ranking_labels=ranking_labels,
                    ranking_loss_weight=config.ranking_loss_weight,
                )

            logits = outputs["logits"]
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            labels = batch["labels"]

            if outputs["loss"] is not None:
                eval_losses.append(float(outputs["loss"].detach().cpu().item()))

            all_labels.extend(labels.detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())

            if probs.shape[-1] > 1:
                all_positive_probs.extend(probs[:, 1].detach().cpu().tolist())
            else:
                all_positive_probs.extend(probs[:, 0].detach().cpu().tolist())

            logits_list.append(logits.detach().cpu().numpy())
            hidden_list.append(outputs["hidden"].detach().cpu().numpy())

            if outputs["rank_scores"] is not None:
                rank_list.append(outputs["rank_scores"].detach().cpu().numpy())

            for idx, example_id in enumerate(batch["ids"]):
                record = {
                    "id": example_id,
                    "label": int(labels[idx].item()),
                    "prediction": int(preds[idx].item()),
                    "language": batch["languages"][idx],
                    "logits": logits[idx].detach().cpu().tolist(),
                    "positive_probability": float(probs[idx, 1].detach().cpu().item())
                    if probs.shape[-1] > 1
                    else float(probs[idx, 0].detach().cpu().item()),
                }

                if "text" in batch:
                    record["text"] = batch["text"][idx]
                else:
                    record["text_left"] = batch["text_left"][idx]
                    record["text_right"] = batch["text_right"][idx]

                if outputs["rank_scores"] is not None:
                    record["rank_score"] = float(outputs["rank_scores"][idx].detach().cpu().item())

                prediction_records.append(record)

    metrics = compute_metrics(config.task, all_labels, all_preds)

    label_counter = Counter(all_labels)
    pred_counter = Counter(all_preds)
    confusion = compute_confusion_counts(all_labels, all_preds) if config.task == "task_a" else {}

    diagnostics = {
        "eval_loss": float(np.mean(eval_losses)) if eval_losses else None,
        "true_label_counts": {str(k): int(v) for k, v in sorted(label_counter.items())},
        "pred_label_counts": {str(k): int(v) for k, v in sorted(pred_counter.items())},
        "positive_prediction_rate": float(sum(1 for p in all_preds if p == 1) / len(all_preds))
        if all_preds
        else 0.0,
        "positive_probability_mean": float(np.mean(all_positive_probs)) if all_positive_probs else 0.0,
        "positive_probability_std": float(np.std(all_positive_probs)) if all_positive_probs else 0.0,
        "confusion": confusion,
    }

    artifact_arrays = {
        "labels": np.asarray(all_labels, dtype=np.int64),
        "preds": np.asarray(all_preds, dtype=np.int64),
        "logits": (
            np.concatenate(logits_list, axis=0)
            if logits_list
            else np.empty((0, config.num_labels), dtype=np.float32)
        ),
        "hidden": (
            np.concatenate(hidden_list, axis=0)
            if hidden_list
            else np.empty((0, 0), dtype=np.float32)
        ),
        "positive_probs": np.asarray(all_positive_probs, dtype=np.float32),
    }

    if rank_list:
        artifact_arrays["rank_scores"] = np.concatenate(rank_list, axis=0)

    return metrics, prediction_records, artifact_arrays, diagnostics


def train_teacher(config: TeacherConfig) -> dict[str, Any]:
    set_seed(config.seed)

    output_dir = config.resolved_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "resolved_config.yaml")

    raw_train_frame = read_jsonl_files(config.resolved_train_files)
    dev_frame = read_jsonl_files(config.resolved_dev_files)

    train_distribution_before = summarize_label_distribution(raw_train_frame, "train_raw")
    dev_distribution = summarize_label_distribution(dev_frame, "dev")

    expert_sampling = specialize_training_frame(
        frame=raw_train_frame,
        task=config.task,
        expert_type=config.teacher_role,
        specialization_enabled=config.specialization_enabled,
        specialization_strength=config.specialization_strength,
        baseline_confidence_path=(
            (PROJECT_ROOT / config.baseline_confidence_path)
            if config.baseline_confidence_path
            else None
        ),
        enable_swapped_pairs=config.enable_swapped_pairs,
        enable_hard_negatives=config.enable_hard_negatives,
        hard_negative_ratio=config.hard_negative_ratio,
        seed=config.seed,
    )

    train_frame = expert_sampling.frame
    save_expert_stats(expert_sampling.stats, output_dir / "expert_dataset_stats.json")

    train_distribution_after = summarize_label_distribution(train_frame, "train_effective")
    dataset_summary = {
        "train_raw": train_distribution_before,
        "train_effective": train_distribution_after,
        "dev": dev_distribution,
    }
    save_json(dataset_summary, output_dir / "dataset_label_summary.json")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    train_dataset = build_dataset(config, train_frame, tokenizer)
    dev_dataset = build_dataset(config, dev_frame, tokenizer)
    collator = BatchCollator(tokenizer)

    train_sampler = None
    train_shuffle = True
    if config.specialization_enabled:
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(expert_sampling.weights, dtype=torch.double),
            num_samples=len(expert_sampling.weights),
            replacement=True,
        )
        train_shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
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

    class_weights = compute_class_weights(
        frame=train_frame,
        num_labels=config.num_labels,
        enabled=(config.use_class_weighting and config.task == "task_a"),
    )
    class_weights_tensor = (
        torch.tensor(class_weights, dtype=torch.float32, device=device)
        if class_weights is not None
        else None
    )

    model = TeacherModel(
        model_name=config.model_name,
        num_labels=config.num_labels,
        ranking_output=config.ranking_output,
        class_weights=class_weights_tensor,
    ).to(device)

    # keep params in FP32; AMP handles compute precision
    model = model.float()

    updates_per_epoch = math.ceil(len(train_loader) / max(1, config.grad_accumulation_steps))
    total_train_steps = max(1, updates_per_epoch * config.num_epochs)
    optimizer, scheduler = build_optimizer_and_scheduler(model, config, total_train_steps)
    scaler = torch.amp.GradScaler(enabled=amp_enabled)

    param_dtypes = sorted({str(p.dtype) for p in model.parameters()})
    startup_info = {
        "amp_enabled": amp_enabled,
        "device": str(device),
        "param_dtypes": param_dtypes,
        "class_weights": class_weights,
        "train_label_summary": train_distribution_after,
        "dev_label_summary": dev_distribution,
    }
    print(json.dumps(startup_info, ensure_ascii=False))

    best_metric = float("-inf")
    best_metrics: dict[str, float] | None = None
    best_epoch_diagnostics: dict[str, Any] | None = None
    history: list[dict[str, float | int | dict[str, Any] | None]] = []

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        autocast_enabled = amp_enabled

        train_bar = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            desc=f"Epoch {epoch}",
            leave=True,
        )

        for step, batch in train_bar:
            batch = move_batch_to_device(batch, device)
            ranking_labels = (
                batch["labels"].float()
                if config.task == "task_c" and config.ranking_output
                else None
            )

            with _get_autocast_context(device, autocast_enabled):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_type_ids=batch.get("token_type_ids"),
                    labels=batch["labels"],
                    ranking_labels=ranking_labels,
                    ranking_loss_weight=config.ranking_loss_weight,
                )
                loss = outputs["loss"] / config.grad_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item())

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

        metrics, prediction_records, artifact_arrays, diagnostics = evaluate(
            model=model,
            dataloader=dev_loader,
            device=device,
            config=config,
        )
        tracked_metric = metrics[config.resolved_dev_metric]
        epoch_train_loss = running_loss / max(1, len(train_loader))

        epoch_record = {
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            **metrics,
            "eval_loss": diagnostics["eval_loss"],
            "pred_label_counts": diagnostics["pred_label_counts"],
            "positive_prediction_rate": diagnostics["positive_prediction_rate"],
            "positive_probability_mean": diagnostics["positive_probability_mean"],
            "positive_probability_std": diagnostics["positive_probability_std"],
            "confusion": diagnostics["confusion"],
        }
        history.append(epoch_record)

        log_payload = {
            "epoch": epoch,
            "train_loss": round(epoch_train_loss, 6),
            **{key: round(value, 6) for key, value in metrics.items()},
            "eval_loss": None if diagnostics["eval_loss"] is None else round(diagnostics["eval_loss"], 6),
            "pred_label_counts": diagnostics["pred_label_counts"],
            "positive_prediction_rate": round(diagnostics["positive_prediction_rate"], 6),
            "positive_probability_mean": round(diagnostics["positive_probability_mean"], 6),
            "positive_probability_std": round(diagnostics["positive_probability_std"], 6),
            "confusion": diagnostics["confusion"],
        }
        print(json.dumps(log_payload, ensure_ascii=False))

        if tracked_metric >= best_metric:
            best_metric = tracked_metric
            best_metrics = metrics
            best_epoch_diagnostics = diagnostics

            checkpoint_dir = output_dir / "best_checkpoint"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            model.backbone.save_pretrained(checkpoint_dir / "backbone")
            tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
            torch.save(model.state_dict(), checkpoint_dir / "model_state.pt")
            torch.save(
                {
                    "num_labels": config.num_labels,
                    "ranking_output": config.ranking_output,
                    "model_name": config.model_name,
                    "class_weights": class_weights,
                },
                checkpoint_dir / "head_config.pt",
            )
            save_json(
                {
                    "best_metric": best_metric,
                    "metrics": metrics,
                    "diagnostics": diagnostics,
                },
                checkpoint_dir / "metrics.json",
            )

            if config.save_predictions:
                save_jsonl(prediction_records, output_dir / "validation_predictions.jsonl")

            if config.save_logits:
                np.savez_compressed(
                    output_dir / "validation_logits.npz",
                    logits=artifact_arrays["logits"],
                    labels=artifact_arrays["labels"],
                    preds=artifact_arrays["preds"],
                    positive_probs=artifact_arrays["positive_probs"],
                )

            if config.save_hidden_representations:
                hidden_payload = {
                    "hidden": artifact_arrays["hidden"],
                    "labels": artifact_arrays["labels"],
                    "preds": artifact_arrays["preds"],
                    "positive_probs": artifact_arrays["positive_probs"],
                }
                if "rank_scores" in artifact_arrays:
                    hidden_payload["rank_scores"] = artifact_arrays["rank_scores"]

                np.savez_compressed(
                    output_dir / "validation_hidden_representations.npz",
                    **hidden_payload,
                )

            if config.save_diagnostics:
                save_json(diagnostics, output_dir / "validation_diagnostics.json")

    summary = {
        "experiment_name": config.experiment_name,
        "task": config.task,
        "model_name": config.model_name,
        "seed": config.seed,
        "teacher_role": config.teacher_role,
        "specialization_enabled": config.specialization_enabled,
        "device": str(device),
        "best_metric_name": config.resolved_dev_metric,
        "best_metric_value": float(best_metric),
        "best_metrics": best_metrics,
        "best_epoch_diagnostics": best_epoch_diagnostics,
        "class_weights": class_weights,
        "train_rows_raw": int(len(raw_train_frame)),
        "train_rows_effective": int(len(train_frame)),
        "expert_dataset_stats_path": str(output_dir / "expert_dataset_stats.json"),
        "dataset_label_summary_path": str(output_dir / "dataset_label_summary.json"),
        "history": history,
    }
    save_json(summary, output_dir / "training_summary.json")
    return summary
