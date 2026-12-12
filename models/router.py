from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn


EXPERT_ORDER = ["cue", "subtle", "pair"]
EN_SENTIMENT_WORDS = {
    "love",
    "great",
    "amazing",
    "wonderful",
    "perfect",
    "best",
    "worst",
    "awful",
    "hate",
    "glad",
    "brilliant",
    "terrible",
    "fantastic",
    "excellent",
    "bad",
    "nice",
}
AR_SENTIMENT_WORDS = {
    "رائع",
    "ممتاز",
    "جميل",
    "حلو",
    "سيء",
    "فظيع",
    "عظيم",
    "أحب",
    "احب",
    "أكره",
    "اكره",
    "مبروك",
    "للأسف",
    "للاسف",
}


@dataclass
class RouterBatch:
    ids: list[str]
    tasks: list[str]
    labels: np.ndarray | None
    features: np.ndarray
    pseudo_targets: np.ndarray | None
    analysis_records: list[dict[str, Any]]


class SoftRouter(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.1, num_experts: int = 3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _entropy(probs: np.ndarray) -> np.ndarray:
    safe = np.clip(probs, 1e-8, 1.0)
    return -(safe * np.log(safe)).sum(axis=-1)


def _normalize_text(text: object) -> str:
    return " ".join(str(text).strip().split())


def _tokens(text: object) -> list[str]:
    return _normalize_text(text).lower().split()


def _punctuation_count(text: object) -> int:
    return sum(1 for ch in str(text) if not ch.isalnum() and not ch.isspace())


def _sentiment_hits(text: object, language: str) -> int:
    token_set = set(_tokens(text))
    lexicon = EN_SENTIMENT_WORDS if language == "en" else AR_SENTIMENT_WORDS
    return sum(1 for token in lexicon if token in token_set)


def _jaccard_similarity(left: object, right: object) -> float:
    left_tokens = set(_tokens(left))
    right_tokens = set(_tokens(right))
    if not left_tokens and not right_tokens:
        return 1.0
    union = left_tokens | right_tokens
    if not union:
        return 0.0
    return len(left_tokens & right_tokens) / len(union)


def _task_name(row: pd.Series) -> str:
    if "text_left" in row and pd.notna(row.get("text_left")):
        return "task_c"
    return "task_a"


def _pair_similarity_features(row: pd.Series) -> dict[str, float]:
    if _task_name(row) == "task_a":
        rephrase = row.get("rephrase")
        if pd.isna(rephrase) or str(rephrase).strip() == "":
            return {
                "pair_jaccard": 0.0,
                "pair_length_diff": 0.0,
                "pair_punctuation_diff": 0.0,
                "has_pair_text": 0.0,
            }
        return {
            "pair_jaccard": _jaccard_similarity(row["text"], rephrase),
            "pair_length_diff": abs(len(_tokens(row["text"])) - len(_tokens(rephrase))),
            "pair_punctuation_diff": abs(_punctuation_count(row["text"]) - _punctuation_count(rephrase)),
            "has_pair_text": 1.0,
        }
    return {
        "pair_jaccard": _jaccard_similarity(row["text_left"], row["text_right"]),
        "pair_length_diff": abs(len(_tokens(row["text_left"])) - len(_tokens(row["text_right"]))),
        "pair_punctuation_diff": abs(_punctuation_count(row["text_left"]) - _punctuation_count(row["text_right"])) ,
        "has_pair_text": 1.0,
    }


def _teacher_feature_block(logits: np.ndarray) -> dict[str, float]:
    probs = _softmax(logits.reshape(1, -1))[0]
    confidence = float(probs.max())
    pred = int(probs.argmax())
    margin = float(abs(probs[1] - probs[0]))
    entropy = float(_entropy(probs.reshape(1, -1))[0])
    return {
        "logit_0": float(logits[0]),
        "logit_1": float(logits[1]),
        "prob_0": float(probs[0]),
        "prob_1": float(probs[1]),
        "confidence": confidence,
        "entropy": entropy,
        "margin": margin,
        "prediction": float(pred),
    }


def build_feature_record(row: pd.Series, teacher_outputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    task = _task_name(row)
    text = row["text"] if task == "task_a" else f'{row["text_left"]} {row["text_right"]}'
    base = {
        "task_a_indicator": 1.0 if task == "task_a" else 0.0,
        "task_c_indicator": 1.0 if task == "task_c" else 0.0,
        "char_length": float(len(_normalize_text(text))),
        "word_length": float(len(_tokens(text))),
        "punctuation_count": float(_punctuation_count(text)),
        "sentiment_hits": float(_sentiment_hits(text, str(row["language"]))),
        "language_en": 1.0 if str(row["language"]) == "en" else 0.0,
        "language_ar": 1.0 if str(row["language"]) == "ar" else 0.0,
    }
    base.update(_pair_similarity_features(row))

    analysis = {
        "id": str(row["id"]),
        "task": task,
        "label": None if "label" not in row or pd.isna(row.get("label")) else int(row["label"]),
        "language": str(row["language"]),
        "feature_summary": dict(base),
        "teachers": {},
    }

    feature_values = list(base.values())
    for expert in EXPERT_ORDER:
        record = teacher_outputs[expert][str(row["id"])]
        logits = np.asarray(record["logits"], dtype=np.float64)
        teacher_block = _teacher_feature_block(logits)
        analysis["teachers"][expert] = {
            "prediction": int(teacher_block["prediction"]),
            "confidence": teacher_block["confidence"],
            "entropy": teacher_block["entropy"],
            "probs": [teacher_block["prob_0"], teacher_block["prob_1"]],
            "logits": [teacher_block["logit_0"], teacher_block["logit_1"]],
        }
        feature_values.extend(
            [
                teacher_block["logit_0"],
                teacher_block["logit_1"],
                teacher_block["prob_0"],
                teacher_block["prob_1"],
                teacher_block["confidence"],
                teacher_block["entropy"],
                teacher_block["margin"],
                teacher_block["prediction"],
            ]
        )

    return {
        "id": str(row["id"]),
        "task": task,
        "label": None if "label" not in row or pd.isna(row.get("label")) else int(row["label"]),
        "features": np.asarray(feature_values, dtype=np.float32),
        "analysis": analysis,
    }


def pseudo_targets_from_teacher_behavior(
    label: int | None,
    analysis_teachers: dict[str, dict[str, Any]],
    mode: str,
    temperature: float = 1.0,
) -> np.ndarray | None:
    if label is None:
        return None
    scores = []
    for expert in EXPERT_ORDER:
        probs = np.asarray(analysis_teachers[expert]["probs"], dtype=np.float64)
        pred = int(analysis_teachers[expert]["prediction"])
        confidence = float(analysis_teachers[expert]["confidence"])
        if mode == "gold_probability":
            score = float(probs[label])
        elif mode == "correctness_confidence":
            score = (0.5 + 0.5 * confidence) if pred == label else max(0.05, 0.15 * (1.0 - confidence))
        else:
            raise ValueError(f"Unsupported pseudo-target mode: {mode}")
        scores.append(score)
    raw = np.asarray(scores, dtype=np.float64) / max(temperature, 1e-6)
    raw = np.clip(raw, 1e-8, None)
    return raw / raw.sum()


def build_router_batch(
    frame: pd.DataFrame,
    teacher_outputs: dict[str, dict[str, dict[str, Any]]],
    pseudo_target_mode: str | None = None,
) -> RouterBatch:
    records = [build_feature_record(row, teacher_outputs) for _, row in frame.iterrows()]
    features = np.stack([record["features"] for record in records], axis=0) if records else np.empty((0, 0), dtype=np.float32)
    labels = None
    if records and records[0]["label"] is not None:
        labels = np.asarray([int(record["label"]) for record in records], dtype=np.int64)
    pseudo_targets = None
    if pseudo_target_mode and labels is not None:
        pseudo_targets = np.stack(
            [
                pseudo_targets_from_teacher_behavior(record["label"], record["analysis"]["teachers"], pseudo_target_mode)
                for record in records
            ],
            axis=0,
        ).astype(np.float32)
    return RouterBatch(
        ids=[record["id"] for record in records],
        tasks=[record["task"] for record in records],
        labels=labels,
        features=features,
        pseudo_targets=pseudo_targets,
        analysis_records=[record["analysis"] for record in records],
    )


def ensemble_probabilities(router_weights: np.ndarray, analysis_teachers: dict[str, dict[str, Any]], mode: str) -> np.ndarray:
    teacher_probs = np.stack([np.asarray(analysis_teachers[expert]["probs"], dtype=np.float64) for expert in EXPERT_ORDER], axis=0)
    if mode == "uniform":
        return teacher_probs.mean(axis=0)
    if mode == "hard":
        hard_idx = int(np.argmax(router_weights))
        return teacher_probs[hard_idx]
    if mode == "soft":
        weights = np.asarray(router_weights, dtype=np.float64)
        return (teacher_probs * weights[:, None]).sum(axis=0)
    raise ValueError(f"Unsupported comparison mode: {mode}")


def router_loss(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def summarize_router_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    labeled = [record for record in records if record.get("label") is not None]
    if not labeled:
        return {}

    summary: dict[str, Any] = {}
    tasks = sorted(set(record["task"] for record in labeled))
    for task in tasks:
        task_records = [record for record in labeled if record["task"] == task]
        task_metrics = {}
        for mode in ("soft", "hard", "uniform"):
            labels = np.asarray([record["label"] for record in task_records], dtype=np.int64)
            preds = np.asarray([record["ensemble"][mode]["prediction"] for record in task_records], dtype=np.int64)
            if task == "task_a":
                positive = labels == 1
                predicted_positive = preds == 1
                true_positive = int(np.logical_and(positive, predicted_positive).sum())
                predicted_count = int(predicted_positive.sum())
                positive_count = int(positive.sum())
                precision = true_positive / predicted_count if predicted_count else 0.0
                recall = true_positive / positive_count if positive_count else 0.0
                denom = precision + recall
                f1 = 0.0 if denom == 0.0 else (2 * precision * recall) / denom
                task_metrics[mode] = {
                    "sarcastic_precision": precision,
                    "sarcastic_recall": recall,
                    "sarcastic_f1": f1,
                }
            else:
                task_metrics[mode] = {"accuracy": float((labels == preds).mean())}
        summary[task] = task_metrics
    return summary
