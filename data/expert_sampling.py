from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]",
    flags=re.UNICODE,
)
WORD_PATTERN = re.compile(r"\w+", flags=re.UNICODE)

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
    "incredible",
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
SARCASM_MARKERS = {
    "yeah right",
    "sure",
    "totally",
    "obviously",
    "of course",
    "as if",
    "love that for me",
    "great job",
    "wow",
    "lol",
    "lmao",
    "haha",
    "هههه",
    "أكيد",
    "اكيد",
    "طبعا",
    "يا سلام",
    "برافو",
}


@dataclass
class ExpertSamplingResult:
    frame: pd.DataFrame
    weights: np.ndarray
    stats: dict[str, Any]


def _normalize_text(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    return " ".join(str(text).strip().split())


def _safe_source(value: object) -> str:
    normalized = _normalize_text(value)
    return normalized if normalized else "unknown"


def _word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def _punctuation_count(text: str) -> int:
    return sum(1 for ch in text if not ch.isalnum() and not ch.isspace())


def _emoji_count(text: str) -> int:
    return len(EMOJI_PATTERN.findall(text))


def _uppercase_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if ch.isupper()) / len(letters)


def _contains_marker(text: str) -> int:
    lowered = text.lower()
    return int(any(marker in lowered for marker in SARCASM_MARKERS))


def _sentiment_hits(text: str, language: str) -> int:
    tokens = set(WORD_PATTERN.findall(text.lower()))
    lexicon = EN_SENTIMENT_WORDS if language == "en" else AR_SENTIMENT_WORDS
    return sum(1 for token in lexicon if token in tokens)


def _load_baseline_confidence(path: str | Path | None) -> dict[str, float]:
    if not path:
        return {}

    baseline_path = Path(path)
    if not baseline_path.exists():
        return {}

    scores: dict[str, float] = {}
    with open(baseline_path, "r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            example_id = str(record["id"])

            if "confidence" in record:
                scores[example_id] = float(record["confidence"])
            elif "probability" in record:
                scores[example_id] = float(record["probability"])
            elif "logits" in record:
                logits = np.asarray(record["logits"], dtype=np.float64)
                shifted = logits - logits.max()
                probs = np.exp(shifted) / np.exp(shifted).sum()
                pred_idx = int(record.get("prediction", int(np.argmax(logits))))
                scores[example_id] = float(probs[pred_idx])

    return scores


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(weights.astype(np.float64), a_min=1e-6, a_max=None)
    mean_value = clipped.mean()
    if mean_value <= 0:
        return np.ones_like(clipped, dtype=np.float64)
    return clipped / mean_value


def _weighted_label_stats(labels: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    stats: dict[str, float] = {}
    for label in sorted(set(labels.tolist())):
        stats[str(int(label))] = float(weights[labels == label].sum())
    return stats


def _raw_label_stats(labels: np.ndarray) -> dict[str, int]:
    counts = Counter(int(x) for x in labels.tolist())
    return {str(k): int(v) for k, v in sorted(counts.items())}


def _task_a_feature_frame(frame: pd.DataFrame, baseline_confidence: dict[str, float]) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples(index=False):
        text = _normalize_text(getattr(row, "text", ""))
        language = str(getattr(row, "language", "unknown"))
        words = _word_count(text)
        punct = _punctuation_count(text)
        emojis = _emoji_count(text)
        sentiment = _sentiment_hits(text, language)
        marker = _contains_marker(text)
        confidence = baseline_confidence.get(str(getattr(row, "id")))

        rows.append(
            {
                "id": str(getattr(row, "id")),
                "label": int(getattr(row, "label")),
                "language": language,
                "word_count": words,
                "punctuation_count": punct,
                "emoji_count": emojis,
                "sentiment_hits": sentiment,
                "marker_hit": marker,
                "uppercase_ratio": _uppercase_ratio(text),
                "short_text": int(words <= 10),
                "dry_text": int(words <= 8 and punct <= 1 and emojis == 0),
                "baseline_confidence": None if confidence is None else float(confidence),
                "baseline_uncertainty": None if confidence is None else float(1.0 - abs(confidence - 0.5) * 2.0),
            }
        )

    return pd.DataFrame(rows)


def _task_a_specialization_weights(
    frame: pd.DataFrame,
    expert_type: str,
    strength: float,
    baseline_confidence_path: str | Path | None,
) -> ExpertSamplingResult:
    baseline_confidence = _load_baseline_confidence(baseline_confidence_path)
    features = _task_a_feature_frame(frame, baseline_confidence)
    base = np.ones(len(frame), dtype=np.float64)

    cue_signal = (
        0.8 * np.minimum(features["sentiment_hits"].to_numpy(), 3)
        + 0.5 * np.minimum(features["punctuation_count"].to_numpy(), 6)
        + 1.1 * features["marker_hit"].to_numpy()
        + 0.8 * np.minimum(features["emoji_count"].to_numpy(), 4)
        + 0.5 * (features["uppercase_ratio"].to_numpy() > 0.25).astype(np.float64)
    )

    subtle_signal = (
        1.0 * features["dry_text"].to_numpy()
        + 0.8 * features["short_text"].to_numpy()
        + 0.6 * (features["punctuation_count"].to_numpy() <= 1).astype(np.float64)
        + 0.5 * (features["marker_hit"].to_numpy() == 0).astype(np.float64)
        + 0.5 * (features["sentiment_hits"].to_numpy() == 0).astype(np.float64)
    )

    if "baseline_uncertainty" in features and features["baseline_uncertainty"].notna().any():
        subtle_signal = subtle_signal + np.nan_to_num(features["baseline_uncertainty"].to_numpy(), nan=0.0) * 1.2

    if expert_type == "cue":
        weights = base + (strength * cue_signal)
    elif expert_type == "subtle":
        weights = base + (strength * subtle_signal)
    else:
        weights = base

    weights = _normalize_weights(weights)
    labels = features["label"].to_numpy()

    stats = {
        "task": "task_a",
        "expert_type": expert_type,
        "specialization_enabled": True,
        "specialization_strength": float(strength),
        "num_rows": int(len(frame)),
        "baseline_confidence_available": int(sum(item is not None for item in features["baseline_confidence"].tolist())),
        "raw_label_distribution": _raw_label_stats(labels),
        "weighted_label_mass": _weighted_label_stats(labels, weights),
        "feature_means": {
            "word_count": float(features["word_count"].mean()),
            "punctuation_count": float(features["punctuation_count"].mean()),
            "emoji_count": float(features["emoji_count"].mean()),
            "sentiment_hits": float(features["sentiment_hits"].mean()),
            "marker_hit_rate": float(features["marker_hit"].mean()),
            "dry_text_rate": float(features["dry_text"].mean()),
            "uppercase_ratio": float(features["uppercase_ratio"].mean()),
        },
        "weight_summary": {
            "min": float(weights.min()),
            "max": float(weights.max()),
            "mean": float(weights.mean()),
            "weighted_positive_mass": float(weights[labels == 1].sum()) if np.any(labels == 1) else 0.0,
            "weighted_negative_mass": float(weights[labels == 0].sum()) if np.any(labels == 0) else 0.0,
        },
        "top_weight_examples": features.assign(weight=weights)
        .sort_values("weight", ascending=False)
        .head(10)[
            [
                "id",
                "label",
                "language",
                "word_count",
                "punctuation_count",
                "emoji_count",
                "sentiment_hits",
                "marker_hit",
                "dry_text",
                "baseline_confidence",
                "weight",
            ]
        ]
        .to_dict(orient="records"),
    }

    return ExpertSamplingResult(
        frame=frame.reset_index(drop=True),
        weights=weights,
        stats=stats,
    )


def _length_bucket(text: str) -> int:
    return max(1, min(6, _word_count(text) // 4 + 1))


def _ensure_task_c_columns(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"id", "text_left", "text_right", "label", "language"}
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Task C frame is missing required columns: {missing}")

    working = frame.copy()
    if "source" not in working.columns:
        working["source"] = "unknown"
    return working


def _build_hard_negative_pairs(frame: pd.DataFrame, seed: int, max_pairs: int) -> pd.DataFrame:
    rng = random.Random(seed)
    frame = _ensure_task_c_columns(frame)

    # Assumption used consistently here:
    # label=0 => left item is the preferred/sarcastic side
    # label=1 => right item is the preferred/sarcastic side
    if frame.empty:
        return frame.iloc[0:0].copy()

    candidates = []
    grouped_right: dict[tuple[str, int], list[tuple[str, str]]] = {}

    for row in frame.itertuples(index=False):
        right_text = _normalize_text(row.text_right)
        grouped_right.setdefault((str(row.language), _length_bucket(right_text)), []).append((str(row.id), right_text))

    for row in frame.itertuples(index=False):
        left_text = _normalize_text(row.text_left)
        right_text = _normalize_text(row.text_right)
        language = str(row.language)
        row_id = str(row.id)
        label = int(row.label)

        anchor_text = left_text if label == 0 else right_text
        target_bucket = _length_bucket(anchor_text)

        pool = grouped_right.get((language, target_bucket), [])
        pool = [
            (candidate_id, candidate_right)
            for candidate_id, candidate_right in pool
            if candidate_id != row_id and candidate_right != right_text
        ]
        if not pool:
            continue

        chosen_id, chosen_right = rng.choice(pool)

        if label == 0:
            new_left, new_right, new_label = anchor_text, chosen_right, 0
        else:
            new_left, new_right, new_label = chosen_right, anchor_text, 1

        candidates.append(
            {
                "id": f"{row_id}__hardneg__{chosen_id}",
                "text_left": new_left,
                "text_right": new_right,
                "label": new_label,
                "language": language,
                "source": f"{_safe_source(getattr(row, 'source', 'unknown'))}|hard_negative",
                "augmentation_type": "hard_negative",
            }
        )

        if len(candidates) >= max_pairs:
            break

    if not candidates:
        return frame.iloc[0:0].copy()

    return pd.DataFrame(candidates)


def _build_swapped_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    frame = _ensure_task_c_columns(frame)
    swapped = frame.copy()

    swapped["id"] = swapped["id"].astype(str) + "__swapped"
    left_values = swapped["text_left"].copy()
    swapped["text_left"] = swapped["text_right"]
    swapped["text_right"] = left_values
    swapped["label"] = 1 - swapped["label"].astype(int)
    swapped["source"] = swapped["source"].map(_safe_source) + "|swapped"
    swapped["augmentation_type"] = "swapped"
    return swapped


def _task_c_specialization_frame(
    frame: pd.DataFrame,
    expert_type: str,
    enable_swapped_pairs: bool,
    enable_hard_negatives: bool,
    hard_negative_ratio: float,
    seed: int,
) -> ExpertSamplingResult:
    working = _ensure_task_c_columns(frame).copy().reset_index(drop=True)
    working["augmentation_type"] = "original"

    augmentations = []
    if expert_type == "pair":
        if enable_swapped_pairs:
            augmentations.append(_build_swapped_pairs(working))

        if enable_hard_negatives:
            max_pairs = max(1, int(len(working) * hard_negative_ratio))
            hard_negatives = _build_hard_negative_pairs(working, seed=seed, max_pairs=max_pairs)
            if not hard_negatives.empty:
                augmentations.append(hard_negatives)

    if augmentations:
        working = pd.concat([working, *augmentations], ignore_index=True)

    weights = np.ones(len(working), dtype=np.float64)
    if expert_type == "pair":
        weights = weights + np.where(working["augmentation_type"].eq("swapped"), 0.35, 0.0)
        weights = weights + np.where(working["augmentation_type"].eq("hard_negative"), 0.65, 0.0)

    weights = _normalize_weights(weights)
    labels = working["label"].astype(int).to_numpy()

    stats = {
        "task": "task_c",
        "expert_type": expert_type,
        "specialization_enabled": True,
        "num_original_rows": int(len(frame)),
        "num_training_rows_after_augmentation": int(len(working)),
        "augmentation_counts": dict(sorted(Counter(working["augmentation_type"].tolist()).items())),
        "raw_label_distribution": _raw_label_stats(labels),
        "weighted_label_mass": _weighted_label_stats(labels, weights),
        "weight_summary": {
            "min": float(weights.min()),
            "max": float(weights.max()),
            "mean": float(weights.mean()),
        },
        "task_c_label_semantics": {
            "0": "left side preferred / sarcastic side on left",
            "1": "right side preferred / sarcastic side on right",
        },
    }

    return ExpertSamplingResult(
        frame=working.reset_index(drop=True),
        weights=weights,
        stats=stats,
    )


def specialize_training_frame(
    *,
    frame: pd.DataFrame,
    task: str,
    expert_type: str,
    specialization_enabled: bool,
    specialization_strength: float,
    baseline_confidence_path: str | Path | None = None,
    enable_swapped_pairs: bool = True,
    enable_hard_negatives: bool = True,
    hard_negative_ratio: float = 0.5,
    seed: int = 13,
) -> ExpertSamplingResult:
    if not specialization_enabled:
        weights = np.ones(len(frame), dtype=np.float64)
        return ExpertSamplingResult(
            frame=frame.reset_index(drop=True),
            weights=weights,
            stats={
                "task": task,
                "expert_type": expert_type,
                "specialization_enabled": False,
                "num_rows": int(len(frame)),
                "raw_label_distribution": (
                    _raw_label_stats(frame["label"].astype(int).to_numpy())
                    if "label" in frame.columns
                    else {}
                ),
                "weight_summary": {"min": 1.0, "max": 1.0, "mean": 1.0},
            },
        )

    if task == "task_a":
        return _task_a_specialization_weights(
            frame=frame,
            expert_type=expert_type,
            strength=specialization_strength,
            baseline_confidence_path=baseline_confidence_path,
        )

    if task == "task_c":
        return _task_c_specialization_frame(
            frame=frame,
            expert_type=expert_type,
            enable_swapped_pairs=enable_swapped_pairs,
            enable_hard_negatives=enable_hard_negatives,
            hard_negative_ratio=hard_negative_ratio,
            seed=seed,
        )

    raise ValueError(f"Unsupported task for specialization: {task}")


def save_expert_stats(stats: dict[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _json_default(x: Any):
        if isinstance(x, Counter):
            return dict(x)
        raise TypeError(f"Object of type {type(x).__name__} is not JSON serializable")

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2, default=_json_default)