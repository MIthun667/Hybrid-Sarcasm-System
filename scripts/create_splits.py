from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "splits"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.unified_sarcasm_loader import load_task_a_train, load_task_c_train


@dataclass(frozen=True)
class SplitArtifact:
    name: str
    task: str
    language: str
    train_frame: pd.DataFrame
    dev_frame: pd.DataFrame


class DisjointSet:
    def __init__(self, items: list[int]) -> None:
        self.parent = {item: item for item in items}
        self.rank = {item: 0 for item in items}

    def find(self, item: int) -> int:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def _normalize_text(text: str) -> str:
    return " ".join(str(text).strip().split()).lower()


def _loose_text_key(text: str) -> str:
    normalized = _normalize_text(text)
    table = str.maketrans("", "", string.punctuation)
    ascii_stripped = normalized.translate(table)
    return re.sub(r"\W+", "", ascii_stripped, flags=re.UNICODE)


def _pair_key(left: str, right: str) -> tuple[str, str]:
    return (_normalize_text(left), _normalize_text(right))


def _unordered_pair_key(left: str, right: str) -> tuple[str, str]:
    left_key = _loose_text_key(left)
    right_key = _loose_text_key(right)
    return tuple(sorted((left_key, right_key)))


def _union_shared_keys(row_ids: list[int], key_to_rows: dict[str | tuple[str, str], list[int]], dsu: DisjointSet) -> None:
    for rows in key_to_rows.values():
        if len(rows) < 2:
            continue
        anchor = rows[0]
        for row_id in rows[1:]:
            dsu.union(anchor, row_id)


def _build_task_a_groups(frame: pd.DataFrame) -> dict[int, list[int]]:
    row_ids = list(frame.index)
    dsu = DisjointSet(row_ids)
    exact_texts: dict[str, list[int]] = defaultdict(list)
    loose_texts: dict[str, list[int]] = defaultdict(list)

    for row_id, row in frame.iterrows():
        row_text = row["text"]
        exact_texts[_normalize_text(row_text)].append(row_id)
        loose_texts[_loose_text_key(row_text)].append(row_id)

        rephrase = row.get("rephrase")
        if isinstance(rephrase, str) and rephrase.strip():
            rephrase_exact = _normalize_text(rephrase)
            rephrase_loose = _loose_text_key(rephrase)
            exact_texts[rephrase_exact].append(row_id)
            loose_texts[rephrase_loose].append(row_id)

    _union_shared_keys(row_ids, exact_texts, dsu)
    _union_shared_keys(row_ids, loose_texts, dsu)

    groups: dict[int, list[int]] = defaultdict(list)
    for row_id in row_ids:
        groups[dsu.find(row_id)].append(row_id)
    return groups


def _build_task_c_groups(frame: pd.DataFrame) -> dict[int, list[int]]:
    row_ids = list(frame.index)
    dsu = DisjointSet(row_ids)
    exact_texts: dict[str, list[int]] = defaultdict(list)
    loose_texts: dict[str, list[int]] = defaultdict(list)
    ordered_pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
    unordered_pairs: dict[tuple[str, str], list[int]] = defaultdict(list)

    for row_id, row in frame.iterrows():
        left = row["text_left"]
        right = row["text_right"]
        exact_texts[_normalize_text(left)].append(row_id)
        exact_texts[_normalize_text(right)].append(row_id)
        loose_texts[_loose_text_key(left)].append(row_id)
        loose_texts[_loose_text_key(right)].append(row_id)
        ordered_pairs[_pair_key(left, right)].append(row_id)
        unordered_pairs[_unordered_pair_key(left, right)].append(row_id)

    _union_shared_keys(row_ids, exact_texts, dsu)
    _union_shared_keys(row_ids, loose_texts, dsu)
    _union_shared_keys(row_ids, ordered_pairs, dsu)
    _union_shared_keys(row_ids, unordered_pairs, dsu)

    groups: dict[int, list[int]] = defaultdict(list)
    for row_id in row_ids:
        groups[dsu.find(row_id)].append(row_id)
    return groups


def _group_stats(frame: pd.DataFrame, groups: dict[int, list[int]]) -> list[dict[str, object]]:
    stats: list[dict[str, object]] = []
    for group_id, row_ids in groups.items():
        labels = Counter(int(frame.loc[row_ids, "label"].iloc[i]) for i in range(len(row_ids)))
        stats.append(
            {
                "group_id": group_id,
                "row_ids": row_ids,
                "size": len(row_ids),
                "labels": labels,
            }
        )
    return stats


def _score_assignment(
    *,
    dev_rows_after: int,
    dev_label_counts_after: Counter[int],
    target_dev_rows: int,
    target_dev_label_counts: Counter[int],
) -> float:
    row_penalty = abs(dev_rows_after - target_dev_rows)
    label_penalty = sum(abs(dev_label_counts_after[label] - target_dev_label_counts[label]) for label in target_dev_label_counts)
    overshoot_penalty = max(0, dev_rows_after - target_dev_rows)
    return (row_penalty * 3.0) + (label_penalty * 2.0) + (overshoot_penalty * 4.0)


def _stratified_group_split(frame: pd.DataFrame, groups: dict[int, list[int]], seed: int, dev_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < dev_ratio < 1:
        raise ValueError("dev_ratio must be between 0 and 1")

    rng = random.Random(seed)
    group_stats = _group_stats(frame, groups)
    rng.shuffle(group_stats)
    group_stats.sort(key=lambda item: (-int(item["size"]), -max(item["labels"].values())))

    total_rows = len(frame)
    total_label_counts = Counter(int(label) for label in frame["label"].tolist())
    target_dev_rows = max(1, round(total_rows * dev_ratio))
    target_dev_label_counts = Counter(
        {
            label: max(0, round(count * dev_ratio))
            for label, count in total_label_counts.items()
        }
    )

    dev_group_ids: set[int] = set()
    dev_rows = 0
    dev_label_counts: Counter[int] = Counter()

    for idx, group in enumerate(group_stats):
        group_id = int(group["group_id"])
        labels = Counter(group["labels"])
        size = int(group["size"])
        remaining = len(group_stats) - idx - 1

        dev_score = _score_assignment(
            dev_rows_after=dev_rows + size,
            dev_label_counts_after=dev_label_counts + labels,
            target_dev_rows=target_dev_rows,
            target_dev_label_counts=target_dev_label_counts,
        )
        train_score = _score_assignment(
            dev_rows_after=dev_rows,
            dev_label_counts_after=dev_label_counts,
            target_dev_rows=target_dev_rows,
            target_dev_label_counts=target_dev_label_counts,
        )

        must_place_in_dev = dev_rows == 0 and remaining == 0
        would_empty_train = (total_rows - (dev_rows + size)) <= 0

        if must_place_in_dev:
            choose_dev = True
        elif would_empty_train:
            choose_dev = False
        else:
            choose_dev = dev_score <= train_score

        if choose_dev:
            dev_group_ids.add(group_id)
            dev_rows += size
            dev_label_counts.update(labels)

    if not dev_group_ids:
        smallest = min(group_stats, key=lambda item: int(item["size"]))
        dev_group_ids.add(int(smallest["group_id"]))

    dev_row_ids = sorted(row_id for group_id in dev_group_ids for row_id in groups[group_id])
    train_row_ids = sorted(row_id for row_id in frame.index if row_id not in set(dev_row_ids))
    if not train_row_ids:
        raise ValueError("Split failed: train split is empty.")

    train_frame = frame.loc[train_row_ids].reset_index(drop=True)
    dev_frame = frame.loc[dev_row_ids].reset_index(drop=True)
    return train_frame, dev_frame


def _print_split_stats(name: str, train_frame: pd.DataFrame, dev_frame: pd.DataFrame) -> None:
    for split_name, frame in (("train", train_frame), ("dev", dev_frame)):
        print(
            json.dumps(
                {
                    "name": name,
                    "split": split_name,
                    "rows": int(len(frame)),
                    "labels": {str(k): int(v) for k, v in frame["label"].value_counts().sort_index().to_dict().items()},
                },
                ensure_ascii=False,
            )
        )


def _write_jsonl(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_json(path, orient="records", lines=True, force_ascii=False)


def create_split_artifacts(seed: int, dev_ratio: float) -> list[SplitArtifact]:
    task_a = load_task_a_train()
    task_c = load_task_c_train()

    artifacts: list[SplitArtifact] = []
    for task_name, frame, group_builder in (
        ("task_a", task_a, _build_task_a_groups),
        ("task_c", task_c, _build_task_c_groups),
    ):
        for language in ("en", "ar"):
            language_frame = frame.loc[frame["language"] == language].copy()
            language_frame = language_frame.reset_index(drop=True)
            groups = group_builder(language_frame)
            train_frame, dev_frame = _stratified_group_split(language_frame, groups, seed=seed, dev_ratio=dev_ratio)
            artifacts.append(
                SplitArtifact(
                    name=f"{task_name}_{language}",
                    task=task_name,
                    language=language,
                    train_frame=train_frame,
                    dev_frame=dev_frame,
                )
            )
    return artifacts


def save_splits(artifacts: list[SplitArtifact], output_dir: Path) -> None:
    for artifact in artifacts:
        train_path = output_dir / f"{artifact.name}_train.jsonl"
        dev_path = output_dir / f"{artifact.name}_dev.jsonl"
        _write_jsonl(artifact.train_frame, train_path)
        _write_jsonl(artifact.dev_frame, dev_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create reproducible train/dev splits for sarcasm tasks.")
    parser.add_argument("--seed", type=int, default=13, help="Random seed used for deterministic group ordering.")
    parser.add_argument("--dev-ratio", type=float, default=0.2, help="Fraction of rows assigned to the dev split.")
    parser.add_argument("--output-dir", type=Path, default=SPLITS_DIR, help="Directory where split JSONL files are written.")
    args = parser.parse_args()

    artifacts = create_split_artifacts(seed=args.seed, dev_ratio=args.dev_ratio)
    save_splits(artifacts, args.output_dir)

    print(json.dumps({"seed": args.seed, "dev_ratio": args.dev_ratio, "output_dir": str(args.output_dir)}, ensure_ascii=False))
    for artifact in artifacts:
        _print_split_stats(artifact.name, artifact.train_frame, artifact.dev_frame)


if __name__ == "__main__":
    main()
