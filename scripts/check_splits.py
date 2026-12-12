from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "splits"


def _read_jsonl(path: Path) -> pd.DataFrame:
    return pd.read_json(path, orient="records", lines=True)


def _normalize_text(text: object) -> str:
    return " ".join(str(text).strip().split()).lower()


def _text_set(frame: pd.DataFrame) -> set[str]:
    columns = [column for column in ("text", "text_left", "text_right") if column in frame.columns]
    values: set[str] = set()
    for column in columns:
        values.update(_normalize_text(value) for value in frame[column].dropna().tolist())
    return values


def _check_pair(prefix: str, output_dir: Path) -> dict[str, object]:
    train_path = output_dir / f"{prefix}_train.jsonl"
    dev_path = output_dir / f"{prefix}_dev.jsonl"
    train_frame = _read_jsonl(train_path)
    dev_frame = _read_jsonl(dev_path)

    id_overlap = set(train_frame["id"].astype(str)).intersection(set(dev_frame["id"].astype(str)))
    text_overlap = _text_set(train_frame).intersection(_text_set(dev_frame))

    result = {
        "name": prefix,
        "train_rows": int(len(train_frame)),
        "dev_rows": int(len(dev_frame)),
        "id_overlap_count": int(len(id_overlap)),
        "text_overlap_count": int(len(text_overlap)),
    }

    if id_overlap or text_overlap:
        details = []
        if id_overlap:
            details.append(f"id overlap examples: {sorted(list(id_overlap))[:5]}")
        if text_overlap:
            details.append(f"text overlap examples: {sorted(list(text_overlap))[:3]}")
        raise SystemExit(json.dumps({**result, "error": "; ".join(details)}, ensure_ascii=False))

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify there is no overlap by id or text between train and dev splits.")
    parser.add_argument("--output-dir", type=Path, default=SPLITS_DIR, help="Directory containing split JSONL files.")
    args = parser.parse_args()

    prefixes = [
        "task_a_en",
        "task_a_ar",
        "task_c_en",
        "task_c_ar",
    ]
    for prefix in prefixes:
        print(json.dumps(_check_pair(prefix, args.output_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
