from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_ROOT / "train"
TEST_DIR = PROJECT_ROOT / "test"
THIRD_PARTY_DIR = PROJECT_ROOT / "third-party annotations"
EXTERNAL_DIR = PROJECT_ROOT / "external"
PROCESSED_DIR = PROJECT_ROOT / "processed"


@dataclass(frozen=True)
class DatasetArtifact:
    name: str
    task: str
    split: str
    language: str
    frame: pd.DataFrame


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _normalize_text(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _normalize_label(value: object) -> int:
    if pd.isna(value):
        raise ValueError("Label is missing.")
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in {"0", "0.0", "false"}:
        return 0
    if text in {"1", "1.0", "true"}:
        return 1
    raise ValueError(f"Unsupported label value: {value!r}")


def _validate_task_a(
    frame: pd.DataFrame,
    *,
    source: str,
    drop_missing_text: bool,
    dedupe_safe: bool,
) -> pd.DataFrame:
    frame = frame.copy()
    for col in ("id", "text", "language", "source"):
        if col not in frame.columns:
            raise ValueError(f"{source}: missing required column {col!r}")

    frame["id"] = frame["id"].astype(str).str.strip()
    frame["text"] = frame["text"].map(_normalize_text)
    frame["language"] = frame["language"].astype(str).str.strip().str.lower()
    frame["source"] = frame["source"].astype(str).str.strip()
    frame["rephrase"] = frame.get("rephrase", pd.Series([None] * len(frame))).map(_normalize_text)
    frame["label"] = frame["label"].map(_normalize_label)

    if drop_missing_text:
        frame = frame.loc[frame["text"].notna()].copy()
    elif frame["text"].isna().any():
        raise ValueError(f"{source}: official split contains missing text.")

    frame = frame.loc[frame["language"].isin({"en", "ar"})].copy()
    if frame["id"].eq("").any():
        raise ValueError(f"{source}: found empty ids after normalization.")

    ordered = ["id", "text", "label", "language", "source", "rephrase"]
    frame = frame[ordered]

    if dedupe_safe:
        frame = frame.drop_duplicates(subset=ordered, keep="first").reset_index(drop=True)
    else:
        frame = frame.reset_index(drop=True)

    return frame


def _validate_task_c(
    frame: pd.DataFrame,
    *,
    source: str,
    drop_missing_text: bool,
    dedupe_safe: bool,
) -> pd.DataFrame:
    frame = frame.copy()
    for col in ("id", "text_left", "text_right", "language", "source"):
        if col not in frame.columns:
            raise ValueError(f"{source}: missing required column {col!r}")

    frame["id"] = frame["id"].astype(str).str.strip()
    frame["text_left"] = frame["text_left"].map(_normalize_text)
    frame["text_right"] = frame["text_right"].map(_normalize_text)
    frame["language"] = frame["language"].astype(str).str.strip().str.lower()
    frame["source"] = frame["source"].astype(str).str.strip()
    frame["label"] = frame["label"].map(_normalize_label)

    if drop_missing_text:
        frame = frame.loc[frame["text_left"].notna() & frame["text_right"].notna()].copy()
    elif frame["text_left"].isna().any() or frame["text_right"].isna().any():
        raise ValueError(f"{source}: official split contains missing pair text.")

    frame = frame.loc[frame["language"].isin({"en", "ar"})].copy()
    if frame["id"].eq("").any():
        raise ValueError(f"{source}: found empty ids after normalization.")

    ordered = ["id", "text_left", "text_right", "label", "language", "source"]
    frame = frame[ordered]

    if dedupe_safe:
        frame = frame.drop_duplicates(subset=ordered, keep="first").reset_index(drop=True)
    else:
        frame = frame.reset_index(drop=True)

    return frame


def _official_task_a_train_en() -> pd.DataFrame:
    raw = _read_csv(TRAIN_DIR / "train.En.csv")
    frame = pd.DataFrame(
        {
            "id": raw["Unnamed: 0"].map(lambda x: f"official_train_en_{int(x)}"),
            "text": raw["tweet"],
            "label": raw["sarcastic"],
            "language": "en",
            "source": "official_train_en",
            "rephrase": raw["rephrase"],
        }
    )
    return _validate_task_a(
        frame,
        source="official_train_en",
        drop_missing_text=True,
        dedupe_safe=True,
    )


def _official_task_a_train_ar() -> pd.DataFrame:
    raw = _read_csv(TRAIN_DIR / "train.Ar.csv")
    frame = pd.DataFrame(
        {
            "id": raw["id"].map(lambda x: f"official_train_ar_{int(x)}"),
            "text": raw["text"],
            "label": raw["sarcastic"],
            "language": "ar",
            "source": "official_train_ar",
            "rephrase": raw["rephrase"],
        }
    )
    return _validate_task_a(
        frame,
        source="official_train_ar",
        drop_missing_text=True,
        dedupe_safe=True,
    )


def load_task_a_train() -> pd.DataFrame:
    return pd.concat([_official_task_a_train_en(), _official_task_a_train_ar()], ignore_index=True)


def load_task_a_test(language: str) -> pd.DataFrame:
    language = language.strip().lower()
    if language not in {"en", "ar"}:
        raise ValueError("language must be 'en' or 'ar'")

    path = TEST_DIR / f"task_A_{language.capitalize()}_test.csv"
    raw = _read_csv(path)
    frame = pd.DataFrame(
        {
            "id": raw.index.map(lambda x: f"official_test_task_a_{language}_{int(x)}"),
            "text": raw["text"],
            "label": raw["sarcastic"],
            "language": language,
            "source": f"official_test_task_a_{language}",
            "rephrase": None,
        }
    )
    return _validate_task_a(
        frame,
        source=f"official_test_task_a_{language}",
        drop_missing_text=False,
        dedupe_safe=False,
    )


def _third_party_task_a_annotations(language: str) -> pd.DataFrame:
    language = language.strip().lower()
    if language == "en":
        raw = _read_csv(THIRD_PARTY_DIR / "english_task_a.csv")
    elif language == "ar":
        raw = _read_csv(THIRD_PARTY_DIR / "arabic_task_a.csv")
    else:
        raise ValueError("language must be 'en' or 'ar'")

    # The README says these files contain both the original task label and the
    # aggregated human annotation. We map `label` to the official reference
    # column (`sarcasm_ref`) so the normalized record stays SemEval-style.
    # `human_aggregated` is intentionally not folded into the standard schema.
    frame = pd.DataFrame(
        {
            "id": raw.index.map(lambda x: f"third_party_task_a_{language}_{int(x)}"),
            "text": raw["text"],
            "label": raw["sarcasm_ref"],
            "language": language,
            "source": f"third_party_task_a_{language}_official_ref",
            "rephrase": None,
        }
    )
    return _validate_task_a(
        frame,
        source=f"third_party_task_a_{language}",
        drop_missing_text=True,
        dedupe_safe=True,
    )


def _official_task_c_test(language: str) -> pd.DataFrame:
    language = language.strip().lower()
    if language not in {"en", "ar"}:
        raise ValueError("language must be 'en' or 'ar'")
    path = TEST_DIR / f"task_C_{language.capitalize()}_test.csv"
    raw = _read_csv(path)
    frame = pd.DataFrame(
        {
            "id": raw.index.map(lambda x: f"official_test_task_c_{language}_{int(x)}"),
            "text_left": raw["text_0"],
            "text_right": raw["text_1"],
            "label": raw["sarcastic_id"],
            "language": language,
            "source": f"official_test_task_c_{language}",
        }
    )
    return _validate_task_c(
        frame,
        source=f"official_test_task_c_{language}",
        drop_missing_text=False,
        dedupe_safe=False,
    )


def load_task_c_test(language: str) -> pd.DataFrame:
    return _official_task_c_test(language)


def _third_party_task_c_annotations(language: str) -> pd.DataFrame:
    language = language.strip().lower()
    if language == "en":
        raw = _read_csv(THIRD_PARTY_DIR / "english_task_c.csv")
        ids = raw.index
    elif language == "ar":
        raw = _read_csv(THIRD_PARTY_DIR / "arabic_task_c.csv")
        ids = raw["id"]
    else:
        raise ValueError("language must be 'en' or 'ar'")

    # The pair ordering is explicit in the files via `text_0` and `text_1`.
    # As with task A, the README distinguishes official references from
    # aggregated human labels. We preserve SemEval semantics by using
    # `sarcastic_id_ref` for the normalized label.
    frame = pd.DataFrame(
        {
            "id": ids.map(lambda x: f"third_party_task_c_{language}_{int(x)}"),
            "text_left": raw["text_0"],
            "text_right": raw["text_1"],
            "label": raw["sarcastic_id_ref"],
            "language": language,
            "source": f"third_party_task_c_{language}_official_ref",
        }
    )
    return _validate_task_c(
        frame,
        source=f"third_party_task_c_{language}",
        drop_missing_text=True,
        dedupe_safe=True,
    )


def load_task_c_train() -> pd.DataFrame:
    # There is no separate official Task C train CSV in this workspace. The
    # third-party annotation files cover the official Task C examples and expose
    # the original reference labels, so we surface them as the available train-
    # like normalized Task C corpus while keeping their source explicit.
    return pd.concat(
        [
            _third_party_task_c_annotations("en"),
            _third_party_task_c_annotations("ar"),
        ],
        ignore_index=True,
    )


def _external_task_a_en() -> pd.DataFrame:
    raw = _read_csv(EXTERNAL_DIR / "train-balanced-sarcasm.csv")
    frame = pd.DataFrame(
        {
            "id": raw.index.map(lambda x: f"external_en_reddit_{int(x)}"),
            "text": raw["comment"],
            "label": raw["label"],
            "language": "en",
            "source": "external_en_reddit",
            "rephrase": None,
        }
    )
    return _validate_task_a(
        frame,
        source="external_en_reddit",
        drop_missing_text=True,
        dedupe_safe=True,
    )


def _external_task_a_ar(split: str) -> pd.DataFrame:
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    raw = _read_csv(EXTERNAL_DIR / f"ArSarcasm_{split}.csv")
    frame = pd.DataFrame(
        {
            "id": raw.index.map(lambda x: f"external_ar_{split}_{int(x)}"),
            "text": raw["tweet"],
            "label": raw["sarcasm"],
            "language": "ar",
            "source": f"external_ar_{split}",
            "rephrase": None,
        }
    )
    return _validate_task_a(
        frame,
        source=f"external_ar_{split}",
        drop_missing_text=True,
        dedupe_safe=True,
    )


def load_external_task_a() -> pd.DataFrame:
    return pd.concat(
        [
            _external_task_a_en(),
            _external_task_a_ar("train"),
            _external_task_a_ar("test"),
        ],
        ignore_index=True,
    )


def _dataset_artifacts() -> list[DatasetArtifact]:
    return [
        DatasetArtifact("task_a_train", "task_a", "train", "multilingual", load_task_a_train()),
        DatasetArtifact("task_a_test_en", "task_a", "test", "en", load_task_a_test("en")),
        DatasetArtifact("task_a_test_ar", "task_a", "test", "ar", load_task_a_test("ar")),
        DatasetArtifact(
            "task_a_third_party_en",
            "task_a",
            "third_party_annotations",
            "en",
            _third_party_task_a_annotations("en"),
        ),
        DatasetArtifact(
            "task_a_third_party_ar",
            "task_a",
            "third_party_annotations",
            "ar",
            _third_party_task_a_annotations("ar"),
        ),
        DatasetArtifact("task_c_train", "task_c", "train", "multilingual", load_task_c_train()),
        DatasetArtifact("task_c_test_en", "task_c", "test", "en", load_task_c_test("en")),
        DatasetArtifact("task_c_test_ar", "task_c", "test", "ar", load_task_c_test("ar")),
        DatasetArtifact(
            "external_task_a",
            "task_a",
            "external",
            "multilingual",
            load_external_task_a(),
        ),
    ]


def _label_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["label"].value_counts(dropna=False).sort_index().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def print_dataset_statistics(artifacts: Iterable[DatasetArtifact]) -> None:
    print("DATASET STATISTICS")
    for artifact in artifacts:
        frame = artifact.frame
        by_language = frame["language"].value_counts().sort_index().to_dict()
        print(
            json.dumps(
                {
                    "name": artifact.name,
                    "task": artifact.task,
                    "split": artifact.split,
                    "rows": int(len(frame)),
                    "languages": {str(k): int(v) for k, v in by_language.items()},
                    "labels": _label_counts(frame),
                },
                ensure_ascii=False,
            )
        )


def save_processed_caches(artifacts: Iterable[DatasetArtifact], output_dir: Path = PROCESSED_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for artifact in artifacts:
        path = output_dir / f"{artifact.name}.jsonl"
        artifact.frame.to_json(path, orient="records", lines=True, force_ascii=False)
        saved_paths.append(path)
    return saved_paths


def schema_summary() -> dict[str, dict[str, object]]:
    return {
        "official_train_en_task_a": {
            "path": str(TRAIN_DIR / "train.En.csv"),
            "text": "tweet",
            "label": "sarcastic",
            "rephrase": "rephrase",
            "pair_id_or_order": "Unnamed: 0 used as row id",
            "language": "implicit English file identity",
        },
        "official_train_ar_task_a": {
            "path": str(TRAIN_DIR / "train.Ar.csv"),
            "text": "text",
            "label": "sarcastic",
            "rephrase": "rephrase",
            "pair_id_or_order": "id",
            "language": "implicit Arabic file identity",
        },
        "official_test_a_en": {
            "path": str(TEST_DIR / "task_A_En_test.csv"),
            "text": "text",
            "label": "sarcastic",
            "rephrase": None,
            "pair_id_or_order": "not provided; module synthesizes deterministic ids from row order",
            "language": "implicit English file identity",
        },
        "official_test_a_ar": {
            "path": str(TEST_DIR / "task_A_Ar_test.csv"),
            "text": "text",
            "label": "sarcastic",
            "rephrase": None,
            "pair_id_or_order": "not provided; module synthesizes deterministic ids from row order",
            "language": "implicit Arabic file identity; raw dialect column is not mapped to language",
        },
        "third_party_task_a_en": {
            "path": str(THIRD_PARTY_DIR / "english_task_a.csv"),
            "text": "text",
            "label": "sarcasm_ref",
            "rephrase": None,
            "pair_id_or_order": "not provided; module synthesizes deterministic ids from row order",
            "language": "implicit English file identity",
            "ambiguity": "human_aggregated is available but excluded from the standard schema",
        },
        "third_party_task_a_ar": {
            "path": str(THIRD_PARTY_DIR / "arabic_task_a.csv"),
            "text": "text",
            "label": "sarcasm_ref",
            "rephrase": None,
            "pair_id_or_order": "id",
            "language": "implicit Arabic file identity",
            "ambiguity": "human_aggregated is available but excluded from the standard schema",
        },
        "third_party_task_c_en": {
            "path": str(THIRD_PARTY_DIR / "english_task_c.csv"),
            "text": ["text_0", "text_1"],
            "label": "sarcastic_id_ref",
            "rephrase": None,
            "pair_id_or_order": "text_0/text_1 preserve sentence order; ids synthesized from row order",
            "language": "implicit English file identity",
            "ambiguity": "human_aggregated is available but excluded from the standard schema",
        },
        "third_party_task_c_ar": {
            "path": str(THIRD_PARTY_DIR / "arabic_task_c.csv"),
            "text": ["text_0", "text_1"],
            "label": "sarcastic_id_ref",
            "rephrase": None,
            "pair_id_or_order": "id plus text_0/text_1 sentence order",
            "language": "implicit Arabic file identity",
            "ambiguity": "human_aggregated is available but excluded from the standard schema",
        },
        "official_test_c_en": {
            "path": str(TEST_DIR / "task_C_En_test.csv"),
            "text": ["text_0", "text_1"],
            "label": "sarcastic_id",
            "rephrase": None,
            "pair_id_or_order": "text_0/text_1 preserve sentence order; ids synthesized from row order",
            "language": "implicit English file identity",
        },
        "official_test_c_ar": {
            "path": str(TEST_DIR / "task_C_Ar_test.csv"),
            "text": ["text_0", "text_1"],
            "label": "sarcastic_id",
            "rephrase": None,
            "pair_id_or_order": "text_0/text_1 preserve sentence order; ids synthesized from row order",
            "language": "implicit Arabic file identity; raw dialect column is not mapped to language",
        },
        "external_task_a_en": {
            "path": str(EXTERNAL_DIR / "train-balanced-sarcasm.csv"),
            "text": "comment",
            "label": "label",
            "rephrase": None,
            "pair_id_or_order": "not provided; module synthesizes deterministic ids from row order",
            "language": "English corpus assumption from dataset identity",
        },
        "external_task_a_ar": {
            "path": [
                str(EXTERNAL_DIR / "ArSarcasm_train.csv"),
                str(EXTERNAL_DIR / "ArSarcasm_test.csv"),
            ],
            "text": "tweet",
            "label": "sarcasm",
            "rephrase": None,
            "pair_id_or_order": "not provided; module synthesizes deterministic ids from row order",
            "language": "Arabic corpus assumption from dataset identity",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize sarcasm datasets and write processed caches.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Directory for normalized JSONL cache files.",
    )
    parser.add_argument(
        "--skip-save",
        action="store_true",
        help="Print schema and statistics without writing cache files.",
    )
    args = parser.parse_args()

    artifacts = _dataset_artifacts()
    print(json.dumps(schema_summary(), ensure_ascii=False, indent=2))
    print_dataset_statistics(artifacts)
    if not args.skip_save:
        saved = save_processed_caches(artifacts, args.output_dir)
        print("SAVED FILES")
        for path in saved:
            print(path)


if __name__ == "__main__":
    main()
