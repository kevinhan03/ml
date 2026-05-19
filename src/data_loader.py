from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset


STANDARD_COLUMNS = ["context", "question", "answer"]


def _extract_answer(value: Any) -> str:
    """Normalize answer values from common QA dataset formats."""
    if pd.isna(value):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return str(value[0]) if value else ""
    if isinstance(value, dict):
        text = value.get("text", "")
        if isinstance(text, list):
            return str(text[0]) if text else ""
        return str(text)
    return "" if value is None else str(value)


def standardize_dataframe(
    dataframe: pd.DataFrame,
    context_column: str = "context",
    question_column: str = "question",
    answer_column: str = "answer",
) -> pd.DataFrame:
    """Return a dataframe with context/question/answer string columns."""
    missing = [col for col in [context_column, question_column, answer_column] if col not in dataframe.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    standardized = pd.DataFrame(
        {
            "context": dataframe[context_column].fillna("").astype(str),
            "question": dataframe[question_column].fillna("").astype(str),
            "answer": dataframe[answer_column].apply(_extract_answer),
        }
    )
    standardized = standardized.replace(r"^\s*$", pd.NA, regex=True)
    standardized = standardized.dropna(subset=STANDARD_COLUMNS).reset_index(drop=True)
    return standardized[STANDARD_COLUMNS]


def load_csv_dataset(path: str | Path, **column_map: str) -> pd.DataFrame:
    """Load a CSV QA dataset and standardize it."""
    encodings = ["utf-8", "utf-8-sig", "cp949", "latin1"]
    last_error: UnicodeDecodeError | None = None
    for encoding in encodings:
        try:
            dataframe = pd.read_csv(path, encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
    else:
        raise last_error or UnicodeDecodeError("utf-8", b"", 0, 1, "Unable to decode CSV")

    return standardize_dataframe(dataframe, **column_map)


def load_json_dataset(path: str | Path, **column_map: str) -> pd.DataFrame:
    """Load a JSON or JSONL QA dataset and standardize it."""
    dataset_path = Path(path)
    if dataset_path.suffix.lower() == ".jsonl":
        rows = []
        with dataset_path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    rows.append(json.loads(line))
        dataframe = pd.DataFrame(rows)
    else:
        dataframe = pd.read_json(dataset_path)
    return standardize_dataframe(dataframe, **column_map)


def load_squad_dataset(split: str = "validation", limit: int | None = 20) -> pd.DataFrame:
    """
    Load SQuAD from HuggingFace datasets.

    Example:
        samples = load_squad_dataset(split="validation", limit=10)
    """
    dataset = load_dataset("squad", split=split)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    dataframe = dataset.to_pandas()
    return standardize_dataframe(
        dataframe,
        context_column="context",
        question_column="question",
        answer_column="answers",
    )


def load_dataset_by_path(path: str | Path, **column_map: str) -> pd.DataFrame:
    """Load CSV, JSON, or JSONL dataset by file extension."""
    dataset_path = Path(path)
    suffix = dataset_path.suffix.lower()
    if suffix == ".csv":
        return load_csv_dataset(dataset_path, **column_map)
    if suffix in {".json", ".jsonl"}:
        return load_json_dataset(dataset_path, **column_map)
    raise ValueError(f"Unsupported dataset file type: {suffix}")
