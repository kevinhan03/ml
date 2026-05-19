from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def utc_timestamp() -> str:
    """Return an ISO timestamp for result rows."""
    return datetime.now(timezone.utc).isoformat()


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def append_row_to_csv(row: dict[str, Any], output_path: str | Path) -> None:
    """Append one result row to CSV, writing the header on first use."""
    path = Path(output_path)
    ensure_directory(path.parent)

    file_exists = path.exists() and path.stat().st_size > 0
    fieldnames = list(row.keys())

    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_json_records(records: list[dict[str, Any]], output_path: str | Path) -> None:
    """Save records as pretty JSON."""
    path = Path(output_path)
    ensure_directory(path.parent)
    pd.DataFrame(records).to_json(path, orient="records", indent=2, force_ascii=False)
