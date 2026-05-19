from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from src.data_loader import load_dataset_by_path, load_squad_dataset
from src.evaluator import available_models
from src.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    dataset_path = os.getenv("DATASET_PATH", "")
    dataset_source = os.getenv("DATASET_SOURCE", "squad")
    sample_limit = int(os.getenv("SAMPLE_LIMIT", "5"))
    dry_run = os.getenv("DRY_RUN", "true").lower() in {"1", "true", "yes"}
    column_map = {
        "context_column": os.getenv("CONTEXT_COLUMN", "context"),
        "question_column": os.getenv("QUESTION_COLUMN", "question"),
        "answer_column": os.getenv("ANSWER_COLUMN", "answer"),
    }

    if dataset_path:
        samples = load_dataset_by_path(PROJECT_ROOT / dataset_path, **column_map)
    elif dataset_source == "squad":
        samples = load_squad_dataset(split="validation", limit=sample_limit)
    else:
        raise ValueError("Set DATASET_PATH or use DATASET_SOURCE=squad")

    requested_models = ["openai", "anthropic", "gemini"]
    models = requested_models if dry_run else available_models(requested_models)
    if not models:
        raise RuntimeError("No API keys found. Add keys to .env or set DRY_RUN=true.")

    output_csv = PROJECT_ROOT / os.getenv("OUTPUT_CSV", "results/llm_responses.csv")
    run_pipeline(
        samples=samples,
        output_csv=output_csv,
        models=models,
        dry_run=dry_run,
        limit=sample_limit,
    )
    print(f"Saved results to {output_csv}")


if __name__ == "__main__":
    main()
