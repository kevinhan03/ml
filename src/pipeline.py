from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.answer_checker import grade_response
from src.api_clients import configured_model_name
from src.evaluator import evaluate_prompt
from src.prompt_builder import build_prompt
from src.utils import append_row_to_csv


def run_pipeline(
    samples: pd.DataFrame,
    output_csv: str | Path,
    models: list[str],
    dry_run: bool = False,
    limit: int | None = None,
) -> None:
    """Run the full dataset -> prompt -> LLM response -> CSV pipeline."""
    if limit is not None:
        samples = samples.head(limit).copy()

    total = len(samples) * len(models)

    with tqdm(total=total, desc="Generating responses") as progress:
        for question_id, sample in samples.reset_index(drop=True).iterrows():
            context = str(sample["context"])
            question = str(sample["question"])
            answer = str(sample["answer"])
            prompt = build_prompt(question=question, context=context)

            for model_name in models:
                configured_model = configured_model_name(model_name)
                response = evaluate_prompt(prompt, model_name=model_name, dry_run=dry_run)
                is_correct = grade_response(answer, response)

                row = {
                    "question_id": question_id,
                    "question": question,
                    "context": context,
                    "answer": answer,
                    "model_name": configured_model,
                    "response": response,
                    "is_correct": is_correct,
                }
                append_row_to_csv(row, output_csv)
                progress.update(1)
