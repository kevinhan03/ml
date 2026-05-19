# LLM QA Response Collection Pipeline

Python pipeline for:

1. Loading CSV, JSON, JSONL, or SQuAD QA data
2. Building a basic QA prompt
4. Calling OpenAI, Anthropic, and Gemini APIs
5. Saving responses incrementally to CSV

This project intentionally does not include ML analysis, ranking, visualization, UI, databases, or authentication.

## Setup

```powershell
cd C:\dev\ml
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

If Python 3.11 is not installed, install Python 3.11+ first, then recreate the venv.

## Configuration

Edit `.env`:

```env
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GEMINI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
ANTHROPIC_MODEL=claude-3-5-haiku-latest
GEMINI_MODEL=gemini-2.0-flash
DATASET_PATH=data/raw/sample_qa.csv
CONTEXT_COLUMN=context
QUESTION_COLUMN=question
ANSWER_COLUMN=answer
DATASET_SOURCE=squad
SAMPLE_LIMIT=5
DRY_RUN=true
OUTPUT_CSV=results/llm_responses_scored.csv
```

Use `DRY_RUN=true` to verify the pipeline without API calls.
Use `DRY_RUN=false` after adding API keys to call real models.
Set `OPENAI_MODEL`, `ANTHROPIC_MODEL`, and `GEMINI_MODEL` to the exact model IDs you want to test.
If your CSV uses different column names, set `CONTEXT_COLUMN`, `QUESTION_COLUMN`, and `ANSWER_COLUMN`.

## Run

```powershell
python main.py
```

Results are saved incrementally to:

```text
results/llm_responses_scored.csv
```

The output includes `is_correct`, where `1` means the response matched the reference answer and `0` means it did not.

## SQuAD Example

To load SQuAD from HuggingFace instead of the local sample:

```env
DATASET_PATH=
DATASET_SOURCE=squad
SAMPLE_LIMIT=10
DRY_RUN=true
```

Then run:

```powershell
python main.py
```
