from __future__ import annotations


def build_prompt(question: str, context: str) -> str:
    """Build the final prompt sent to an LLM."""
    return (
        "Solve the math problem using only the provided problem statement. "
        "Show concise reasoning and clearly state the final answer in LaTeX when appropriate.\n\n"
        f"Problem:\n{question}\n\n"
        "Final answer:"
    )
