from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

from src.api_clients import configured_model_name, generate_response


def available_models(requested_models: Iterable[str]) -> list[str]:
    """Return models whose API keys are available in the environment."""
    required_keys = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    return [model for model in requested_models if os.getenv(required_keys.get(model, ""))]


def evaluate_prompt(
    prompt: str,
    model_name: str,
    dry_run: bool = False,
    api_kwargs: dict[str, Any] | None = None,
) -> str:
    """Generate one model response, or return a placeholder in dry-run mode."""
    if dry_run:
        return f"DRY_RUN_RESPONSE for {configured_model_name(model_name)}"
    return generate_response(model_name, prompt, **(api_kwargs or {}))
