from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

from anthropic import Anthropic
from google import genai
from openai import OpenAI


DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "gemini": "gemini-2.0-flash",
}


def configured_model_name(provider: str) -> str:
    """Return the concrete model ID configured for a provider."""
    env_names = {
        "openai": "OPENAI_MODEL",
        "anthropic": "ANTHROPIC_MODEL",
        "gemini": "GEMINI_MODEL",
    }
    if provider not in env_names:
        raise ValueError(f"Unknown model provider: {provider}")
    return os.getenv(env_names[provider], DEFAULT_MODELS[provider])


def _retry_call(
    call: Callable[[], str],
    retries: int = 2,
    backoff_seconds: float = 2.0,
) -> str:
    """Run an API call with simple retry handling."""
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return call()
        except Exception as exc:  # SDKs raise provider-specific exception classes.
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(backoff_seconds * (attempt + 1))
    return f"ERROR: {last_error}"


def generate_gpt_response(
    prompt: str,
    model: str | None = None,
    timeout: float = 60.0,
    retries: int = 2,
) -> str:
    """Generate a response with OpenAI's latest Python SDK client style."""
    client = OpenAI(timeout=timeout)
    model_id = model or configured_model_name("openai")

    def call() -> str:
        response = client.responses.create(
            model=model_id,
            input=prompt,
        )
        return response.output_text

    return _retry_call(call, retries=retries)


def generate_claude_response(
    prompt: str,
    model: str | None = None,
    timeout: float = 60.0,
    retries: int = 2,
) -> str:
    """Generate a response with Anthropic Claude."""
    client = Anthropic(timeout=timeout)
    model_id = model or configured_model_name("anthropic")

    def call() -> str:
        message = client.messages.create(
            model=model_id,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        text_parts = [block.text for block in message.content if getattr(block, "type", None) == "text"]
        return "\n".join(text_parts)

    return _retry_call(call, retries=retries)


def generate_gemini_response(
    prompt: str,
    model: str | None = None,
    timeout: float = 60.0,
    retries: int = 2,
) -> str:
    """Generate a response with Google Gemini."""
    client = genai.Client(http_options={"timeout": int(timeout * 1000)})
    model_id = model or configured_model_name("gemini")

    def call() -> str:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
        )
        return response.text or ""

    return _retry_call(call, retries=retries)


MODEL_GENERATORS: dict[str, Callable[..., str]] = {
    "openai": generate_gpt_response,
    "anthropic": generate_claude_response,
    "gemini": generate_gemini_response,
}


def generate_response(model_name: str, prompt: str, **kwargs: Any) -> str:
    """Call one of the configured model providers by name."""
    if model_name not in MODEL_GENERATORS:
        raise ValueError(f"Unknown model provider: {model_name}")
    return MODEL_GENERATORS[model_name](prompt, **kwargs)
