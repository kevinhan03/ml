from __future__ import annotations

import random
import re
from typing import Iterable


def split_sentences(text: str) -> list[str]:
    """Split text into sentences with a simple beginner-readable regex."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def find_answer_sentence(context: str, answer: str) -> str:
    """Return the sentence containing the answer, or the first sentence as fallback."""
    sentences = split_sentences(context)
    if not sentences:
        return context

    answer_lower = answer.lower().strip()
    for sentence in sentences:
        if answer_lower and answer_lower in sentence.lower():
            return sentence
    return sentences[0]


def inject_noise(
    context: str,
    noise_pool: Iterable[str],
    noise_ratio: float = 0.3,
    random_seed: int | None = None,
) -> str:
    """Insert irrelevant sentences selected from other contexts."""
    if noise_ratio <= 0:
        return context

    rng = random.Random(random_seed)
    original_sentences = split_sentences(context)
    if not original_sentences:
        original_sentences = [context]

    pool_sentences: list[str] = []
    for pool_context in noise_pool:
        pool_sentences.extend(split_sentences(pool_context))

    if not pool_sentences:
        return context

    noise_count = max(1, int(len(original_sentences) * noise_ratio))
    selected_noise = rng.sample(pool_sentences, k=min(noise_count, len(pool_sentences)))

    combined = original_sentences[:]
    for noise_sentence in selected_noise:
        insert_at = rng.randint(0, len(combined))
        combined.insert(insert_at, noise_sentence)
    return " ".join(combined)


def move_answer_sentence(context: str, answer: str, position: str = "middle") -> str:
    """Move the answer-containing sentence to the front, middle, or end."""
    sentences = split_sentences(context)
    if len(sentences) <= 1:
        return context

    answer_sentence = find_answer_sentence(context, answer)
    remaining = [sentence for sentence in sentences if sentence != answer_sentence]

    if position == "front":
        reordered = [answer_sentence, *remaining]
    elif position == "end":
        reordered = [*remaining, answer_sentence]
    elif position == "middle":
        middle_index = len(remaining) // 2
        reordered = [*remaining[:middle_index], answer_sentence, *remaining[middle_index:]]
    else:
        raise ValueError("position must be one of: front, middle, end")

    return " ".join(reordered)


def expand_context(
    context: str,
    noise_pool: Iterable[str],
    expansion_ratio: float = 0.5,
    random_seed: int | None = None,
) -> str:
    """Increase context length by appending irrelevant text."""
    if expansion_ratio <= 0:
        return context

    rng = random.Random(random_seed)
    base_sentences = split_sentences(context)
    pool_sentences: list[str] = []
    for pool_context in noise_pool:
        pool_sentences.extend(split_sentences(pool_context))

    if not pool_sentences:
        return context

    extra_count = max(1, int(max(1, len(base_sentences)) * expansion_ratio))
    selected_extra = rng.sample(pool_sentences, k=min(extra_count, len(pool_sentences)))
    return " ".join([context, *selected_extra])


def modify_context(
    context: str,
    answer: str,
    noise_pool: Iterable[str] | None = None,
    position: str = "middle",
    noise_ratio: float = 0.3,
    expansion_ratio: float = 0.0,
    random_seed: int | None = None,
) -> str:
    """Apply answer position control, noise injection, and optional expansion."""
    modified = move_answer_sentence(context, answer, position=position)
    pool = list(noise_pool or [])
    modified = inject_noise(modified, pool, noise_ratio=noise_ratio, random_seed=random_seed)
    modified = expand_context(modified, pool, expansion_ratio=expansion_ratio, random_seed=random_seed)
    return modified
