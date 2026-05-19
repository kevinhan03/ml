from __future__ import annotations

import math
import re
import string


NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?!\s*(?:st|nd|rd|th)\b)")
BOLD_SPAN_PATTERN = re.compile(r"\*\*(.*?)\*\*", re.DOTALL)
ANSWER_MARKER_PATTERN = re.compile(
    r"(?:answer|final answer)[^\n\r.]*?([-+]?\d[\d,]*(?:\.\d+)?)(?!\s*(?:st|nd|rd|th)\b)",
    re.IGNORECASE,
)
BOXED_PATTERN = re.compile(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def normalize_text(text: str) -> str:
    """Normalize text for simple answer matching."""
    lowered = str(text).lower().strip()
    no_punctuation = lowered.translate(str.maketrans("", "", string.punctuation))
    return " ".join(no_punctuation.split())


def normalize_latex(text: str) -> str:
    """Normalize common LaTeX wrappers for rough expression matching."""
    normalized = str(text).lower()
    normalized = normalized.replace("$$", "").replace("\\[", "").replace("\\]", "")
    normalized = normalized.replace("\\left", "").replace("\\right", "")
    normalized = normalized.replace("\\,", "").replace("\\;", "").replace("\\!", "")
    normalized = normalized.replace(" ", "").replace("\n", "")
    return normalized


def extract_boxed_expressions(text: str) -> list[str]:
    """Extract simple LaTeX boxed expressions."""
    return [match.strip() for match in BOXED_PATTERN.findall(str(text)) if match.strip()]


def extract_numbers(text: str) -> list[float]:
    """Extract numeric values from text, handling commas."""
    numbers: list[float] = []
    for match in NUMBER_PATTERN.findall(str(text)):
        cleaned = match.replace(",", "")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    return numbers


def _parse_number_matches(matches: list[str]) -> list[float]:
    candidates: list[float] = []
    for match in matches:
        try:
            candidates.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return candidates


def extract_bold_numbers(text: str) -> list[float]:
    """Extract bolded numbers from model output."""
    numbers: list[float] = []
    for span in BOLD_SPAN_PATTERN.findall(str(text)):
        numbers.extend(extract_numbers(span))
    return numbers


def extract_answer_marker_numbers(text: str) -> list[float]:
    """Extract numbers near answer-like phrases."""
    return _parse_number_matches(ANSWER_MARKER_PATTERN.findall(str(text)))


def split_response_sentences(text: str) -> list[str]:
    """Split model output into simple sentence-like chunks."""
    chunks = re.split(r"[\n\r]+|(?<=[.!?])\s+", str(text).strip())
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def is_numeric_answer(answer: str) -> bool:
    """Return True when the reference answer is primarily numeric."""
    normalized = str(answer).strip().replace(",", "")
    if not normalized:
        return False
    try:
        float(normalized)
        return True
    except ValueError:
        return False


def grade_response(reference_answer: str, model_response: str) -> int:
    """
    Return 1 if the model response matches the reference answer, otherwise 0.

    This is a lightweight scorer. Numeric datasets use numeric extraction.
    LaTeX/math datasets use rough normalized expression matching.
    """
    response = str(model_response).strip()
    if response.startswith("ERROR:") or response.startswith("DRY_RUN_RESPONSE"):
        return 0

    answer = str(reference_answer).strip()
    if not answer or not response:
        return 0

    normalized_answer_latex = normalize_latex(answer)
    normalized_response_latex = normalize_latex(response)
    if normalized_answer_latex and normalized_answer_latex in normalized_response_latex:
        return 1

    answer_boxes = extract_boxed_expressions(answer)
    response_boxes = extract_boxed_expressions(response)
    for answer_box in answer_boxes:
        normalized_answer_box = normalize_latex(answer_box)
        if any(normalized_answer_box and normalized_answer_box in normalize_latex(response_box) for response_box in response_boxes):
            return 1

    if is_numeric_answer(answer):
        expected = float(answer.replace(",", ""))
        answer_marker_numbers = extract_answer_marker_numbers(response)
        if answer_marker_numbers:
            return int(math.isclose(answer_marker_numbers[-1], expected, rel_tol=1e-9, abs_tol=1e-9))

        bold_numbers = extract_bold_numbers(response)
        if any(math.isclose(number, expected, rel_tol=1e-9, abs_tol=1e-9) for number in bold_numbers):
            return 1

        response_sentences = split_response_sentences(response)
        for sentence in reversed(response_sentences[-3:]):
            sentence_numbers = extract_numbers(sentence)
            if any(math.isclose(number, expected, rel_tol=1e-9, abs_tol=1e-9) for number in sentence_numbers):
                return 1

        response_numbers = extract_numbers(response)
        if not response_numbers:
            return 0
        predicted = response_numbers[-1]
        return int(math.isclose(predicted, expected, rel_tol=1e-9, abs_tol=1e-9))

    normalized_answer = normalize_text(answer)
    normalized_response = normalize_text(response)
    return int(normalized_answer in normalized_response)
