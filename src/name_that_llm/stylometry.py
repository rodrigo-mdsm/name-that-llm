"""Deterministic, label-independent stylometric features for individual passages.

See ``docs/STYLOMETRIC_FEATURES.md`` for feature definitions and denominators.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any, Iterable

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "character_count", "word_count", "sentence_count", "paragraph_count",
    "average_word_length", "average_sentence_length",
    "sentence_length_std", "unique_word_ratio", "hapax_ratio",
    "maximum_word_frequency_ratio", "comma_frequency",
    "period_frequency", "semicolon_frequency", "colon_frequency",
    "question_mark_frequency", "exclamation_mark_frequency", "dash_frequency",
    "parentheses_frequency", "apostrophe_frequency", "quotation_mark_frequency",
    "newline_count",
    "blank_line_count", "average_paragraph_length", "list_marker_count",
    "multiple_consecutive_whitespace_ratio", "short_word_ratio", "long_word_ratio",
    "uppercase_ratio", "lowercase_ratio", "digit_ratio",
)

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_RE = re.compile(r"[.!?]+(?:[\"'’”»)]*)?(?:\s+|$)")
_LIST_RE = re.compile(r"^\s*(?:[-*+•‣▪◦]|\d+[.)]|[A-Za-z][.)])\s+", re.UNICODE)
_WS_RUN_RE = re.compile(r"\s{2,}", re.UNICODE)


def _coerce_text(value: Any) -> str:
    """Map missing scalars to empty text and other values to deterministic text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    # pandas.NA and pandas.NaT deliberately raise when used as booleans, so
    # recognize their scalar sentinel types without importing pandas.
    if type(value).__name__ in {"NAType", "NaTType"}:
        return ""
    try:
        missing = value is not value or bool(value != value)
    except (TypeError, ValueError):
        missing = False
    if missing:
        return ""
    try:
        if math.isnan(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _sentence_lengths(text: str, word_count: int) -> list[int]:
    if not word_count:
        return []
    pieces = _SENTENCE_RE.split(text)
    lengths = [len(_WORD_RE.findall(piece)) for piece in pieces]
    lengths = [length for length in lengths if length]
    return lengths or [word_count]


def extract_features(text: Any) -> dict[str, float]:
    """Return the fixed ordered feature mapping for one passage.

    Missing values become empty strings. Non-string, non-missing values are
    converted with ``str``. All outputs are finite floats (including counts).
    """
    value = _coerce_text(text)
    char_count = len(value)
    words = _WORD_RE.findall(value)
    word_count = len(words)
    frequencies = Counter(word.casefold() for word in words)
    sentence_lengths = _sentence_lengths(value, word_count)
    sentence_count = len(sentence_lengths)
    paragraph_texts = [part for part in re.split(r"\n\s*\n", value) if part.strip()]
    paragraphs = paragraph_texts or ([value] if value.strip() else [])
    paragraph_count = len(paragraphs)
    paragraph_lengths = [len(_WORD_RE.findall(part)) for part in paragraphs]
    alpha_chars = [char for char in value if char.isalpha()]
    char_denominator = char_count or 1
    word_denominator = word_count or 1
    alpha_denominator = len(alpha_chars) or 1
    whitespace_covered = sum(len(match.group()) for match in _WS_RUN_RE.finditer(value))

    def is_word_internal_apostrophe(index: int) -> bool:
        return (
            value[index] in "'’ʼ"
            and index > 0
            and index + 1 < char_count
            and value[index - 1].isalnum()
            and value[index + 1].isalnum()
        )

    punctuation = {
        "comma_frequency": value.count(","),
        "period_frequency": value.count("."),
        "semicolon_frequency": value.count(";"),
        "colon_frequency": value.count(":"),
        "question_mark_frequency": value.count("?"),
        "exclamation_mark_frequency": value.count("!"),
        "dash_frequency": sum(unicodedata.category(char) == "Pd" for char in value),
        "parentheses_frequency": value.count("(") + value.count(")"),
        "apostrophe_frequency": sum(
            is_word_internal_apostrophe(index)
            for index, char in enumerate(value)
        ),
        "quotation_mark_frequency": sum(
            char in '"`'
            or (char in "'’ʼ" and not is_word_internal_apostrophe(index))
            or (
                unicodedata.category(char) in {"Pi", "Pf"}
                and not is_word_internal_apostrophe(index)
            )
            for index, char in enumerate(value)
        ),
    }
    # split LF and CRLF line endings into physical lines. A terminal line
    # ending terminates its line; only preceding empty/whitespace lines count.
    lines = re.split(r"\r\n|\n", value) if value else []
    if value.endswith("\n") and lines:
        lines.pop()  # split's trailing sentinel is not another physical line
    blank_line_count = sum(not line.strip() for line in lines)
    features: dict[str, float] = {
        "character_count": float(char_count),
        "word_count": float(word_count),
        "sentence_count": float(sentence_count),
        "paragraph_count": float(paragraph_count),
        "average_word_length": sum(map(len, words)) / word_denominator,
        "average_sentence_length": sum(sentence_lengths) / (sentence_count or 1),
        "sentence_length_std": float(np.std(sentence_lengths)) if sentence_lengths else 0.0,
        "unique_word_ratio": len(frequencies) / word_denominator,
        "hapax_ratio": sum(count == 1 for count in frequencies.values()) / word_denominator,
        "maximum_word_frequency_ratio": max(frequencies.values(), default=0) / word_denominator,
        **{name: count / char_denominator for name, count in punctuation.items()},
        "newline_count": float(value.count("\n")),
        "blank_line_count": float(blank_line_count),
        "average_paragraph_length": sum(paragraph_lengths) / (paragraph_count or 1),
        "list_marker_count": float(sum(bool(_LIST_RE.match(line)) for line in value.splitlines())),
        "multiple_consecutive_whitespace_ratio": whitespace_covered / char_denominator,
        "short_word_ratio": sum(len(word) <= 3 for word in words) / word_denominator,
        "long_word_ratio": sum(len(word) >= 7 for word in words) / word_denominator,
        "uppercase_ratio": sum(char.isupper() for char in alpha_chars) / alpha_denominator,
        "lowercase_ratio": sum(char.islower() for char in alpha_chars) / alpha_denominator,
        "digit_ratio": sum(char.isdigit() for char in value) / char_denominator,
    }
    return {name: float(features[name]) for name in FEATURE_NAMES}


def extract_feature_matrix(texts: Iterable[Any]) -> np.ndarray:
    """Convert passages to a dense float64 matrix in ``FEATURE_NAMES`` order."""
    rows = []
    for text in texts:
        features = extract_features(text)
        rows.append([features[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64).reshape((-1, len(FEATURE_NAMES)))
