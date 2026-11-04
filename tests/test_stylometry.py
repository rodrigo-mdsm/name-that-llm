from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from name_that_llm.stylometry import (  # noqa: E402
    FEATURE_NAMES,
    extract_feature_matrix,
    extract_features,
)


def test_normal_text_structure_and_lexical_ratios() -> None:
    features = extract_features("Cat cat runs. A dog!")
    assert tuple(features) == FEATURE_NAMES
    assert features["character_count"] == len("Cat cat runs. A dog!")
    assert features["word_count"] == 5
    assert features["sentence_count"] == 2
    assert features["paragraph_count"] == 1
    assert features["average_word_length"] == pytest.approx(2.8)
    assert features["average_sentence_length"] == pytest.approx(2.5)
    assert features["sentence_length_std"] == pytest.approx(0.5)
    assert features["unique_word_ratio"] == pytest.approx(0.8)
    assert features["hapax_ratio"] == pytest.approx(0.6)
    assert features["maximum_word_frequency_ratio"] == pytest.approx(0.4)
    assert "repetition_ratio" not in features


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA, pd.NaT])
def test_empty_and_missing_inputs_are_finite_zero_vectors(missing: object) -> None:
    for value in ("", missing):
        features = extract_features(value)
        assert tuple(features) == FEATURE_NAMES
        assert set(features.values()) == {0.0}
        assert np.isfinite(list(features.values())).all()
    assert extract_feature_matrix(["", missing]).shape == (2, len(FEATURE_NAMES))


def test_unicode_is_preserved_and_unicode_categories_are_counted() -> None:
    features = extract_features("Été naïve — 東京。 “Hi”—3")
    assert features["character_count"] == len("Été naïve — 東京。 “Hi”—3")
    assert features["word_count"] == 5
    assert features["dash_frequency"] == pytest.approx(2 / features["character_count"])
    assert features["quotation_mark_frequency"] == pytest.approx(
        2 / features["character_count"]
    )
    assert features["uppercase_ratio"] > 0
    assert features["digit_ratio"] == pytest.approx(1 / features["character_count"])
    assert extract_features("é")["character_count"] != extract_features("e\u0301")[
        "character_count"
    ]


def test_ascii_punctuation_frequencies_use_character_count_denominator() -> None:
    text = "a,b. c;d:e?f! (g) 'h' \"i\""
    features = extract_features(text)
    denominator = len(text)
    for key in (
        "comma_frequency", "period_frequency", "semicolon_frequency", "colon_frequency",
        "question_mark_frequency", "exclamation_mark_frequency",
    ):
        assert features[key] == pytest.approx(1 / denominator)
    assert features["parentheses_frequency"] == pytest.approx(2 / denominator)
    assert features["quotation_mark_frequency"] == pytest.approx(4 / denominator)
    assert features["apostrophe_frequency"] == pytest.approx(0)


def test_word_internal_unicode_apostrophe_is_not_also_a_quote() -> None:
    features = extract_features("don’t")
    assert features["apostrophe_frequency"] > 0
    assert features["quotation_mark_frequency"] == 0


def test_unicode_single_quotes_count_both_marks() -> None:
    features = extract_features("‘quoted’")
    assert features["quotation_mark_frequency"] == pytest.approx(2 / len("‘quoted’"))


def test_unicode_apostrophe_is_distinguished_from_surrounding_quotes() -> None:
    text = "don’t ‘quoted’"
    features = extract_features(text)
    assert features["apostrophe_frequency"] == pytest.approx(1 / len(text))
    assert features["quotation_mark_frequency"] == pytest.approx(2 / len(text))


@pytest.mark.parametrize(
    ("text", "expected_sentences"),
    [
        ("Dr. Smith lives in the U.S. He left.", 3),
        ("The value is 3.14. Next value: 2.0.", 2),
        ("Wait... then go! Really?!", 3),
        ("No punctuation here", 1),
        ("...!? -- \t\n", 0),
    ],
)
def test_sentence_heuristic_edge_cases(text: str, expected_sentences: int) -> None:
    features = extract_features(text)
    assert features["sentence_count"] == expected_sentences
    assert np.isfinite(list(features.values())).all()


@pytest.mark.parametrize(
    ("text", "expected_blank_lines"),
    [
        ("a\n\nb", 1),
        ("a\n\n\n\nb", 3),
        ("\na", 1),
        ("a\n", 0),
        ("a\n\n", 1),
        ("a\n \t\n b", 1),
        ("a\r\n\r\nb", 1),
        ("a\r\n \t\r\n\r\nb", 2),
    ],
)
def test_blank_line_count_for_lf_crlf_and_edge_positions(
    text: str, expected_blank_lines: int
) -> None:
    assert extract_features(text)["blank_line_count"] == expected_blank_lines


def test_blank_line_and_paragraph_counts_are_independent() -> None:
    features = extract_features("\nfirst\n\nsecond\n")
    assert features["blank_line_count"] == 2
    assert features["paragraph_count"] == 2


def test_formatting_and_word_character_features() -> None:
    text = "- one\n2) THREE\n\nLongword, 42\tword"
    features = extract_features(text)
    assert features["newline_count"] == 3
    assert features["blank_line_count"] == 1
    assert features["paragraph_count"] == 2
    assert features["average_paragraph_length"] == pytest.approx(3.0)
    assert features["list_marker_count"] == 2
    assert features["multiple_consecutive_whitespace_ratio"] > 0
    assert features["short_word_ratio"] > 0
    assert features["long_word_ratio"] > 0
    assert features["uppercase_ratio"] > 0
    assert features["lowercase_ratio"] > 0
    assert features["digit_ratio"] > 0


def test_matrix_uses_fixed_feature_order_and_is_deterministic() -> None:
    texts = ["A—b.", "line one\nline two", None]
    first = extract_feature_matrix(texts)
    second = extract_feature_matrix(texts)
    assert first.shape == (3, len(FEATURE_NAMES))
    assert first.dtype == np.float64
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(
        first[0], np.asarray(list(extract_features(texts[0]).values()))
    )
