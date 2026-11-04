# Stylometric feature definitions

`name_that_llm.stylometry.extract_features` returns a mapping in the stable
`FEATURE_NAMES` order. `extract_feature_matrix` returns the same values as a
dense `float64` matrix. The extractor reads only the supplied passage; it does
not use labels, prompt IDs, fitted state, external resources, or learned
preprocessing. It does not normalize or rewrite the input text.

## Counting conventions

- Character means one Python Unicode code point (`len(text)`), not a UTF-8
  byte or grapheme cluster. Unicode code points and punctuation are retained.
- A word is a maximal run matching Unicode letters/numbers (`[^\W_]`); `_` is
  excluded. Word length is the number of code points in that run.
- For lexical frequency only, words are case-folded, so case variants count as
  the same type. Other text is not case-folded or normalized.
- Sentence boundaries are runs of `.`, `!`, or `?`, optional closing quote or
  parenthesis marks, then whitespace or end of input. Sentence lengths count
  the word tokens in each non-empty segment. Text with words but no detected
  boundary is one sentence. This simple deterministic heuristic does not
  specially recognize abbreviations or decimal points; for example, a period
  in `Dr. Smith` can split a sentence. A decimal point not followed by
  whitespace does not split, and an ellipsis is treated as one boundary run.
- Paragraphs are non-empty blocks separated by one or more blank lines, using
  LF or CRLF line endings. A non-empty text without blank-line separation is
  one paragraph. Paragraph length is measured in words. This paragraph rule
  is separate from `blank_line_count`.
- All ratios are unscaled fractions. A zero denominator yields `0.0`.
- Missing scalar values (`None`, NaN, and pandas-style missing scalars) are
  treated as empty text. Other non-string values are converted with `str`.
- All returned values are finite floats; count features are represented as
  floats for a consistent numeric vector.

## Features and denominators

| Feature(s) | Definition |
|---|---|
| `character_count`, `word_count`, `sentence_count`, `paragraph_count` | Counts under the conventions above. |
| `average_word_length` | Sum of word code-point lengths / word count. |
| `average_sentence_length` | Mean word count over detected non-empty sentences. |
| `sentence_length_std` | Population standard deviation (`ddof=0`) of sentence word counts. |
| `unique_word_ratio` | Number of distinct case-folded tokens / word count. |
| `hapax_ratio` | Tokens whose case-folded type occurs once / word count. |
| `maximum_word_frequency_ratio` | Largest case-folded type count / word count. |
| `comma_frequency`, `period_frequency`, `semicolon_frequency`, `colon_frequency`, `question_mark_frequency`, `exclamation_mark_frequency` | Count of the named ASCII mark / character count. |
| `dash_frequency` | Count of Unicode characters in category `Pd` / character count (includes hyphen-minus and Unicode dash forms). |
| `parentheses_frequency` | Count of `(` and `)` together / character count. |
| `apostrophe_frequency` | Count of ASCII apostrophe (`'`, U+0027), right single quotation mark (`’`, U+2019), and modifier letter apostrophe (`ʼ`, U+02BC) when between Unicode alphanumeric characters / character count. This recognizes word-internal contractions; surrounding single quotes are excluded. |
| `quotation_mark_frequency` | Count of ASCII double quote (`"`, U+0022), grave accent (`` ` ``, U+0060), the apostrophe-set marks above when not word-internal, and Unicode initial/final punctuation quote categories (`Pi`/`Pf`) / character count. Apostrophes in contractions are excluded. |
| `newline_count` | Number of LF (`\n`) code points. |
| `blank_line_count` | Number of physical empty or whitespace-only lines, split on LF or CRLF. A terminal line ending terminates its preceding line; it does not create another line. Thus `a\n` has zero blank lines, `a\n\n` has one trailing blank line, and leading empty lines count. Empty input has zero lines. |
| `average_paragraph_length` | Mean paragraph word count. |
| `list_marker_count` | Lines starting with optional whitespace and a recognized bullet (`- * + • ‣ ▪ ◦`), decimal marker (`1.` / `1)`), or single-letter marker (`a.` / `a)`), followed by whitespace. |
| `multiple_consecutive_whitespace_ratio` | Number of code points inside whitespace runs of length ≥2 / character count. |
| `short_word_ratio`, `long_word_ratio` | Tokens of length ≤3, or ≥7 respectively / word count. |
| `uppercase_ratio`, `lowercase_ratio` | Uppercase, or lowercase alphabetic code points / alphabetic code-point count. |
| `digit_ratio` | Unicode digit code points / character count. |

This compact hand-built set intentionally has no POS tags, language model,
locale-specific assumptions, or sentence/word segmenter dependency. Word
tokenization and sentence boundaries can be imperfect for abbreviations,
decimals followed by whitespace, languages without whitespace-delimited words,
and irregular formatting; those limitations should be considered when
evaluating the features.
