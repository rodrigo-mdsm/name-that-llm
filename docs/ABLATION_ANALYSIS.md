# EXP-010 — Stylometric Feature Ablation Analysis

## Executive summary

This is a partial EXP-010 report. All five leave-one-group-out variants completed against the full EXP-008 text-plus-30-feature pipeline on the canonical seed-42 folds and five predeclared EXP-009 fold assignments. The requested individual leave-one-feature-out batch was interrupted before completion. A selector defect caused completed feature-stage runs to remove whole groups, so those artifacts are not valid individual-feature evidence and are excluded from LOFO conclusions. No Phase 4 model was trained.

## Feature groups and definitions

| Feature | Group | Description | Type |
|---|---:|---:|---:|
| `character_count` | sentence/paragraph structure | Unicode code-point count | count |
| `word_count` | lexical | Unicode letter/number token count | count |
| `sentence_count` | sentence/paragraph structure | Non-empty heuristic sentence count | count |
| `paragraph_count` | sentence/paragraph structure | Non-empty paragraphs separated by blank lines | count |
| `average_word_length` | lexical | Mean code-point length of tokens | mean |
| `average_sentence_length` | sentence/paragraph structure | Mean words per detected non-empty sentence | mean |
| `sentence_length_std` | sentence/paragraph structure | Population SD of sentence word counts | dispersion |
| `unique_word_ratio` | lexical | Distinct case-folded tokens / word count | ratio |
| `hapax_ratio` | lexical | Tokens appearing once / word count | ratio |
| `maximum_word_frequency_ratio` | lexical | Most frequent token count / word count | ratio |
| `comma_frequency` | punctuation and symbols | Comma count / character count | ratio |
| `period_frequency` | punctuation and symbols | Period count / character count | ratio |
| `semicolon_frequency` | punctuation and symbols | Semicolon count / character count | ratio |
| `colon_frequency` | punctuation and symbols | Colon count / character count | ratio |
| `question_mark_frequency` | punctuation and symbols | Question-mark count / character count | ratio |
| `exclamation_mark_frequency` | punctuation and symbols | Exclamation-mark count / character count | ratio |
| `dash_frequency` | punctuation and symbols | Unicode Pd dash count / character count | ratio |
| `parentheses_frequency` | punctuation and symbols | Opening and closing parenthesis count / character count | ratio |
| `apostrophe_frequency` | punctuation and symbols | Word-internal apostrophe count / character count | ratio |
| `quotation_mark_frequency` | punctuation and symbols | Non-word-internal quote-mark count / character count | ratio |
| `newline_count` | sentence/paragraph structure | LF code-point count | count |
| `blank_line_count` | sentence/paragraph structure | Physical empty or whitespace-only line count | count |
| `average_paragraph_length` | sentence/paragraph structure | Mean words per non-empty paragraph | mean |
| `list_marker_count` | numbers and formatting | Recognized bullet/decimal/single-letter list lines | count |
| `multiple_consecutive_whitespace_ratio` | numbers and formatting | Code points in whitespace runs ≥2 / character count | ratio |
| `short_word_ratio` | lexical | Tokens of length ≤3 / word count | ratio |
| `long_word_ratio` | lexical | Tokens of length ≥7 / word count | ratio |
| `uppercase_ratio` | capitalization | Uppercase letters / alphabetic-character count | ratio |
| `lowercase_ratio` | capitalization | Lowercase letters / alphabetic-character count | ratio |
| `digit_ratio` | numbers and formatting | Unicode digit count / character count | ratio |

| Group | Feature count | Rationale |
|---|---:|---|
| lexical | 7 | Word quantity, length, diversity, repetition and token-length distribution. |
| punctuation_symbols | 10 | Normalized counts of ASCII/Unicode punctuation, apostrophes, quotes, dashes and parentheses. |
| capitalization | 2 | Uppercase and lowercase letter proportions among alphabetic characters. |
| sentence_paragraph_structure | 8 | Character and sentence/paragraph counts, lengths, dispersion and newline/blank-line structure. |
| numbers_formatting | 3 | Digit density, list markers and repeated-whitespace formatting. |

The implementation and counting conventions remain unchanged; the ablation selects columns from the existing `extract_feature_matrix` output. The classifier still receives one stylometry branch, standardized and row-normalized within each fold.

## Potential redundancy

Absolute Spearman correlations were calculated separately on each canonical fold's training partition, then summarized across folds. This is unsupervised descriptive evidence only; it did not choose the evaluated ablations. Correlation does not establish predictive redundancy, so removal decisions require the paired OOF results below.

| Feature A | Feature B | Median |ρ| | Folds ≥0.90 | Maximum |ρ| |
|---|---:|---:|---:|---:|
| `word_count` | `average_paragraph_length` | 1.000 | 5/5 | 1.000 |
| `uppercase_ratio` | `lowercase_ratio` | 1.000 | 5/5 | 1.000 |
| `character_count` | `word_count` | 0.989 | 5/5 | 0.989 |
| `character_count` | `average_paragraph_length` | 0.989 | 5/5 | 0.989 |
| `unique_word_ratio` | `hapax_ratio` | 0.983 | 5/5 | 0.983 |
| `average_word_length` | `long_word_ratio` | 0.928 | 5/5 | 0.930 |
| `average_sentence_length` | `period_frequency` | 0.917 | 5/5 | 0.925 |
| `word_count` | `sentence_count` | 0.894 | 1/5 | 0.905 |
| `sentence_count` | `average_paragraph_length` | 0.894 | 1/5 | 0.905 |
| `character_count` | `sentence_count` | 0.886 | 0/5 | 0.892 |
| `word_count` | `unique_word_ratio` | 0.828 | 0/5 | 0.834 |
| `unique_word_ratio` | `average_paragraph_length` | 0.828 | 0/5 | 0.834 |

## Experimental method

The reference is the exact EXP-008 paired rerun (word `min_df=1`, character and word TF-IDF, L2 branch normalization, balanced LinearSVC). Each group variant removes only the listed numeric columns. All vectorizers and the `StandardScaler` are fit within each saved training fold. `prompt_id` is used only by the saved stratified group assignments. Existing EXP-008/009 full/text predictions are reused as paired references; no folds were modified.

General metrics include fold-level balanced accuracy, accuracy, macro precision, macro recall and macro F1, plus pooled OOF values. Pooled scores and unweighted means of fold scores are reported separately. Paired class deltas compare each reduced variant to the full stylometry arm. No test file was read.

## Leave-one-group-out results

A negative `Δ BA` means removing that group reduced performance, so the group contributed under this representation. A positive value means the reduced model scored higher on that split; it is not, by itself, a reason to drop the group.

| Removed group | Features removed | Canonical Δ mean-fold BA | Additional seeds Δ mean-fold BA (mean ± SD) | Positive/negative seeds | Canonical Δ pooled BA | Canonical Δ macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| lexical | 7 | -0.0059 | -0.00297 ± 0.00467 | 1/4 | -0.0059 | -0.0033 |
| punctuation_symbols | 10 | -0.0192 | -0.02637 ± 0.00581 | 0/5 | -0.0192 | -0.0166 |
| capitalization | 2 | -0.0019 | -0.00148 ± 0.00158 | 1/4 | -0.0019 | -0.0030 |
| sentence_paragraph_structure | 8 | -0.0130 | -0.01060 ± 0.00212 | 0/5 | -0.0130 | -0.0108 |
| numbers_formatting | 3 | 0.0000 | +0.00141 ± 0.00167 | 4/1 | +0.0000 | +0.0003 |

### Fold scores and additional-seed sensitivity

**Drop `lexical`** — canonical fold metrics:

| Fold | Balanced accuracy | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.333525 | 0.333952 | 0.336885 | 0.333525 | 0.310995 |
| 1 | 0.322222 | 0.322222 | 0.304660 | 0.322222 | 0.294916 |
| 2 | 0.359259 | 0.359259 | 0.350148 | 0.359259 | 0.334962 |
| 3 | 0.309259 | 0.309259 | 0.286012 | 0.309259 | 0.281970 |
| 4 | 0.340741 | 0.340741 | 0.320557 | 0.340741 | 0.313386 |
Mean across folds: balanced_accuracy=0.333001, accuracy=0.333087, macro_precision=0.319652, macro_recall=0.333001, macro_f1=0.307246.

Additional-seed mean-fold BA deltas (removed minus full): seed 7 +0.003691; seed 21 -0.000026; seed 84 -0.004828; seed 123 -0.006296; seed 2026 -0.007407.

**Drop `punctuation_symbols`** — canonical fold metrics:

| Fold | Balanced accuracy | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.322542 | 0.322820 | 0.346818 | 0.322542 | 0.296870 |
| 1 | 0.305556 | 0.305556 | 0.321776 | 0.305556 | 0.279023 |
| 2 | 0.324074 | 0.324074 | 0.315721 | 0.324074 | 0.301798 |
| 3 | 0.311111 | 0.311111 | 0.282035 | 0.311111 | 0.277053 |
| 4 | 0.335185 | 0.335185 | 0.330114 | 0.335185 | 0.307295 |
Mean across folds: balanced_accuracy=0.319693, accuracy=0.319749, macro_precision=0.319293, macro_recall=0.319693, macro_f1=0.292408.

Additional-seed mean-fold BA deltas (removed minus full): seed 7 -0.021111; seed 21 -0.019642; seed 84 -0.027420; seed 123 -0.032580; seed 2026 -0.031086.

**Drop `capitalization`** — canonical fold metrics:

| Fold | Balanced accuracy | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.350192 | 0.350649 | 0.351805 | 0.350192 | 0.325301 |
| 1 | 0.333333 | 0.333333 | 0.323671 | 0.333333 | 0.300716 |
| 2 | 0.331481 | 0.331481 | 0.322054 | 0.331481 | 0.302060 |
| 3 | 0.333333 | 0.333333 | 0.315635 | 0.333333 | 0.307083 |
| 4 | 0.337037 | 0.337037 | 0.319986 | 0.337037 | 0.304635 |
Mean across folds: balanced_accuracy=0.337075, accuracy=0.337167, macro_precision=0.326630, macro_recall=0.337075, macro_f1=0.307959.

Additional-seed mean-fold BA deltas (removed minus full): seed 7 -0.001481; seed 21 -0.003716; seed 84 -0.001481; seed 123 -0.001481; seed 2026 +0.000741.

**Drop `sentence_paragraph_structure`** — canonical fold metrics:

| Fold | Balanced accuracy | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.333525 | 0.333952 | 0.332282 | 0.333525 | 0.305106 |
| 1 | 0.322222 | 0.322222 | 0.312207 | 0.322222 | 0.293072 |
| 2 | 0.324074 | 0.324074 | 0.311819 | 0.324074 | 0.297283 |
| 3 | 0.312963 | 0.312963 | 0.297440 | 0.312963 | 0.287801 |
| 4 | 0.337037 | 0.337037 | 0.332071 | 0.337037 | 0.310988 |
Mean across folds: balanced_accuracy=0.325964, accuracy=0.326050, macro_precision=0.317164, macro_recall=0.325964, macro_f1=0.298850.

Additional-seed mean-fold BA deltas (removed minus full): seed 7 -0.009617; seed 21 -0.009272; seed 84 -0.008902; seed 123 -0.014074; seed 2026 -0.011124.

**Drop `numbers_formatting`** — canonical fold metrics:

| Fold | Balanced accuracy | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.344636 | 0.345083 | 0.347366 | 0.344636 | 0.319323 |
| 1 | 0.333333 | 0.333333 | 0.333246 | 0.333333 | 0.302960 |
| 2 | 0.346296 | 0.346296 | 0.329102 | 0.346296 | 0.317670 |
| 3 | 0.320370 | 0.320370 | 0.303561 | 0.320370 | 0.295340 |
| 4 | 0.350000 | 0.350000 | 0.335808 | 0.350000 | 0.319342 |
Mean across folds: balanced_accuracy=0.338927, accuracy=0.339017, macro_precision=0.329817, macro_recall=0.338927, macro_f1=0.310927.

Additional-seed mean-fold BA deltas (removed minus full): seed 7 +0.000013; seed 21 +0.002222; seed 84 -0.000370; seed 123 +0.003716; seed 2026 +0.001481.

## Per-class effects

The full class tables below report pooled OOF precision/recall/F1 changes by class. Positive/negative effects should be interpreted with the corresponding support, and consistent effects across saved seeds are more informative than one canonical fold set.

### Drop `lexical`

| Class | Support | Δ precision | Δ recall | Δ F1 | Recall +/− across 5 additional seeds |
|---|---:|---:|---:|---:|---:|
| gpt-5.5 | 150 | -0.0049 | -0.0467 | -0.0228 | 1/4 |
| gpt-5.6-luna | 150 | +0.0160 | +0.0067 | +0.0107 | 0/2 |
| gpt-5.6-sol | 150 | -0.1020 | -0.0333 | -0.0503 | 1/4 |
| gpt-5.6-terra | 150 | +0.0545 | +0.0400 | +0.0468 | 4/1 |
| gpt-6-astra | 150 | -0.0004 | -0.0133 | -0.0042 | 2/3 |
| gemini-3.1-pro-preview | 150 | -0.0141 | -0.0267 | -0.0185 | 3/1 |
| gemini-3.6-flash | 150 | -0.0289 | +0.0333 | +0.0050 | 1/3 |
| gemini-3.7-flash | 150 | +0.0044 | -0.0267 | -0.0101 | 1/4 |
| gemini-3.8-flash | 150 | -0.0250 | -0.1000 | -0.0642 | 0/5 |
| claude-fable-5 | 149 | +0.0196 | +0.0067 | +0.0100 | 0/3 |
| claude-opus-4-6 | 150 | -0.0090 | 0.0000 | -0.0073 | 3/2 |
| claude-opus-4-8 | 150 | -0.0064 | +0.0200 | +0.0203 | 1/2 |
| claude-opus-5 | 150 | -0.0092 | -0.0467 | -0.0200 | 1/4 |
| claude-sonnet-5 | 150 | +0.0152 | -0.0200 | -0.0026 | 2/3 |
| qwen3.8-max | 150 | -0.0082 | +0.0467 | +0.0145 | 5/0 |
| glm-5.3 | 150 | +0.0228 | +0.0333 | +0.0310 | 5/0 |
| glm-5.3-flash | 150 | -0.0085 | -0.0067 | -0.0075 | 4/1 |
| kimi-k3 | 150 | -0.0073 | +0.0267 | +0.0098 | 2/2 |

### Drop `punctuation_symbols`

| Class | Support | Δ precision | Δ recall | Δ F1 | Recall +/− across 5 additional seeds |
|---|---:|---:|---:|---:|---:|
| gpt-5.5 | 150 | -0.0557 | -0.0467 | -0.0529 | 0/5 |
| gpt-5.6-luna | 150 | -0.0101 | +0.0400 | +0.0159 | 5/0 |
| gpt-5.6-sol | 150 | -0.0227 | 0.0000 | -0.0030 | 3/2 |
| gpt-5.6-terra | 150 | +0.0364 | +0.1200 | +0.0931 | 5/0 |
| gpt-6-astra | 150 | -0.0328 | -0.0467 | -0.0387 | 0/5 |
| gemini-3.1-pro-preview | 150 | +0.0117 | +0.0133 | +0.0129 | 2/3 |
| gemini-3.6-flash | 150 | +0.0369 | +0.0133 | +0.0230 | 1/4 |
| gemini-3.7-flash | 150 | -0.0306 | +0.0667 | +0.0071 | 5/0 |
| gemini-3.8-flash | 150 | -0.0584 | -0.0333 | -0.0476 | 3/2 |
| claude-fable-5 | 149 | +0.0732 | +0.0268 | +0.0393 | 1/2 |
| claude-opus-4-6 | 150 | -0.0050 | -0.1333 | -0.0447 | 0/5 |
| claude-opus-4-8 | 150 | -0.0897 | -0.0133 | -0.0273 | 0/5 |
| claude-opus-5 | 150 | -0.0745 | +0.0267 | -0.0600 | 5/0 |
| claude-sonnet-5 | 150 | +0.0418 | -0.0933 | -0.0365 | 0/5 |
| qwen3.8-max | 150 | +0.0515 | -0.1467 | -0.0646 | 0/5 |
| glm-5.3 | 150 | +0.0257 | +0.0067 | +0.0123 | 4/1 |
| glm-5.3-flash | 150 | -0.0169 | -0.0533 | -0.0436 | 0/5 |
| kimi-k3 | 150 | -0.0680 | -0.0933 | -0.0830 | 0/5 |

### Drop `capitalization`

| Class | Support | Δ precision | Δ recall | Δ F1 | Recall +/− across 5 additional seeds |
|---|---:|---:|---:|---:|---:|
| gpt-5.5 | 150 | -0.0065 | +0.0133 | +0.0012 | 4/0 |
| gpt-5.6-luna | 150 | +0.0060 | 0.0000 | +0.0026 | 1/4 |
| gpt-5.6-sol | 150 | -0.0449 | -0.0200 | -0.0283 | 1/2 |
| gpt-5.6-terra | 150 | -0.0084 | 0.0000 | -0.0022 | 0/4 |
| gpt-6-astra | 150 | +0.0044 | +0.0200 | +0.0091 | 5/0 |
| gemini-3.1-pro-preview | 150 | +0.0132 | -0.0067 | +0.0084 | 0/5 |
| gemini-3.6-flash | 150 | -0.0004 | +0.0267 | +0.0151 | 3/1 |
| gemini-3.7-flash | 150 | -0.0052 | -0.0200 | -0.0120 | 2/3 |
| gemini-3.8-flash | 150 | +0.0123 | +0.0067 | +0.0097 | 3/0 |
| claude-fable-5 | 149 | +0.0080 | 0.0000 | +0.0010 | 2/2 |
| claude-opus-4-6 | 150 | +0.0012 | +0.0067 | +0.0027 | 2/2 |
| claude-opus-4-8 | 150 | -0.0149 | -0.0133 | -0.0168 | 0/5 |
| claude-opus-5 | 150 | -0.0114 | -0.0200 | -0.0145 | 2/2 |
| claude-sonnet-5 | 150 | -0.0323 | -0.0267 | -0.0296 | 3/1 |
| qwen3.8-max | 150 | -0.0101 | -0.0067 | -0.0086 | 3/2 |
| glm-5.3 | 150 | +0.0043 | 0.0000 | +0.0012 | 2/3 |
| glm-5.3-flash | 150 | +0.0002 | -0.0067 | -0.0042 | 3/2 |
| kimi-k3 | 150 | +0.0083 | +0.0133 | +0.0110 | 1/4 |

### Drop `sentence_paragraph_structure`

| Class | Support | Δ precision | Δ recall | Δ F1 | Recall +/− across 5 additional seeds |
|---|---:|---:|---:|---:|---:|
| gpt-5.5 | 150 | -0.0132 | -0.0267 | -0.0189 | 0/4 |
| gpt-5.6-luna | 150 | -0.0365 | -0.0533 | -0.0470 | 0/5 |
| gpt-5.6-sol | 150 | -0.0249 | -0.0067 | -0.0106 | 2/3 |
| gpt-5.6-terra | 150 | +0.0264 | +0.0467 | +0.0435 | 2/2 |
| gpt-6-astra | 150 | -0.0175 | -0.0333 | -0.0230 | 0/5 |
| gemini-3.1-pro-preview | 150 | -0.0085 | +0.0133 | -0.0031 | 3/1 |
| gemini-3.6-flash | 150 | -0.0307 | -0.0133 | -0.0208 | 1/4 |
| gemini-3.7-flash | 150 | -0.0117 | -0.0200 | -0.0155 | 1/3 |
| gemini-3.8-flash | 150 | +0.0062 | +0.0067 | +0.0064 | 2/1 |
| claude-fable-5 | 149 | +0.0934 | +0.0067 | +0.0176 | 2/3 |
| claude-opus-4-6 | 150 | -0.0022 | -0.0267 | -0.0090 | 2/2 |
| claude-opus-4-8 | 150 | -0.0272 | -0.0200 | -0.0259 | 0/4 |
| claude-opus-5 | 150 | -0.0365 | -0.1067 | -0.0582 | 0/5 |
| claude-sonnet-5 | 150 | -0.0144 | -0.0267 | -0.0204 | 2/2 |
| qwen3.8-max | 150 | -0.0182 | 0.0000 | -0.0104 | 2/2 |
| glm-5.3 | 150 | +0.0164 | +0.0267 | +0.0243 | 4/0 |
| glm-5.3-flash | 150 | -0.0492 | -0.0467 | -0.0485 | 0/5 |
| kimi-k3 | 150 | +0.0030 | +0.0467 | +0.0246 | 5/0 |

### Drop `numbers_formatting`

| Class | Support | Δ precision | Δ recall | Δ F1 | Recall +/− across 5 additional seeds |
|---|---:|---:|---:|---:|---:|
| gpt-5.5 | 150 | -0.0052 | 0.0000 | -0.0032 | 0/2 |
| gpt-5.6-luna | 150 | +0.0037 | +0.0067 | +0.0054 | 1/3 |
| gpt-5.6-sol | 150 | +0.0160 | 0.0000 | +0.0018 | 0/2 |
| gpt-5.6-terra | 150 | -0.0111 | 0.0000 | -0.0029 | 1/2 |
| gpt-6-astra | 150 | +0.0019 | +0.0133 | +0.0053 | 1/2 |
| gemini-3.1-pro-preview | 150 | 0.0000 | 0.0000 | 0.0000 | 3/0 |
| gemini-3.6-flash | 150 | -0.0078 | +0.0067 | +0.0005 | 1/1 |
| gemini-3.7-flash | 150 | -0.0081 | -0.0067 | -0.0075 | 3/1 |
| gemini-3.8-flash | 150 | -0.0022 | -0.0067 | -0.0043 | 1/4 |
| claude-fable-5 | 149 | +0.0076 | +0.0067 | +0.0084 | 3/2 |
| claude-opus-4-6 | 150 | -0.0012 | -0.0067 | -0.0027 | 1/2 |
| claude-opus-4-8 | 150 | -0.0163 | +0.0133 | +0.0118 | 3/0 |
| claude-opus-5 | 150 | -0.0099 | -0.0200 | -0.0133 | 4/1 |
| claude-sonnet-5 | 150 | +0.0021 | -0.0200 | -0.0089 | 1/1 |
| qwen3.8-max | 150 | -0.0008 | +0.0133 | +0.0054 | 3/0 |
| glm-5.3 | 150 | +0.0155 | 0.0000 | +0.0042 | 4/0 |
| glm-5.3-flash | 150 | +0.0021 | -0.0067 | -0.0035 | 4/0 |
| kimi-k3 | 150 | +0.0112 | +0.0067 | +0.0088 | 2/2 |

## Individual leave-one-feature-out results

**No valid individual LOFO results are available.** Nine features were selected for follow-up: `lowercase_ratio`, `uppercase_ratio`, `digit_ratio`, `list_marker_count`, `multiple_consecutive_whitespace_ratio`, `average_paragraph_length`, `hapax_ratio`, `long_word_ratio`, and `period_frequency`. The initial run exposed a selector defect: supplying both a group and feature removed the entire group. Completed feature-stage artifacts for the first eight variants across all six configurations and `period_frequency` across seeds 42, 7 and 21 reproduce group drops, not single-feature drops. The process was terminated during `period_frequency` seed 84 after folds 0 and 1; remaining folds and seeds were not completed. Do not use these feature-stage artifacts to infer individual feature effects. The selector was corrected and regression-tested, but the corrected LOFO batch has not been run.


## Candidate configurations

At most three configurations are considered: (1) the full 30-feature model remains the comparison anchor; (2) a 27-feature configuration dropping `numbers_formatting` is a tentative Phase 3 candidate for fresh paired confirmation, because group removal was near-neutral or slightly positive in aggregate, although class effects were mixed; and (3) no alternative is nominated yet. These are not selected models. No configuration is selected by peak balanced accuracy alone. Individual LOFO evidence and a combined configuration run are still required before recommending simplification.

## Limitations and recommendation

Five additional seeds reuse the same 2,699 rows and 150 prompts. They test partition sensitivity, not independent sampling or hidden-prompt performance. Individual features/groups were chosen after examining these OOF results, which adds selection bias even when signs are checked over the other saved assignments. Correlation does not establish causation or interchangeability. Group results show punctuation/symbols and sentence/paragraph structure as the clearest contributors; numbers/formatting is least useful in aggregate, with mixed class effects. Removing `numbers_formatting` improved canonical recall for `gpt-5.6-luna` (+0.0067), `gemini-3.6-flash` (+0.0067), and `claude-opus-4-8` (+0.0133), but the five additional assignments did not show uniformly positive recall changes for all these labels. EXP-004 remains the historical reference and EXP-007 remains the full-feature candidate.

The best balance cannot yet be selected because valid individual LOFO evidence is missing and no follow-up confirmation of a reduced candidate was run. Keep the full 30-feature arm as the comparison anchor. Run corrected selected LOFO variants in a fresh output directory, then confirm any reduced candidate across all six saved configurations. Do not proceed to Phase 4. EXP-010 remains incomplete.

## Reproducibility

Group runs: `python scripts/run_experiment_010.py --stage groups --seeds 42`, then `python scripts/run_experiment_010.py --stage groups --seeds 7 21 84 123 2026`. The corrected individual rerun command and selected features are recorded in `docs/EXPERIMENT_LOG.md`; use a fresh output directory because existing artifacts are not overwritten. Regenerate this report with `python scripts/summarize_experiment_010.py`. Group OOF artifacts and per-variant `metrics.json` files are under ignored `outputs/exp010/`.
