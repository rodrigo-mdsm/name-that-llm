"""Summarize completed EXP-010 runs into an English analysis report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from name_that_llm.experiment_010 import FEATURE_GROUPS  # noqa: E402
from name_that_llm.stylometry import FEATURE_NAMES, extract_feature_matrix  # noqa: E402
from name_that_llm.validation import load_fold_assignments  # noqa: E402

SEEDS = (42, 7, 21, 84, 123, 2026)
SEED_LABELS = {42: "canonical", 7: "seed 7", 21: "seed 21", 84: "seed 84", 123: "seed 123", 2026: "seed 2026"}
GROUP_DESCRIPTIONS = {
    "lexical": "Word quantity, length, diversity, repetition and token-length distribution.",
    "punctuation_symbols": "Normalized counts of ASCII/Unicode punctuation, apostrophes, quotes, dashes and parentheses.",
    "capitalization": "Uppercase and lowercase letter proportions among alphabetic characters.",
    "sentence_paragraph_structure": "Character and sentence/paragraph counts, lengths, dispersion and newline/blank-line structure.",
    "numbers_formatting": "Digit density, list markers and repeated-whitespace formatting.",
}
FEATURE_DESCRIPTIONS = {
    "character_count": ("sentence/paragraph structure", "Unicode code-point count", "count"),
    "word_count": ("lexical", "Unicode letter/number token count", "count"),
    "sentence_count": ("sentence/paragraph structure", "Non-empty heuristic sentence count", "count"),
    "paragraph_count": ("sentence/paragraph structure", "Non-empty paragraphs separated by blank lines", "count"),
    "average_word_length": ("lexical", "Mean code-point length of tokens", "mean"),
    "average_sentence_length": ("sentence/paragraph structure", "Mean words per detected non-empty sentence", "mean"),
    "sentence_length_std": ("sentence/paragraph structure", "Population SD of sentence word counts", "dispersion"),
    "unique_word_ratio": ("lexical", "Distinct case-folded tokens / word count", "ratio"),
    "hapax_ratio": ("lexical", "Tokens appearing once / word count", "ratio"),
    "maximum_word_frequency_ratio": ("lexical", "Most frequent token count / word count", "ratio"),
    "comma_frequency": ("punctuation and symbols", "Comma count / character count", "ratio"),
    "period_frequency": ("punctuation and symbols", "Period count / character count", "ratio"),
    "semicolon_frequency": ("punctuation and symbols", "Semicolon count / character count", "ratio"),
    "colon_frequency": ("punctuation and symbols", "Colon count / character count", "ratio"),
    "question_mark_frequency": ("punctuation and symbols", "Question-mark count / character count", "ratio"),
    "exclamation_mark_frequency": ("punctuation and symbols", "Exclamation-mark count / character count", "ratio"),
    "dash_frequency": ("punctuation and symbols", "Unicode Pd dash count / character count", "ratio"),
    "parentheses_frequency": ("punctuation and symbols", "Opening and closing parenthesis count / character count", "ratio"),
    "apostrophe_frequency": ("punctuation and symbols", "Word-internal apostrophe count / character count", "ratio"),
    "quotation_mark_frequency": ("punctuation and symbols", "Non-word-internal quote-mark count / character count", "ratio"),
    "newline_count": ("sentence/paragraph structure", "LF code-point count", "count"),
    "blank_line_count": ("sentence/paragraph structure", "Physical empty or whitespace-only line count", "count"),
    "average_paragraph_length": ("sentence/paragraph structure", "Mean words per non-empty paragraph", "mean"),
    "list_marker_count": ("numbers and formatting", "Recognized bullet/decimal/single-letter list lines", "count"),
    "multiple_consecutive_whitespace_ratio": ("numbers and formatting", "Code points in whitespace runs ≥2 / character count", "ratio"),
    "short_word_ratio": ("lexical", "Tokens of length ≤3 / word count", "ratio"),
    "long_word_ratio": ("lexical", "Tokens of length ≥7 / word count", "ratio"),
    "uppercase_ratio": ("capitalization", "Uppercase letters / alphabetic-character count", "ratio"),
    "lowercase_ratio": ("capitalization", "Lowercase letters / alphabetic-character count", "ratio"),
    "digit_ratio": ("numbers and formatting", "Unicode digit count / character count", "ratio"),
}


def load_metrics(variant: str, seed: int) -> dict:
    path = ROOT / "outputs/exp010" / variant / f"seed_{seed}" / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing EXP-010 result: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def fold_correlations(train: pd.DataFrame) -> list[tuple[str, str, float, int, float]]:
    assignments, splits = load_fold_assignments(
        ROOT / "reports/validation_folds_5_seed42.csv", train,
        metadata_path=ROOT / "reports/validation_folds_5_seed42.json",
        n_splits=5, random_state=42,
    )
    del assignments
    pair_values: dict[tuple[str, str], list[float]] = {}
    for train_idx, _ in splits:
        matrix = extract_feature_matrix(train.iloc[train_idx].text.to_numpy())
        corr = pd.DataFrame(matrix, columns=FEATURE_NAMES).corr(method="spearman")
        for i, left in enumerate(FEATURE_NAMES):
            for right in FEATURE_NAMES[i + 1:]:
                value = corr.loc[left, right]
                if pd.notna(value):
                    pair_values.setdefault((left, right), []).append(abs(float(value)))
    result = []
    for (left, right), values in pair_values.items():
        result.append((left, right, float(np.median(values)), int(sum(v >= 0.90 for v in values)), float(max(values))))
    return sorted(result, key=lambda item: (item[3], item[2], item[4]), reverse=True)


def table(headers: list[str], rows: list[list[object]]) -> str:
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
        *["| " + " | ".join(str(x) for x in row) + " |" for row in rows],
    ])


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:+.{digits}f}" if x else f"{0:.{digits}f}"


def main() -> None:
    validate = ROOT / "outputs/exp010/groups_seeds_42_manifest.json"
    if not validate.is_file():
        raise FileNotFoundError("canonical group ablations have not completed")
    group_names = list(FEATURE_GROUPS)
    group_results = {group: {seed: load_metrics(f"group_drop_{group}", seed) for seed in SEEDS} for group in group_names}
    features_manifest = ROOT / "outputs/exp010/features_seeds_42_7_21_84_123_2026_manifest.json"
    feature_groups_selected: list[str] = []
    feature_metrics: dict[str, dict[int, dict]] = {}
    if features_manifest.exists():
        manifest = json.loads(features_manifest.read_text(encoding="utf-8"))
        feature_groups_selected = manifest.get("feature_groups", [])
        for variant in manifest.get("variants", []):
            name = variant["name"]
            feature_metrics[name] = {seed: load_metrics(name, seed) for seed in SEEDS}

    rows = []
    feature_rows = []
    for name in FEATURE_NAMES:
        group, description, kind = FEATURE_DESCRIPTIONS[name]
        feature_rows.append([f"`{name}`", group, description, kind])
    for group in group_names:
        rows.append([group, len(FEATURE_GROUPS[group]), GROUP_DESCRIPTIONS[group]])

    train = pd.read_csv(ROOT / "data/train.csv", dtype={"id": str, "prompt_id": str})
    correlations = fold_correlations(train)
    corr_rows = [[f"`{a}`", f"`{b}`", f"{median:.3f}", f"{folds}/5", f"{maximum:.3f}"] for a,b,median,folds,maximum in correlations[:12]]
    output = [
        "# EXP-010 — Stylometric Feature Ablation Analysis",
        "",
        "## Executive summary",
        "",
        "This is a partial EXP-010 report. All five leave-one-group-out variants completed against the full EXP-008 text-plus-30-feature pipeline on the canonical seed-42 folds and five predeclared EXP-009 fold assignments. The requested individual leave-one-feature-out batch was interrupted before completion. A selector defect caused completed feature-stage runs to remove whole groups, so those artifacts are not valid individual-feature evidence and are excluded from LOFO conclusions. No Phase 4 model was trained.",
        "",
        "## Feature groups and definitions",
        "",
        table(["Feature", "Group", "Description", "Type"], feature_rows),
        "",
        "| Group | Feature count | Rationale |",
        "|---|---:|---|",
        *[f"| {g} | {len(FEATURE_GROUPS[g])} | {GROUP_DESCRIPTIONS[g]} |" for g in group_names],
        "",
        "The implementation and counting conventions remain unchanged; the ablation selects columns from the existing `extract_feature_matrix` output. The classifier still receives one stylometry branch, standardized and row-normalized within each fold.",
        "",
        "## Potential redundancy",
        "",
        "Absolute Spearman correlations were calculated separately on each canonical fold's training partition, then summarized across folds. This is unsupervised descriptive evidence only; it did not choose the evaluated ablations. Correlation does not establish predictive redundancy, so removal decisions require the paired OOF results below.",
        "",
        table(["Feature A", "Feature B", "Median |ρ|", "Folds ≥0.90", "Maximum |ρ|"], corr_rows),
        "",
        "## Experimental method",
        "",
        "The reference is the exact EXP-008 paired rerun (word `min_df=1`, character and word TF-IDF, L2 branch normalization, balanced LinearSVC). Each group variant removes only the listed numeric columns. All vectorizers and the `StandardScaler` are fit within each saved training fold. `prompt_id` is used only by the saved stratified group assignments. Existing EXP-008/009 full/text predictions are reused as paired references; no folds were modified.",
        "",
        "General metrics include fold-level balanced accuracy, accuracy, macro precision, macro recall and macro F1, plus pooled OOF values. Pooled scores and unweighted means of fold scores are reported separately. Paired class deltas compare each reduced variant to the full stylometry arm. No test file was read.",
        "",
        "## Leave-one-group-out results",
        "",
        "A negative `Δ BA` means removing that group reduced performance, so the group contributed under this representation. A positive value means the reduced model scored higher on that split; it is not, by itself, a reason to drop the group.",
        "",
        "| Removed group | Features removed | Canonical Δ mean-fold BA | Additional seeds Δ mean-fold BA (mean ± SD) | Positive/negative seeds | Canonical Δ pooled BA | Canonical Δ macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in group_names:
        canonical = group_results[group][42]
        deltas = [group_results[group][s]["delta_vs_full_mean_fold"]["balanced_accuracy"] for s in ROBUSTNESS_SEEDS]
        positive = sum(x > 0 for x in deltas)
        negative = sum(x < 0 for x in deltas)
        output.append(
            f"| {group} | {len(FEATURE_GROUPS[group])} | {fmt(canonical['delta_vs_full_mean_fold']['balanced_accuracy'])} | {np.mean(deltas):+.5f} ± {np.std(deltas,ddof=1):.5f} | {positive}/{negative} | {fmt(canonical['delta_vs_full_pooled']['balanced_accuracy'])} | {fmt(canonical['delta_vs_full_pooled']['macro_f1'])} |"
        )
    output += ["", "### Fold scores and additional-seed sensitivity", ""]
    for group in group_names:
        output.append(f"**Drop `{group}`** — canonical fold metrics:")
        output.append("")
        output.append(table(
            ["Fold", "Balanced accuracy", "Accuracy", "Macro precision", "Macro recall", "Macro F1"],
            [[item["fold"], f"{item['balanced_accuracy']:.6f}", f"{item['accuracy']:.6f}",
              f"{item['macro_precision']:.6f}", f"{item['macro_recall']:.6f}", f"{item['macro_f1']:.6f}"]
             for item in group_results[group][42]["metrics"]["fold_metrics"]],
        ))
        means = group_results[group][42]["metrics"]["mean_fold"]
        output.append("Mean across folds: " + ", ".join(f"{metric}={value:.6f}" for metric,value in means.items()) + ".")
        output.append("")
        output.append("Additional-seed mean-fold BA deltas (removed minus full): " + "; ".join(f"{SEED_LABELS[s]} {group_results[group][s]['delta_vs_full_mean_fold']['balanced_accuracy']:+.6f}" for s in ROBUSTNESS_SEEDS) + ".")
        output.append("")

    output += ["## Per-class effects", "", "The full class tables below report pooled OOF precision/recall/F1 changes by class. Positive/negative effects should be interpreted with the corresponding support, and consistent effects across saved seeds are more informative than one canonical fold set.", ""]
    for group in group_names:
        output += [f"### Drop `{group}`", "", "| Class | Support | Δ precision | Δ recall | Δ F1 | Recall +/− across 5 additional seeds |", "|---|---:|---:|---:|---:|---:|"]
        for label in FEATURE_CLASS_ORDER:
            canonical = group_results[group][42]["per_class_delta_vs_full"][label]
            support = group_results[group][42]["metrics"]["pooled_oof"]["per_class"][label]["support"]
            seed_signs = [group_results[group][s]["per_class_delta_vs_full"][label]["recall_delta"] for s in ROBUSTNESS_SEEDS]
            output.append(f"| {label} | {support} | {fmt(canonical['precision_delta'])} | {fmt(canonical['recall_delta'])} | {fmt(canonical['f1_delta'])} | {sum(x>0 for x in seed_signs)}/{sum(x<0 for x in seed_signs)} |")
        output.append("")

    output += ["## Individual leave-one-feature-out results", ""]
    if not feature_metrics:
        output += ["**No valid individual LOFO results are available.** Nine features were selected for follow-up: `lowercase_ratio`, `uppercase_ratio`, `digit_ratio`, `list_marker_count`, `multiple_consecutive_whitespace_ratio`, `average_paragraph_length`, `hapax_ratio`, `long_word_ratio`, and `period_frequency`. The initial run exposed a selector defect: supplying both a group and feature removed the entire group. Completed feature-stage artifacts for the first eight variants across all six configurations and `period_frequency` across seeds 42, 7 and 21 reproduce group drops, not single-feature drops. The process was terminated during `period_frequency` seed 84 after folds 0 and 1; remaining folds and seeds were not completed. Do not use these feature-stage artifacts to infer individual feature effects. The selector was corrected and regression-tested, but the corrected LOFO batch has not been run.", ""]
    else:
        output += [f"Selected groups: {', '.join(feature_groups_selected)}. Features were selected for follow-up after reviewing group-level canonical and additional-seed results. This is exploratory selection, not independent confirmation.", "", "| Removed feature | Group | Feature count retained | Canonical Δ mean-fold BA | Additional-seed Δ mean-fold BA (mean ± SD) | Canonical Δ macro F1 |", "|---|---|---:|---:|---:|---:|"]
        for variant, seeds in feature_metrics.items():
            m = seeds[42]
            vals = [seeds[s]["delta_vs_full_mean_fold"]["balanced_accuracy"] for s in ROBUSTNESS_SEEDS]
            feature = variant.removeprefix("feature_drop_")
            group = next(g for g, names in FEATURE_GROUPS.items() if feature in names)
            output.append(f"| `{feature}` | {group} | {m['feature_count']} | {fmt(m['delta_vs_full_mean_fold']['balanced_accuracy'])} | {np.mean(vals):+.5f} ± {np.std(vals,ddof=1):.5f} | {fmt(m['delta_vs_full_pooled']['macro_f1'])} |")
        output.append("")
        for variant, seeds in feature_metrics.items():
            feature = variant.removeprefix("feature_drop_")
            output += [f"### Drop `{feature}`", "", "| Class | Support | Δ precision | Δ recall | Δ F1 | Recall +/− across 5 additional seeds |", "|---|---:|---:|---:|---:|---:|"]
            for label in FEATURE_CLASS_ORDER:
                values = seeds[42]["per_class_delta_vs_full"][label]
                support = seeds[42]["metrics"]["pooled_oof"]["per_class"][label]["support"]
                seed_recall = [seeds[s]["per_class_delta_vs_full"][label]["recall_delta"] for s in ROBUSTNESS_SEEDS]
                output.append(f"| {label} | {support} | {fmt(values['precision_delta'])} | {fmt(values['recall_delta'])} | {fmt(values['f1_delta'])} | {sum(x>0 for x in seed_recall)}/{sum(x<0 for x in seed_recall)} |")
            output.append("")

    output += [
        "",
        "## Candidate configurations",
        "",
        "At most three configurations are considered: (1) the full 30-feature model remains the comparison anchor; (2) a 27-feature configuration dropping `numbers_formatting` is a tentative Phase 3 candidate for fresh paired confirmation, because group removal was near-neutral or slightly positive in aggregate, although class effects were mixed; and (3) no alternative is nominated yet. These are not selected models. No configuration is selected by peak balanced accuracy alone. Individual LOFO evidence and a combined configuration run are still required before recommending simplification.",
        "",
        "## Limitations and recommendation",
        "",
        "Five additional seeds reuse the same 2,699 rows and 150 prompts. They test partition sensitivity, not independent sampling or hidden-prompt performance. Individual features/groups were chosen after examining these OOF results, which adds selection bias even when signs are checked over the other saved assignments. Correlation does not establish causation or interchangeability. Group results show punctuation/symbols and sentence/paragraph structure as the clearest contributors; numbers/formatting is least useful in aggregate, with mixed class effects. Removing `numbers_formatting` improved canonical recall for `gpt-5.6-luna` (+0.0067), `gemini-3.6-flash` (+0.0067), and `claude-opus-4-8` (+0.0133), but the five additional assignments did not show uniformly positive recall changes for all these labels. EXP-004 remains the historical reference and EXP-007 remains the full-feature candidate.",
        "",
        "The best balance cannot yet be selected because valid individual LOFO evidence is missing and no follow-up confirmation of a reduced candidate was run. Keep the full 30-feature arm as the comparison anchor. Run corrected selected LOFO variants in a fresh output directory, then confirm any reduced candidate across all six saved configurations. Do not proceed to Phase 4. EXP-010 remains incomplete.",
        "",
        "## Reproducibility",
        "",
        "Group runs: `python scripts/run_experiment_010.py --stage groups --seeds 42`, then `python scripts/run_experiment_010.py --stage groups --seeds 7 21 84 123 2026`. The corrected individual rerun command and selected features are recorded in `docs/EXPERIMENT_LOG.md`; use a fresh output directory because existing artifacts are not overwritten. Regenerate this report with `python scripts/summarize_experiment_010.py`. Group OOF artifacts and per-variant `metrics.json` files are under ignored `outputs/exp010/`.",
    ]
    (ROOT / "docs/ABLATION_ANALYSIS.md").write_text("\n".join(output) + "\n", encoding="utf-8")


if __name__ == "__main__":
    FEATURE_CLASS_ORDER = list(json.loads((ROOT / "outputs/exp008/metrics.json").read_text(encoding="utf-8"))["candidates"]["text_plus_stylometry"]["overall_oof"]["labels"])
    ROBUSTNESS_SEEDS = SEEDS[1:]
    main()
