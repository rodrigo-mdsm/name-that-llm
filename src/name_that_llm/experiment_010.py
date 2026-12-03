"""Controlled group and feature ablations for EXP-007/008 stylometry."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import FunctionTransformer

from name_that_llm.experiment_007 import build_pipeline
from name_that_llm.stylometry import FEATURE_NAMES, extract_feature_matrix
from name_that_llm.validation import TARGET_LABELS, calculate_metrics

EXPERIMENT_ID = "EXP-010"

# Each feature is assigned exactly once. Groups reflect measured quantities,
# not a claim that the features within a group are statistically independent.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "lexical": (
        "word_count", "average_word_length", "unique_word_ratio", "hapax_ratio",
        "maximum_word_frequency_ratio", "short_word_ratio", "long_word_ratio",
    ),
    "punctuation_symbols": (
        "comma_frequency", "period_frequency", "semicolon_frequency",
        "colon_frequency", "question_mark_frequency", "exclamation_mark_frequency",
        "dash_frequency", "parentheses_frequency", "apostrophe_frequency",
        "quotation_mark_frequency",
    ),
    "capitalization": ("uppercase_ratio", "lowercase_ratio"),
    "sentence_paragraph_structure": (
        "character_count", "sentence_count", "average_sentence_length",
        "sentence_length_std", "paragraph_count", "newline_count",
        "blank_line_count", "average_paragraph_length",
    ),
    "numbers_formatting": (
        "digit_ratio", "list_marker_count", "multiple_consecutive_whitespace_ratio",
    ),
}


def validate_feature_groups(groups: dict[str, Sequence[str]] = FEATURE_GROUPS) -> None:
    """Require a unique, complete partition of the implemented feature set."""
    names = [name for members in groups.values() for name in members]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"features occur in more than one group: {duplicates}")
    unknown = sorted(set(names).difference(FEATURE_NAMES))
    missing = sorted(set(FEATURE_NAMES).difference(names))
    if unknown or missing:
        raise ValueError(f"feature group mismatch; unknown={unknown}, missing={missing}")


def retained_feature_names(
    *, drop_group: str | None = None, drop_feature: str | None = None
) -> tuple[str, ...]:
    """Return stable original feature order after one requested ablation."""
    validate_feature_groups()
    if drop_group is not None and drop_group not in FEATURE_GROUPS:
        raise ValueError(f"unknown feature group: {drop_group}")
    if drop_feature is not None and drop_feature not in FEATURE_NAMES:
        raise ValueError(f"unknown feature: {drop_feature}")
    removed: set[str] = set()
    if drop_feature:
        if drop_group is not None and drop_feature not in FEATURE_GROUPS[drop_group]:
            raise ValueError("drop_feature must belong to drop_group when both are provided")
        removed.add(drop_feature)
    elif drop_group:
        removed.update(FEATURE_GROUPS[drop_group])
    kept = tuple(name for name in FEATURE_NAMES if name not in removed)
    if not kept:
        raise ValueError("an ablation must retain at least one stylometric feature")
    return kept


def extract_selected_feature_matrix(
    texts: Iterable[object], *, feature_names: Sequence[str]
) -> np.ndarray:
    """Extract original deterministic features and select columns in order."""
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("feature_names must be a non-empty unique sequence")
    unknown = set(feature_names).difference(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"unknown stylometric features: {sorted(unknown)}")
    indices = [FEATURE_NAMES.index(name) for name in feature_names]
    return extract_feature_matrix(texts)[:, indices]


def build_ablation_pipeline(feature_names: Sequence[str]):
    """Build EXP-007 unchanged except for retained numeric feature columns."""
    names = tuple(feature_names)
    if not names:
        raise ValueError("at least one stylometric feature must be retained")
    pipeline = build_pipeline()
    pipeline.set_params(
        features__stylometry__extract=FunctionTransformer(
            extract_selected_feature_matrix,
            validate=False,
            kw_args={"feature_names": names},
        )
    )
    return pipeline


def summarize_predictions(
    y_true: Sequence[str], y_pred: Sequence[str], folds: Sequence[int]
) -> dict:
    """Return pooled OOF and fold metrics under the canonical class ordering."""
    truth = np.asarray(y_true)
    pred = np.asarray(y_pred)
    fold_ids = np.asarray(folds)
    if truth.ndim != 1 or pred.ndim != 1 or fold_ids.ndim != 1:
        raise ValueError("labels and folds must be one-dimensional")
    if not (len(truth) == len(pred) == len(fold_ids)) or not len(truth):
        raise ValueError("labels, predictions and folds require equal non-zero lengths")
    if not set(np.unique(truth)).issubset(TARGET_LABELS) or not set(np.unique(pred)).issubset(TARGET_LABELS):
        raise ValueError("unknown labels in predictions")
    fold_metrics = []
    for fold in sorted(np.unique(fold_ids)):
        mask = fold_ids == fold
        metrics = calculate_metrics(truth[mask], pred[mask], labels=TARGET_LABELS)
        precision, _, _, _ = precision_recall_fscore_support(
            truth[mask], pred[mask], labels=TARGET_LABELS, average="macro", zero_division=0
        )
        fold_metrics.append({
            "fold": int(fold),
            "validation_rows": int(mask.sum()),
            "balanced_accuracy": metrics["balanced_accuracy"],
            "accuracy": float(accuracy_score(truth[mask], pred[mask])),
            "macro_precision": float(precision),
            "macro_recall": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "per_class": precision_recall_fscore_support(
                truth[mask], pred[mask], labels=TARGET_LABELS, zero_division=0
            ),
        })
    overall = calculate_metrics(truth, pred, labels=TARGET_LABELS)
    precision, _, _, _ = precision_recall_fscore_support(
        truth, pred, labels=TARGET_LABELS, average="macro", zero_division=0
    )
    pooled_per_class = precision_recall_fscore_support(
        truth, pred, labels=TARGET_LABELS, zero_division=0
    )
    return {
        "pooled_oof": {
            "balanced_accuracy": overall["balanced_accuracy"],
            "accuracy": float(accuracy_score(truth, pred)),
            "macro_precision": float(precision),
            "macro_recall": overall["balanced_accuracy"],
            "macro_f1": overall["macro_f1"],
            "per_class": {
                label: {
                    "precision": float(pooled_per_class[0][i]),
                    "recall": float(pooled_per_class[1][i]),
                    "f1": float(pooled_per_class[2][i]),
                    "support": int(pooled_per_class[3][i]),
                }
                for i, label in enumerate(TARGET_LABELS)
            },
            "confusion_matrix": np.asarray(overall["confusion_matrix"]).tolist(),
        },
        "fold_metrics": [
            {key: value for key, value in item.items() if key != "per_class"}
            for item in fold_metrics
        ],
        "mean_fold": {
            metric: float(np.mean([item[metric] for item in fold_metrics]))
            for metric in ("balanced_accuracy", "accuracy", "macro_precision", "macro_recall", "macro_f1")
        },
        "std_fold_sample": {
            metric: float(np.std([item[metric] for item in fold_metrics], ddof=1))
            for metric in ("balanced_accuracy", "accuracy", "macro_precision", "macro_recall", "macro_f1")
        },
    }


def per_class_deltas(candidate: dict, reference: dict) -> dict[str, dict[str, float]]:
    """Calculate paired precision/recall/F1 deltas with support alignment."""
    output: dict[str, dict[str, float]] = {}
    candidate_classes = candidate["pooled_oof"]["per_class"]
    reference_classes = reference["pooled_oof"]["per_class"]
    if list(candidate_classes) != list(reference_classes):
        raise ValueError("per-class metric labels are not identically ordered")
    for label in TARGET_LABELS:
        c, r = candidate_classes[label], reference_classes[label]
        if c["support"] != r["support"]:
            raise ValueError(f"per-class support differs for {label}")
        output[label] = {
            f"{metric}_delta": c[metric] - r[metric]
            for metric in ("precision", "recall", "f1")
        }
    return output


def align_oof_to_training(
    oof: pd.DataFrame,
    train: pd.DataFrame,
    expected_folds: Sequence[int],
    *,
    prediction_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Validate exact sample/label/fold coverage and return source-row order."""
    required = {"id", "prompt_id", "fold", "y_true", *prediction_columns}
    missing = required.difference(oof.columns)
    if missing:
        raise ValueError(f"OOF data missing columns: {sorted(missing)}")
    if train.id.isna().any() or train.id.duplicated().any():
        raise ValueError("source training IDs must be non-null and unique")
    if oof.id.isna().any() or oof.id.duplicated().any():
        raise ValueError("OOF IDs must be non-null and unique")
    if len(oof) != len(train) or set(oof.id) != set(train.id):
        raise ValueError("OOF IDs must exactly cover training IDs")
    aligned = oof.set_index("id").loc[train.id].reset_index()
    if not np.array_equal(aligned.prompt_id.to_numpy(), train.prompt_id.to_numpy()):
        raise ValueError("OOF prompt IDs do not align to source rows")
    if not np.array_equal(aligned.y_true.to_numpy(), train.model.to_numpy()):
        raise ValueError("OOF true labels do not align to source rows")
    if not np.array_equal(aligned.fold.to_numpy(), np.asarray(expected_folds)):
        raise ValueError("OOF fold assignments do not align to saved folds")
    for column in prediction_columns:
        if not aligned[column].isin(TARGET_LABELS).all():
            raise ValueError(f"OOF predictions in {column} contain unknown classes")
    return aligned
