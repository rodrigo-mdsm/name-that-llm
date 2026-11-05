"""EXP-007: combine the selected sparse TF-IDF candidate with stylometry."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import csr_matrix
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler
from sklearn.svm import LinearSVC

from name_that_llm.experiment_005 import CONFIGS, config_metadata
from name_that_llm.stylometry import FEATURE_NAMES, extract_feature_matrix
from name_that_llm.validation import (
    TARGET_LABELS,
    calculate_metrics,
    load_fold_assignments,
)

EXPERIMENT_ID = "EXP-007"
SELECTED_CONFIGURATION = "word_min_df_1"


def build_pipeline() -> Pipeline:
    """Build the approved equal-energy, sparse three-branch classifier."""
    config = CONFIGS[SELECTED_CONFIGURATION]
    numeric = Pipeline(
        steps=[
            (
                "extract",
                FunctionTransformer(extract_feature_matrix, validate=False),
            ),
            ("scale", StandardScaler()),
            ("normalize", Normalizer(norm="l2")),
            (
                "to_csr",
                FunctionTransformer(csr_matrix, validate=False),
            ),
        ]
    )
    branches = FeatureUnion(
        transformer_list=[
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=config.char_ngram_range,
                    lowercase=False,
                    strip_accents=None,
                    sublinear_tf=True,
                    norm="l2",
                    min_df=1,
                    max_features=config.char_max_features,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=config.word_ngram_range,
                    lowercase=False,
                    strip_accents=None,
                    min_df=config.word_min_df,
                    max_features=None,
                    sublinear_tf=True,
                    norm="l2",
                ),
            ),
            ("stylometry", numeric),
        ],
        transformer_weights=None,
    )
    return Pipeline(
        steps=[
            ("features", branches),
            ("normalize", Normalizer(norm="l2")),
            (
                "classifier",
                LinearSVC(
                    C=config.c,
                    class_weight=config.class_weight,
                    penalty="l2",
                    loss="squared_hinge",
                    dual=True,
                    tol=1e-4,
                    multi_class="ovr",
                    fit_intercept=True,
                    intercept_scaling=1.0,
                    max_iter=10_000,
                    random_state=42,
                ),
            ),
        ]
    )


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_training_frame(train: pd.DataFrame) -> None:
    required = {"id", "prompt_id", "text", "model"}
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"training data is missing required columns: {sorted(missing)}")
    if train[list(required)].isna().any().any():
        raise ValueError("training data required fields must not contain missing values")
    if train["id"].duplicated().any():
        raise ValueError("training id values must be unique")
    if set(train["model"].unique()) != set(TARGET_LABELS):
        raise ValueError("training labels do not match the official class set")


def _metrics_from_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, folds: np.ndarray
) -> dict[str, Any]:
    overall = calculate_metrics(y_true, y_pred, labels=TARGET_LABELS)
    fold_metrics = [
        calculate_metrics(y_true[folds == fold], y_pred[folds == fold], labels=TARGET_LABELS)
        for fold in range(5)
    ]
    fold_ba = [metric["balanced_accuracy"] for metric in fold_metrics]
    return {
        "fold_balanced_accuracy": fold_ba,
        "mean_fold_balanced_accuracy": float(np.mean(fold_ba)),
        "std_fold_balanced_accuracy_sample": float(np.std(fold_ba, ddof=1)),
        "overall_oof": {
            **overall,
            "confusion_matrix": np.asarray(overall["confusion_matrix"]).tolist(),
            "labels": list(overall["labels"]),
        },
    }


def _assert_saved_metrics_match(
    metrics: dict[str, Any], calculated: dict[str, Any], *, name: str
) -> None:
    if not np.allclose(
        [item["balanced_accuracy"] for item in metrics["fold_metrics"]],
        calculated["fold_balanced_accuracy"],
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError(f"{name} saved fold metrics do not match its OOF predictions")
    for key in (
        "mean_fold_balanced_accuracy",
        "std_fold_balanced_accuracy_sample",
    ):
        if not np.isclose(metrics[key], calculated[key], rtol=0.0, atol=1e-12):
            raise ValueError(f"{name} saved {key} does not match its OOF predictions")
    saved_overall = metrics["overall_oof"]
    calculated_overall = calculated["overall_oof"]
    for key in ("balanced_accuracy", "macro_f1"):
        if not np.isclose(
            saved_overall[key], calculated_overall[key], rtol=0.0, atol=1e-12
        ):
            raise ValueError(f"{name} saved OOF {key} does not match its predictions")
    if saved_overall["per_class_recall"] != calculated_overall["per_class_recall"]:
        raise ValueError(f"{name} saved per-class recall does not match its predictions")
    if saved_overall["confusion_matrix"] != calculated_overall["confusion_matrix"]:
        raise ValueError(f"{name} saved confusion matrix does not match its predictions")


def _load_reference_oof(
    oof_path: str | Path,
    train: pd.DataFrame,
    expected_folds: np.ndarray,
    fold_hash: str,
    source_fingerprint: str,
    *,
    name: str,
    expected_configuration: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    path = Path(oof_path)
    metrics_path = path.with_name("metrics.json")
    if not path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f"{name} OOF predictions and metrics are required: {path}")
    oof = pd.read_csv(path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    required = {"id", "prompt_id", "fold", "y_true", "y_pred"}
    if required.difference(oof.columns):
        raise ValueError(f"{name} OOF artifact is missing columns: {sorted(required - set(oof.columns))}")
    if oof["id"].duplicated().any() or set(oof["id"]) != set(train["id"]):
        raise ValueError(f"{name} OOF IDs do not exactly cover the training rows")
    indexed = oof.set_index("id").loc[train["id"]].reset_index()
    if not np.array_equal(indexed["prompt_id"].to_numpy(), train["prompt_id"].to_numpy()):
        raise ValueError(f"{name} OOF prompt IDs do not align to training rows")
    if not np.array_equal(indexed["y_true"].to_numpy(), train["model"].to_numpy()):
        raise ValueError(f"{name} OOF true labels do not align to training rows")
    if not np.array_equal(indexed["fold"].to_numpy(), expected_folds):
        raise ValueError(f"{name} OOF fold assignments do not match the canonical folds")
    if not indexed["y_pred"].isin(TARGET_LABELS).all():
        raise ValueError(f"{name} OOF predictions contain unexpected labels")
    score_prefix = "decision__" if name == "EXP-005" or name == "EXP-004" else "prob__"
    score_columns = [f"{score_prefix}{label}" for label in TARGET_LABELS]
    if [column for column in indexed.columns if column.startswith(score_prefix)] != score_columns:
        raise ValueError(f"{name} OOF scores are not in canonical class order")
    scores = indexed[score_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError(f"{name} OOF score artifact contains non-finite values")
    if metrics["validation"]["fold_csv_sha256"] != fold_hash:
        raise ValueError(f"{name} metrics do not reference the canonical folds")
    if metrics["validation"]["source_data_fingerprint"] != source_fingerprint:
        raise ValueError(f"{name} metrics do not reference the current training data")
    if expected_configuration is not None and metrics["configuration"] != expected_configuration:
        raise ValueError(f"{name} metrics do not match the selected EXP-005 configuration")

    calculated = _metrics_from_predictions(
        train["model"].to_numpy(), indexed["y_pred"].to_numpy(), expected_folds
    )
    _assert_saved_metrics_match(metrics, calculated, name=name)
    return indexed, metrics, calculated


def _comparison_to_exp005(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    exp005_pred: np.ndarray,
    fold_ids: np.ndarray,
) -> dict[str, Any]:
    base_correct = exp005_pred == y_true
    new_correct = y_pred == y_true
    corrected = ~base_correct & new_correct
    regressed = base_correct & ~new_correct
    overall = _metrics_from_predictions(y_true, y_pred, fold_ids)
    baseline = _metrics_from_predictions(y_true, exp005_pred, fold_ids)
    recall_delta = {
        label: overall["overall_oof"]["per_class_recall"][label]
        - baseline["overall_oof"]["per_class_recall"][label]
        for label in TARGET_LABELS
    }
    fold_comparison = []
    for fold in range(5):
        in_fold = fold_ids == fold
        fold_comparison.append(
            {
                "fold": fold,
                "exp005_balanced_accuracy": baseline["fold_balanced_accuracy"][fold],
                "exp007_balanced_accuracy": overall["fold_balanced_accuracy"][fold],
                "balanced_accuracy_delta": (
                    overall["fold_balanced_accuracy"][fold]
                    - baseline["fold_balanced_accuracy"][fold]
                ),
                "corrected_exp005_errors": int(np.sum(corrected & in_fold)),
                "regressed_exp005_correct": int(np.sum(regressed & in_fold)),
            }
        )
    per_class = {}
    for label in TARGET_LABELS:
        in_class = y_true == label
        per_class[label] = {
            "exp005_recall": baseline["overall_oof"]["per_class_recall"][label],
            "exp007_recall": overall["overall_oof"]["per_class_recall"][label],
            "recall_delta": recall_delta[label],
            "corrected_exp005_errors": int(np.sum(corrected & in_class)),
            "regressed_exp005_correct": int(np.sum(regressed & in_class)),
        }
    return {
        "exp005_oof_balanced_accuracy": baseline["overall_oof"]["balanced_accuracy"],
        "exp007_oof_balanced_accuracy": overall["overall_oof"]["balanced_accuracy"],
        "oof_balanced_accuracy_delta": (
            overall["overall_oof"]["balanced_accuracy"]
            - baseline["overall_oof"]["balanced_accuracy"]
        ),
        "exp005_oof_macro_f1": baseline["overall_oof"]["macro_f1"],
        "exp007_oof_macro_f1": overall["overall_oof"]["macro_f1"],
        "oof_macro_f1_delta": (
            overall["overall_oof"]["macro_f1"] - baseline["overall_oof"]["macro_f1"]
        ),
        "rows_correct_in_both": int(np.sum(base_correct & new_correct)),
        "rows_wrong_in_both": int(np.sum(~base_correct & ~new_correct)),
        "corrected_exp005_errors": int(np.sum(corrected)),
        "regressed_exp005_correct": int(np.sum(regressed)),
        "fold_comparison": fold_comparison,
        "per_class_comparison": per_class,
    }


def run_experiment_007(
    train: pd.DataFrame,
    fold_csv_path: str | Path,
    exp005_oof_path: str | Path,
    *,
    exp004_oof_path: str | Path,
    exp006_oof_path: str | Path,
    metadata_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run one fixed EXP-007 configuration on the saved canonical folds."""
    _validate_training_frame(train)
    selected_config = CONFIGS[SELECTED_CONFIGURATION]
    selected_metadata = config_metadata(selected_config)
    fold_path = Path(fold_csv_path)
    fold_hash_before = _sha256_file(fold_path)
    load_kwargs: dict[str, Any] = {}
    if metadata_path is not None:
        load_kwargs["metadata_path"] = metadata_path
    assignments, folds = load_fold_assignments(fold_path, train, **load_kwargs)
    resolved_metadata = (
        Path(metadata_path) if metadata_path is not None else fold_path.with_suffix(".json")
    )
    provenance = json.loads(resolved_metadata.read_text(encoding="utf-8"))
    expected_fold_ids = assignments.sort_values("row_index", kind="stable")[
        "fold"
    ].to_numpy()

    exp005_oof, exp005_metrics, exp005_calculated = _load_reference_oof(
        exp005_oof_path,
        train,
        expected_fold_ids,
        fold_hash_before,
        provenance["source_data_fingerprint"],
        name="EXP-005",
        expected_configuration=selected_metadata,
    )
    exp004_oof, _, exp004_calculated = _load_reference_oof(
        exp004_oof_path,
        train,
        expected_fold_ids,
        fold_hash_before,
        provenance["source_data_fingerprint"],
        name="EXP-004",
    )
    exp006_oof, _, exp006_calculated = _load_reference_oof(
        exp006_oof_path,
        train,
        expected_fold_ids,
        fold_hash_before,
        provenance["source_data_fingerprint"],
        name="EXP-006",
    )

    y = train["model"].to_numpy()
    texts = train["text"].astype(str).to_numpy()
    n_rows = len(train)
    label_to_column = {label: index for index, label in enumerate(TARGET_LABELS)}
    predictions = np.full(n_rows, None, dtype=object)
    decision_scores = np.full((n_rows, len(TARGET_LABELS)), np.nan, dtype=np.float64)
    oof_folds = np.full(n_rows, -1, dtype=np.int64)
    fold_metrics: list[dict[str, Any]] = []
    evaluation_started = time.perf_counter()

    for fold_number, (train_idx, valid_idx) in enumerate(folds):
        for part, indices in (("training", train_idx), ("validation", valid_idx)):
            missing_classes = [
                label for label in TARGET_LABELS if label not in set(y[indices])
            ]
            if missing_classes:
                raise ValueError(
                    f"fold {fold_number} {part} partition is missing classes: "
                    f"{missing_classes}"
                )

        estimator = build_pipeline()
        fold_started = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(texts[train_idx], y[train_idx])
        convergence_warnings = [
            str(item.message)
            for item in captured
            if issubclass(item.category, ConvergenceWarning)
        ]

        classifier = estimator.named_steps["classifier"]
        fitted_classes = list(classifier.classes_)
        if set(fitted_classes) != set(TARGET_LABELS):
            raise ValueError(f"fold {fold_number} classifier classes are incomplete")
        fold_predictions = estimator.predict(texts[valid_idx])
        raw_scores = np.asarray(estimator.decision_function(texts[valid_idx]))
        if raw_scores.shape != (len(valid_idx), len(fitted_classes)):
            raise ValueError(
                f"fold {fold_number} decision-score shape mismatch: {raw_scores.shape}"
            )
        aligned_scores = np.empty((len(valid_idx), len(TARGET_LABELS)), dtype=np.float64)
        for source_column, label in enumerate(fitted_classes):
            aligned_scores[:, label_to_column[label]] = raw_scores[:, source_column]
        if not np.isfinite(aligned_scores).all():
            raise ValueError(f"fold {fold_number} produced non-finite decision scores")
        if np.any(oof_folds[valid_idx] != -1):
            raise ValueError(f"fold {fold_number} assigns an OOF row more than once")

        predictions[valid_idx] = fold_predictions
        decision_scores[valid_idx] = aligned_scores
        oof_folds[valid_idx] = fold_number
        metric = calculate_metrics(y[valid_idx], fold_predictions, labels=TARGET_LABELS)
        stylometry_pipeline = dict(
            estimator.named_steps["features"].transformer_list
        )["stylometry"]
        scaler = stylometry_pipeline.named_steps["scale"]
        classifier_iterations = np.asarray(classifier.n_iter_)
        n_iter: int | list[int] = (
            int(classifier_iterations)
            if classifier_iterations.ndim == 0
            else classifier_iterations.astype(np.int64).tolist()
        )
        fold_metrics.append(
            {
                "fold": fold_number,
                "validation_rows": int(len(valid_idx)),
                "balanced_accuracy": metric["balanced_accuracy"],
                "macro_f1": metric["macro_f1"],
                "per_class_recall": metric["per_class_recall"],
                "confusion_matrix": np.asarray(metric["confusion_matrix"]).tolist(),
                "stylometry_scaler_mean": scaler.mean_.astype(float).tolist(),
                "stylometry_scaler_scale": scaler.scale_.astype(float).tolist(),
                "n_iter": n_iter,
                "convergence_warnings": convergence_warnings,
                "execution_seconds": time.perf_counter() - fold_started,
            }
        )

    if np.any(oof_folds < 0) or any(prediction is None for prediction in predictions):
        raise ValueError("OOF generation did not assign exactly one prediction per row")
    if not np.isfinite(decision_scores).all():
        raise ValueError("OOF decision scores contain unassigned or non-finite values")
    if not set(predictions).issubset(set(TARGET_LABELS)):
        raise ValueError("OOF predictions contain labels outside the official class set")
    if not np.array_equal(oof_folds, expected_fold_ids):
        raise ValueError("OOF fold assignments differ from the canonical saved rows")
    if _sha256_file(fold_path) != fold_hash_before:
        raise ValueError("canonical fold CSV changed during experiment execution")

    overall = calculate_metrics(y, predictions, labels=TARGET_LABELS)
    fold_ba = [item["balanced_accuracy"] for item in fold_metrics]
    comparison = _comparison_to_exp005(
        y,
        predictions,
        exp005_oof["y_pred"].to_numpy(),
        oof_folds,
    )
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "hypothesis": (
            "Adding all 30 fixed stylometric features to the selected EXP-005 "
            "word_min_df_1 representation may provide complementary signal."
        ),
        "configuration": {
            "selected_exp005_candidate": selected_metadata,
            "stylometry": {
                "extractor": "name_that_llm.stylometry.extract_feature_matrix",
                "feature_count": len(FEATURE_NAMES),
                "feature_names": list(FEATURE_NAMES),
                "feature_dtype_before_sparse_conversion": "float64",
                "source_column": "text only",
                "steps": [
                    "extract fixed ordered features",
                    "StandardScaler(with_mean=True, with_std=True)",
                    "Normalizer(norm='l2') per sample",
                    "convert to CSR sparse matrix",
                ],
            },
            "three_branch_union": {
                "branches": ["char", "word", "stylometry"],
                "transformer_weights": None,
                "branch_row_norms_before_union": "1.0 for each nonzero branch",
                "post_union_branch_squared_l2_energy": "1/3 each for three nonzero branches",
                "output": "sparse CSR concatenation",
                "final_normalizer": {"norm": "l2"},
            },
            "linear_svc": selected_metadata["linear_svc"],
        },
        "validation": {
            "splitter": "StratifiedGroupKFold",
            "n_splits": 5,
            "random_state": 42,
            "target_column": "model",
            "grouping_column": "prompt_id",
            "class_order": list(TARGET_LABELS),
            "fold_csv": fold_path.name,
            "metadata_sidecar": resolved_metadata.name,
            "fold_csv_sha256": provenance["fold_csv_sha256"],
            "source_data_fingerprint": provenance["source_data_fingerprint"],
        },
        "prediction_scores": {
            "type": "raw uncalibrated LinearSVC decision_function scores",
            "shape": [n_rows, len(TARGET_LABELS)],
            "class_order": list(TARGET_LABELS),
        },
        "fold_metrics": fold_metrics,
        "mean_fold_balanced_accuracy": float(np.mean(fold_ba)),
        "std_fold_balanced_accuracy_sample": float(np.std(fold_ba, ddof=1)),
        "overall_oof": {
            **overall,
            "confusion_matrix": np.asarray(overall["confusion_matrix"]).tolist(),
            "labels": list(overall["labels"]),
        },
        "comparison_to_exp005": {
            "baseline_configuration": SELECTED_CONFIGURATION,
            "baseline_oof_path": str(Path(exp005_oof_path)),
            "baseline_oof_sha256": _sha256_file(exp005_oof_path),
            **comparison,
        },
        "comparison_to_previous_experiments": {
            "EXP-004": {
                "mean_fold_balanced_accuracy": exp004_calculated[
                    "mean_fold_balanced_accuracy"
                ],
                "fold_balanced_accuracy": exp004_calculated["fold_balanced_accuracy"],
                "pooled_oof_balanced_accuracy": exp004_calculated["overall_oof"][
                    "balanced_accuracy"
                ],
                "pooled_oof_macro_f1": exp004_calculated["overall_oof"]["macro_f1"],
                "mean_fold_ba_delta_vs_exp007": (
                    float(np.mean(fold_ba))
                    - exp004_calculated["mean_fold_balanced_accuracy"]
                ),
            },
            "EXP-005_word_min_df_1": {
                "mean_fold_balanced_accuracy": exp005_calculated[
                    "mean_fold_balanced_accuracy"
                ],
                "fold_balanced_accuracy": exp005_calculated["fold_balanced_accuracy"],
                "pooled_oof_balanced_accuracy": exp005_calculated["overall_oof"][
                    "balanced_accuracy"
                ],
                "pooled_oof_macro_f1": exp005_calculated["overall_oof"]["macro_f1"],
                "mean_fold_ba_delta_vs_exp007": (
                    float(np.mean(fold_ba))
                    - exp005_calculated["mean_fold_balanced_accuracy"]
                ),
            },
            "EXP-006": {
                "mean_fold_balanced_accuracy": exp006_calculated[
                    "mean_fold_balanced_accuracy"
                ],
                "fold_balanced_accuracy": exp006_calculated["fold_balanced_accuracy"],
                "pooled_oof_balanced_accuracy": exp006_calculated["overall_oof"][
                    "balanced_accuracy"
                ],
                "pooled_oof_macro_f1": exp006_calculated["overall_oof"]["macro_f1"],
                "mean_fold_ba_delta_vs_exp007": (
                    float(np.mean(fold_ba))
                    - exp006_calculated["mean_fold_balanced_accuracy"]
                ),
            },
        },
        "convergence": {
            "warning_count": sum(len(item["convergence_warnings"]) for item in fold_metrics),
            "warning_folds": [
                item["fold"] for item in fold_metrics if item["convergence_warnings"]
            ],
        },
        "evaluation_seconds": time.perf_counter() - evaluation_started,
        "memory_measurement": None,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
    }
    oof = pd.DataFrame(
        {
            "id": train["id"].to_numpy(),
            "prompt_id": train["prompt_id"].to_numpy(),
            "fold": oof_folds,
            "y_true": y,
            "y_pred": predictions,
            "exp005_y_pred": exp005_oof["y_pred"].to_numpy(),
        }
    )
    for column, label in enumerate(TARGET_LABELS):
        oof[f"decision__{label}"] = decision_scores[:, column]
    return oof, summary


def save_artifacts(
    oof: pd.DataFrame, metrics: dict[str, Any], output_dir: str | Path
) -> tuple[Path, Path]:
    """Save OOF predictions and measured metrics under the requested directory."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    oof_path = destination / "oof_predictions.csv"
    metrics_path = destination / "metrics.json"
    oof.to_csv(oof_path, index=False)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return oof_path, metrics_path
