"""Experiment 004: combined character/word TF-IDF with LinearSVC."""

from __future__ import annotations

import json
import platform
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from name_that_llm.validation import (
    TARGET_LABELS,
    calculate_metrics,
    load_fold_assignments,
)

EXPERIMENT_ID = "EXP-004"


def build_pipeline() -> Pipeline:
    """Build the combined sparse feature pipeline with the approved SVM setup."""
    features = FeatureUnion(
        transformer_list=[
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    lowercase=False,
                    strip_accents=None,
                    sublinear_tf=True,
                    norm="l2",
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    lowercase=False,
                    strip_accents=None,
                    min_df=2,
                    max_features=None,
                    sublinear_tf=True,
                    norm="l2",
                ),
            ),
        ],
        transformer_weights=None,
    )
    return Pipeline(
        steps=[
            ("features", features),
            ("normalize", Normalizer(norm="l2")),
            (
                "classifier",
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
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


def _vectorizer_config(vectorizer: TfidfVectorizer) -> dict[str, Any]:
    config: dict[str, Any] = {
        "analyzer": vectorizer.analyzer,
        "ngram_range": list(vectorizer.ngram_range),
        "lowercase": vectorizer.lowercase,
        "strip_accents": vectorizer.strip_accents,
        "sublinear_tf": vectorizer.sublinear_tf,
        "norm": vectorizer.norm,
        "min_df": vectorizer.min_df,
        "max_features": vectorizer.max_features,
        "sparse_output": True,
    }
    if vectorizer.analyzer == "word":
        config["token_pattern"] = vectorizer.token_pattern
    return config


def _jsonable_n_iter(value: Any) -> int | list[int]:
    iterations = np.asarray(value)
    if iterations.ndim == 0:
        return int(iterations)
    return iterations.astype(np.int64).tolist()


def _to_jsonable_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    result = dict(metrics)
    result["confusion_matrix"] = np.asarray(result["confusion_matrix"]).tolist()
    result["labels"] = list(result["labels"])
    return result


def run_experiment_004(
    train: pd.DataFrame,
    fold_csv_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run OOF evaluation using saved, provenance-checked folds."""
    required = {"id", "prompt_id", "text", "model"}
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"training data is missing required columns: {sorted(missing)}")
    if train[list(required)].isna().any().any():
        raise ValueError("training data required fields must not contain missing values")
    if train["id"].duplicated().any():
        raise ValueError("training id values must be unique")
    observed_labels = set(train["model"].unique())
    if observed_labels != set(TARGET_LABELS):
        raise ValueError(
            "training labels do not match the official class set; "
            f"missing={sorted(set(TARGET_LABELS) - observed_labels)}, "
            f"unexpected={sorted(observed_labels - set(TARGET_LABELS))}"
        )

    load_kwargs: dict[str, Any] = {}
    if metadata_path is not None:
        load_kwargs["metadata_path"] = metadata_path
    _, folds = load_fold_assignments(fold_csv_path, train, **load_kwargs)
    resolved_metadata_path = (
        Path(metadata_path) if metadata_path is not None else Path(fold_csv_path).with_suffix(".json")
    )
    fold_metadata = json.loads(resolved_metadata_path.read_text(encoding="utf-8"))

    y = train["model"].to_numpy()
    texts = train["text"].astype(str).to_numpy()
    n_rows = len(train)
    label_to_column = {label: index for index, label in enumerate(TARGET_LABELS)}
    oof_predictions = np.full(n_rows, None, dtype=object)
    oof_decision_scores = np.full((n_rows, len(TARGET_LABELS)), np.nan, dtype=np.float64)
    oof_fold = np.full(n_rows, -1, dtype=np.int64)
    fold_results: list[dict[str, Any]] = []
    run_started = time.perf_counter()

    for fold_number, (train_idx, valid_idx) in enumerate(folds):
        train_classes = set(np.unique(y[train_idx]))
        valid_classes = set(np.unique(y[valid_idx]))
        missing_train = [label for label in TARGET_LABELS if label not in train_classes]
        missing_valid = [label for label in TARGET_LABELS if label not in valid_classes]
        if missing_train or missing_valid:
            raise ValueError(
                f"fold {fold_number} is missing official classes: "
                f"training={missing_train}, validation={missing_valid}; stopping "
                "without fitting an incomplete classifier."
            )

        estimator = build_pipeline()
        fold_started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(texts[train_idx], y[train_idx])
        convergence_warnings = [
            str(item.message)
            for item in caught_warnings
            if issubclass(item.category, ConvergenceWarning)
        ]

        classifier = estimator.named_steps["classifier"]
        fitted_classes = list(classifier.classes_)
        if set(fitted_classes) != set(TARGET_LABELS):
            raise ValueError(
                f"fold {fold_number} fitted classifier classes do not match the "
                "official class set"
            )
        fold_predictions = estimator.predict(texts[valid_idx])
        raw_scores = np.asarray(estimator.decision_function(texts[valid_idx]))
        if raw_scores.ndim != 2 or raw_scores.shape != (len(valid_idx), len(fitted_classes)):
            raise ValueError(
                f"fold {fold_number} decision scores have shape {raw_scores.shape}; "
                f"expected {(len(valid_idx), len(fitted_classes))}"
            )
        aligned_scores = np.empty(
            (len(valid_idx), len(TARGET_LABELS)), dtype=np.float64
        )
        for source_column, label in enumerate(fitted_classes):
            aligned_scores[:, label_to_column[label]] = raw_scores[:, source_column]
        if not np.isfinite(aligned_scores).all():
            raise ValueError(f"fold {fold_number} produced non-finite decision scores")
        if np.any(oof_fold[valid_idx] != -1):
            raise ValueError(f"fold {fold_number} would assign an OOF row twice")

        oof_predictions[valid_idx] = fold_predictions
        oof_decision_scores[valid_idx] = aligned_scores
        oof_fold[valid_idx] = fold_number
        fold_metrics = calculate_metrics(
            y[valid_idx], fold_predictions, labels=TARGET_LABELS
        )
        fitted_features = estimator.named_steps["features"].named_transformers
        iterations = _jsonable_n_iter(classifier.n_iter_)
        fold_results.append(
            {
                "fold": fold_number,
                "validation_rows": int(len(valid_idx)),
                "balanced_accuracy": fold_metrics["balanced_accuracy"],
                "macro_f1": fold_metrics["macro_f1"],
                "per_class_recall": fold_metrics["per_class_recall"],
                "confusion_matrix": np.asarray(
                    fold_metrics["confusion_matrix"]
                ).tolist(),
                "vocabulary_size": {
                    "char": len(fitted_features["char"].vocabulary_),
                    "word": len(fitted_features["word"].vocabulary_),
                },
                "n_iter": iterations,
                "converged_without_warning": not bool(convergence_warnings),
                "convergence_warnings": convergence_warnings,
                "execution_seconds": time.perf_counter() - fold_started,
            }
        )

    if np.any(oof_fold < 0) or any(prediction is None for prediction in oof_predictions):
        raise ValueError("OOF generation did not assign exactly one prediction per row")
    if not np.isfinite(oof_decision_scores).all():
        raise ValueError("OOF decision scores contain unassigned or non-finite values")
    if len(np.unique(train["id"].to_numpy())) != n_rows:
        raise ValueError("OOF predictions do not have unique source IDs")

    overall_metrics = calculate_metrics(y, oof_predictions, labels=TARGET_LABELS)
    fold_scores = [item["balanced_accuracy"] for item in fold_results]
    feature_template = build_pipeline().named_steps["features"]
    branch_config = {
        name: _vectorizer_config(vectorizer)
        for name, vectorizer in feature_template.transformer_list
    }
    convergence_folds = [
        item["fold"] for item in fold_results if item["convergence_warnings"]
    ]
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "configuration": {
            "feature_union": {
                "branches": branch_config,
                "transformer_weights": None,
                "output": "sparse concatenation",
            },
            "combined_normalizer": {"norm": "l2"},
            "linear_svc": {
                "C": 1.0,
                "class_weight": "balanced",
                "penalty": "l2",
                "loss": "squared_hinge",
                "dual": True,
                "tol": 1e-4,
                "multi_class": "ovr",
                "fit_intercept": True,
                "intercept_scaling": 1.0,
                "max_iter": 10_000,
                "random_state": 42,
            },
        },
        "validation": {
            "splitter": "StratifiedGroupKFold",
            "n_splits": len(folds),
            "random_state": 42,
            "target_column": "model",
            "grouping_column": "prompt_id",
            "class_order": list(TARGET_LABELS),
            "fold_csv": Path(fold_csv_path).name,
            "metadata_sidecar": resolved_metadata_path.name,
            "fold_csv_sha256": fold_metadata["fold_csv_sha256"],
            "source_data_fingerprint": fold_metadata["source_data_fingerprint"],
        },
        "prediction_scores": {
            "type": "raw uncalibrated LinearSVC decision_function scores",
            "shape": [n_rows, len(TARGET_LABELS)],
            "class_order": list(TARGET_LABELS),
        },
        "fold_metrics": fold_results,
        "mean_fold_balanced_accuracy": float(np.mean(fold_scores)),
        "std_fold_balanced_accuracy_sample": float(np.std(fold_scores, ddof=1)),
        "overall_oof": _to_jsonable_metrics(overall_metrics),
        "convergence": {
            "warning_folds": convergence_folds,
            "warning_count": sum(len(item["convergence_warnings"]) for item in fold_results),
        },
        "execution_seconds": time.perf_counter() - run_started,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    oof = pd.DataFrame(
        {
            "id": train["id"].to_numpy(),
            "prompt_id": train["prompt_id"].to_numpy(),
            "fold": oof_fold,
            "y_true": y,
            "y_pred": oof_predictions,
        }
    )
    for column, label in enumerate(TARGET_LABELS):
        oof[f"decision__{label}"] = oof_decision_scores[:, column]
    return oof, summary


def save_experiment_artifacts(
    oof: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save OOF predictions/decision scores and metrics under the output directory."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    oof_path = destination / "oof_predictions.csv"
    metrics_path = destination / "metrics.json"
    oof.to_csv(oof_path, index=False)
    metrics_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return oof_path, metrics_path
