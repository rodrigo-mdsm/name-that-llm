"""Experiment 003: combined character and word TF-IDF + Logistic Regression."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer

from name_that_llm.validation import (
    TARGET_LABELS,
    calculate_metrics,
    load_fold_assignments,
)

EXPERIMENT_ID = "EXP-003"


def build_pipeline() -> Pipeline:
    """Build sparse, equally weighted character and word TF-IDF branches."""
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
                LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    solver="lbfgs",
                    class_weight="balanced",
                ),
            ),
        ]
    )


def _to_jsonable_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    result = dict(metrics)
    result["confusion_matrix"] = np.asarray(result["confusion_matrix"]).tolist()
    result["labels"] = list(result["labels"])
    return result


def _vectorizer_config(vectorizer: TfidfVectorizer) -> dict[str, Any]:
    """Return the effective configuration, including default word tokenization."""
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


def run_experiment_003(
    train: pd.DataFrame,
    fold_csv_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run OOF evaluation using the saved, provenance-checked folds."""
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

    y = train["model"].to_numpy()
    texts = train["text"].astype(str).to_numpy()
    n_rows = len(train)
    label_to_column = {label: index for index, label in enumerate(TARGET_LABELS)}
    oof_predictions = np.full(n_rows, None, dtype=object)
    oof_probabilities = np.full((n_rows, len(TARGET_LABELS)), np.nan, dtype=np.float64)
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
        estimator.fit(texts[train_idx], y[train_idx])
        fold_predictions = estimator.predict(texts[valid_idx])
        classifier = estimator.named_steps["classifier"]
        fitted_classes = list(classifier.classes_)
        if set(fitted_classes) != set(TARGET_LABELS):
            raise ValueError(
                f"fold {fold_number} fitted classifier classes do not match the "
                "official class set"
            )

        raw_probabilities = estimator.predict_proba(texts[valid_idx])
        aligned_probabilities = np.zeros(
            (len(valid_idx), len(TARGET_LABELS)), dtype=np.float64
        )
        for source_column, label in enumerate(fitted_classes):
            aligned_probabilities[:, label_to_column[label]] = raw_probabilities[
                :, source_column
            ]
        if not np.isfinite(aligned_probabilities).all():
            raise ValueError(f"fold {fold_number} produced non-finite probabilities")
        if not np.allclose(aligned_probabilities.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError(f"fold {fold_number} probabilities do not sum to one")
        if np.any(oof_fold[valid_idx] != -1):
            raise ValueError(f"fold {fold_number} would assign an OOF row twice")

        oof_predictions[valid_idx] = fold_predictions
        oof_probabilities[valid_idx] = aligned_probabilities
        oof_fold[valid_idx] = fold_number
        fold_metrics = calculate_metrics(
            y[valid_idx], fold_predictions, labels=TARGET_LABELS
        )
        fitted_features = estimator.named_steps["features"].named_transformers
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
                "execution_seconds": time.perf_counter() - fold_started,
            }
        )

    if np.any(oof_fold < 0) or any(prediction is None for prediction in oof_predictions):
        raise ValueError("OOF generation did not assign exactly one prediction per row")
    if not np.isfinite(oof_probabilities).all():
        raise ValueError("OOF probabilities contain unassigned or non-finite values")
    if len(np.unique(train["id"].to_numpy())) != n_rows:
        raise ValueError("OOF predictions do not have unique source IDs")

    overall_metrics = calculate_metrics(y, oof_predictions, labels=TARGET_LABELS)
    fold_scores = [item["balanced_accuracy"] for item in fold_results]
    fitted_template = build_pipeline()
    feature_template = fitted_template.named_steps["features"]
    config = {
        name: _vectorizer_config(vectorizer)
        for name, vectorizer in feature_template.transformer_list
    }
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "configuration": {
            "feature_union": {
                "branches": config,
                "transformer_weights": None,
                "output": "sparse concatenation",
            },
            "combined_normalizer": {"norm": "l2"},
            "logistic_regression": {
                "C": 1.0,
                "max_iter": 2000,
                "solver": "lbfgs",
                "class_weight": "balanced",
            },
        },
        "validation": {
            "splitter": "StratifiedGroupKFold",
            "n_splits": len(folds),
            "random_state": 42,
            "target_column": "model",
            "grouping_column": "prompt_id",
            "class_order": list(TARGET_LABELS),
        },
        "fold_metrics": fold_results,
        "mean_fold_balanced_accuracy": float(np.mean(fold_scores)),
        "std_fold_balanced_accuracy_sample": float(np.std(fold_scores, ddof=1)),
        "overall_oof": _to_jsonable_metrics(overall_metrics),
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
        oof[f"prob__{label}"] = oof_probabilities[:, column]
    return oof, summary


def save_experiment_artifacts(
    oof: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Save OOF rows and metrics under the requested experiment directory."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    oof_path = destination / "oof_predictions.csv"
    metrics_path = destination / "metrics.json"
    oof.to_csv(oof_path, index=False)
    metrics_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return oof_path, metrics_path
