"""EXP-006: numeric stylometric features with balanced Logistic Regression."""

from __future__ import annotations

import hashlib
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from name_that_llm.stylometry import FEATURE_NAMES, extract_feature_matrix
from name_that_llm.validation import (
    TARGET_LABELS,
    calculate_metrics,
    load_fold_assignments,
)

EXPERIMENT_ID = "EXP-006"


def build_pipeline() -> Pipeline:
    """Build the specified fold-local scaler and Logistic Regression model."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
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


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        **metrics,
        "confusion_matrix": np.asarray(metrics["confusion_matrix"]).tolist(),
        "labels": list(metrics["labels"]),
    }


def run_experiment_006(
    train: pd.DataFrame,
    fold_csv_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate OOF predictions on the saved, provenance-checked folds."""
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

    labels = train["model"].to_numpy()
    # This pure transform receives passage text only; no IDs, groups, or labels.
    evaluation_started = time.perf_counter()
    feature_matrix = extract_feature_matrix(train["text"].astype(str).to_numpy())
    if feature_matrix.shape != (len(train), len(FEATURE_NAMES)):
        raise ValueError(
            "stylometric feature matrix has unexpected dimensions: "
            f"{feature_matrix.shape}"
        )
    if len(FEATURE_NAMES) != 30:
        raise ValueError(f"expected 30 stylometric features, found {len(FEATURE_NAMES)}")
    if not np.isfinite(feature_matrix).all():
        raise ValueError("stylometric feature matrix contains non-finite values")

    n_rows = len(train)
    label_to_column = {label: index for index, label in enumerate(TARGET_LABELS)}
    predictions = np.full(n_rows, None, dtype=object)
    probabilities = np.full((n_rows, len(TARGET_LABELS)), np.nan, dtype=np.float64)
    oof_fold = np.full(n_rows, -1, dtype=np.int64)
    fold_results: list[dict[str, Any]] = []

    for fold_number, (train_idx, valid_idx) in enumerate(folds):
        train_classes = set(np.unique(labels[train_idx]))
        valid_classes = set(np.unique(labels[valid_idx]))
        if train_classes != set(TARGET_LABELS) or valid_classes != set(TARGET_LABELS):
            raise ValueError(f"fold {fold_number} does not represent all 18 classes")

        estimator = build_pipeline()
        fold_started = time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(feature_matrix[train_idx], labels[train_idx])
        convergence_warnings = [
            str(item.message)
            for item in captured
            if issubclass(item.category, ConvergenceWarning)
        ]
        classifier = estimator.named_steps["classifier"]
        classes = list(classifier.classes_)
        if set(classes) != set(TARGET_LABELS):
            raise ValueError(f"fold {fold_number} classifier classes are incomplete")

        fold_predictions = estimator.predict(feature_matrix[valid_idx])
        raw_probabilities = estimator.predict_proba(feature_matrix[valid_idx])
        aligned = np.zeros((len(valid_idx), len(TARGET_LABELS)), dtype=np.float64)
        for source_column, label in enumerate(classes):
            aligned[:, label_to_column[label]] = raw_probabilities[:, source_column]
        if not np.isfinite(aligned).all():
            raise ValueError(f"fold {fold_number} produced non-finite probabilities")
        if not np.allclose(aligned.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError(f"fold {fold_number} probabilities do not sum to one")
        if np.any(oof_fold[valid_idx] != -1):
            raise ValueError(f"fold {fold_number} assigns an OOF row more than once")

        predictions[valid_idx] = fold_predictions
        probabilities[valid_idx] = aligned
        oof_fold[valid_idx] = fold_number
        metrics = calculate_metrics(labels[valid_idx], fold_predictions, labels=TARGET_LABELS)
        fold_results.append(
            {
                "fold": fold_number,
                "validation_rows": int(len(valid_idx)),
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "per_class_recall": metrics["per_class_recall"],
                "confusion_matrix": np.asarray(metrics["confusion_matrix"]).tolist(),
                "n_iter": np.asarray(classifier.n_iter_).astype(int).tolist(),
                "convergence_warnings": convergence_warnings,
                "execution_seconds": time.perf_counter() - fold_started,
            }
        )

    if np.any(oof_fold < 0) or any(prediction is None for prediction in predictions):
        raise ValueError("OOF generation did not assign exactly one prediction per row")
    if not np.isfinite(probabilities).all():
        raise ValueError("OOF probabilities contain unassigned or non-finite values")
    if not set(predictions).issubset(set(TARGET_LABELS)):
        raise ValueError("OOF predictions contain labels outside the official class set")
    expected_folds = assignments.sort_values("row_index", kind="stable")[
        "fold"
    ].to_numpy()
    if not np.array_equal(oof_fold, expected_folds):
        raise ValueError("OOF fold assignments differ from the persisted assignments")
    if _sha256_file(fold_path) != fold_hash_before:
        raise ValueError("canonical fold CSV changed during experiment execution")

    overall = calculate_metrics(labels, predictions, labels=TARGET_LABELS)
    fold_scores = [item["balanced_accuracy"] for item in fold_results]
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "configuration": {
            "feature_extractor": "name_that_llm.stylometry.extract_feature_matrix",
            "feature_count": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "feature_dtype": str(feature_matrix.dtype),
            "feature_source": "text column only",
            "standard_scaler": {"with_mean": True, "with_std": True},
            "logistic_regression": {
                "C": 1.0,
                "max_iter": 2000,
                "solver": "lbfgs",
                "class_weight": "balanced",
            },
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
            "type": "LogisticRegression predict_proba",
            "shape": [n_rows, len(TARGET_LABELS)],
            "class_order": list(TARGET_LABELS),
        },
        "fold_metrics": fold_results,
        "mean_fold_balanced_accuracy": float(np.mean(fold_scores)),
        "std_fold_balanced_accuracy_sample": float(np.std(fold_scores, ddof=1)),
        "overall_oof": _jsonable_metrics(overall),
        "convergence": {
            "warning_count": sum(len(item["convergence_warnings"]) for item in fold_results),
            "warning_folds": [
                item["fold"] for item in fold_results if item["convergence_warnings"]
            ],
        },
        "evaluation_seconds": time.perf_counter() - evaluation_started,
        "memory_measurement": None,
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
            "y_true": labels,
            "y_pred": predictions,
        }
    )
    for index, label in enumerate(TARGET_LABELS):
        oof[f"prob__{label}"] = probabilities[:, index]
    return oof, summary


def save_artifacts(
    oof: pd.DataFrame, metrics: dict[str, Any], output_dir: str | Path
) -> tuple[Path, Path]:
    """Save OOF predictions and measured metrics using experiment conventions."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    oof_path = destination / "oof_predictions.csv"
    metrics_path = destination / "metrics.json"
    oof.to_csv(oof_path, index=False)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return oof_path, metrics_path
