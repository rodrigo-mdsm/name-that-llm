"""Controlled TF-IDF and LinearSVC ablations (EXP-005)."""

from __future__ import annotations

import json
import platform
import time
import warnings
from dataclasses import asdict, dataclass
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

EXPERIMENT_ID = "EXP-005"


@dataclass(frozen=True)
class ExperimentConfig:
    """A named configuration; all defaults match the EXP-004 reference."""

    name: str
    c: float = 1.0
    char_ngram_range: tuple[int, int] = (2, 5)
    word_ngram_range: tuple[int, int] = (1, 2)
    word_min_df: int = 2
    char_max_features: int | None = None
    class_weight: str | None = "balanced"


CONFIGS: dict[str, ExperimentConfig] = {
    "ref_exp004": ExperimentConfig(name="ref_exp004"),
    "svc_c_0p1": ExperimentConfig(name="svc_c_0p1", c=0.1),
    "svc_c_10": ExperimentConfig(name="svc_c_10", c=10.0),
    "char_ngram_2_4": ExperimentConfig(
        name="char_ngram_2_4", char_ngram_range=(2, 4)
    ),
    "char_ngram_3_5": ExperimentConfig(
        name="char_ngram_3_5", char_ngram_range=(3, 5)
    ),
    "word_ngram_1_1": ExperimentConfig(
        name="word_ngram_1_1", word_ngram_range=(1, 1)
    ),
    "word_min_df_1": ExperimentConfig(name="word_min_df_1", word_min_df=1),
    "word_min_df_3": ExperimentConfig(name="word_min_df_3", word_min_df=3),
    "char_max_features_100k": ExperimentConfig(
        name="char_max_features_100k", char_max_features=100_000
    ),
    "svc_unweighted": ExperimentConfig(
        name="svc_unweighted", class_weight=None
    ),
}

CONFIG_ORDER = tuple(CONFIGS)
REFERENCE_CONFIG = "ref_exp004"


def config_metadata(config: ExperimentConfig) -> dict[str, Any]:
    """Return explicit and effective settings for the named candidate."""
    values = asdict(config)
    values["char_ngram_range"] = list(config.char_ngram_range)
    values["word_ngram_range"] = list(config.word_ngram_range)
    return {
        "configuration_id": config.name,
        "changed_factor": _changed_factor(config),
        "character_tfidf": {
            "analyzer": "char",
            "ngram_range": values["char_ngram_range"],
            "lowercase": False,
            "strip_accents": None,
            "sublinear_tf": True,
            "norm": "l2",
            "min_df": 1,
            "max_features": config.char_max_features,
            "sparse_output": True,
        },
        "word_tfidf": {
            "analyzer": "word",
            "ngram_range": values["word_ngram_range"],
            "lowercase": False,
            "strip_accents": None,
            "tokenizer": "scikit-learn default",
            "token_pattern": TfidfVectorizer().token_pattern,
            "min_df": config.word_min_df,
            "max_features": None,
            "sublinear_tf": True,
            "norm": "l2",
            "sparse_output": True,
        },
        "feature_union": {
            "transformer_weights": None,
            "output": "sparse concatenation",
        },
        "combined_normalizer": {"norm": "l2"},
        "linear_svc": {
            "C": config.c,
            "class_weight": config.class_weight,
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
    }


def _changed_factor(config: ExperimentConfig) -> str:
    if config.name == REFERENCE_CONFIG:
        return "none; exact EXP-004 reference"
    changes = []
    if config.c != 1.0:
        changes.append("LinearSVC.C")
    if config.char_ngram_range != (2, 5):
        changes.append("character ngram_range")
    if config.word_ngram_range != (1, 2):
        changes.append("word ngram_range")
    if config.word_min_df != 2:
        changes.append("word min_df")
    if config.char_max_features is not None:
        changes.append("character max_features")
    if config.class_weight is None:
        changes.append("LinearSVC.class_weight")
    if len(changes) != 1:
        raise ValueError(f"configuration {config.name} must change exactly one factor")
    return changes[0]


def build_pipeline(config: ExperimentConfig) -> Pipeline:
    """Build a fresh, sparse feature pipeline for one controlled configuration."""
    if config.name not in CONFIGS or CONFIGS[config.name] != config:
        raise ValueError(f"unknown or modified EXP-005 configuration: {config.name}")
    features = FeatureUnion(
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


def run_configuration(
    train: pd.DataFrame,
    fold_csv_path: str | Path,
    config: ExperimentConfig,
    *,
    metadata_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate one named configuration on the canonical persisted folds."""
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

    load_kwargs: dict[str, Any] = {}
    if metadata_path is not None:
        load_kwargs["metadata_path"] = metadata_path
    assignments, folds = load_fold_assignments(fold_csv_path, train, **load_kwargs)
    resolved_metadata = (
        Path(metadata_path)
        if metadata_path is not None
        else Path(fold_csv_path).with_suffix(".json")
    )
    provenance = json.loads(resolved_metadata.read_text(encoding="utf-8"))

    y = train["model"].to_numpy()
    texts = train["text"].astype(str).to_numpy()
    n_rows = len(train)
    class_column = {label: index for index, label in enumerate(TARGET_LABELS)}
    predictions = np.full(n_rows, None, dtype=object)
    scores = np.full((n_rows, len(TARGET_LABELS)), np.nan, dtype=np.float64)
    oof_folds = np.full(n_rows, -1, dtype=np.int64)
    fold_metrics: list[dict[str, Any]] = []
    evaluation_started = time.perf_counter()

    for fold_number, (train_idx, valid_idx) in enumerate(folds):
        for part, indices in (("training", train_idx), ("validation", valid_idx)):
            missing_labels = [
                label for label in TARGET_LABELS if label not in set(y[indices])
            ]
            if missing_labels:
                raise ValueError(
                    f"fold {fold_number} {part} partition is missing classes: "
                    f"{missing_labels}"
                )

        estimator = build_pipeline(config)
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
        classes = list(classifier.classes_)
        if set(classes) != set(TARGET_LABELS):
            raise ValueError(f"fold {fold_number} classifier class set is incomplete")
        fold_predictions = estimator.predict(texts[valid_idx])
        raw_scores = np.asarray(estimator.decision_function(texts[valid_idx]))
        if raw_scores.shape != (len(valid_idx), len(classes)):
            raise ValueError(
                f"fold {fold_number} decision-score shape mismatch: {raw_scores.shape}"
            )
        aligned_scores = np.empty((len(valid_idx), len(TARGET_LABELS)), dtype=float)
        for source_col, label in enumerate(classes):
            aligned_scores[:, class_column[label]] = raw_scores[:, source_col]
        if not np.isfinite(aligned_scores).all():
            raise ValueError(f"fold {fold_number} contains non-finite decision scores")
        if np.any(oof_folds[valid_idx] != -1):
            raise ValueError(f"fold {fold_number} assigns an OOF row more than once")

        predictions[valid_idx] = fold_predictions
        scores[valid_idx] = aligned_scores
        oof_folds[valid_idx] = fold_number
        metric = calculate_metrics(y[valid_idx], fold_predictions, labels=TARGET_LABELS)
        fitted = estimator.named_steps["features"].named_transformers
        n_iter_array = np.asarray(classifier.n_iter_)
        n_iter: int | list[int] = (
            int(n_iter_array)
            if n_iter_array.ndim == 0
            else n_iter_array.astype(np.int64).tolist()
        )
        fold_metrics.append(
            {
                "fold": fold_number,
                "validation_rows": int(len(valid_idx)),
                "balanced_accuracy": metric["balanced_accuracy"],
                "macro_f1": metric["macro_f1"],
                "per_class_recall": metric["per_class_recall"],
                "confusion_matrix": np.asarray(metric["confusion_matrix"]).tolist(),
                "vocabulary_size": {
                    "char": len(fitted["char"].vocabulary_),
                    "word": len(fitted["word"].vocabulary_),
                },
                "n_iter": n_iter,
                "convergence_warnings": convergence_warnings,
                "execution_seconds": time.perf_counter() - fold_started,
            }
        )

    if np.any(oof_folds < 0) or any(value is None for value in predictions):
        raise ValueError("OOF generation did not assign exactly one prediction per row")
    if not np.isfinite(scores).all():
        raise ValueError("OOF decision scores contain non-finite or unassigned values")
    if not set(predictions).issubset(set(TARGET_LABELS)):
        raise ValueError("OOF predictions contain labels outside the official class set")
    if not np.array_equal(oof_folds, assignments.sort_values("row_index").fold.to_numpy()):
        raise ValueError("OOF fold assignments no longer match the persisted source rows")

    overall = calculate_metrics(y, predictions, labels=TARGET_LABELS)
    fold_ba = [item["balanced_accuracy"] for item in fold_metrics]
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "configuration": config_metadata(config),
        "validation": {
            "splitter": "StratifiedGroupKFold",
            "n_splits": 5,
            "random_state": 42,
            "target_column": "model",
            "grouping_column": "prompt_id",
            "class_order": list(TARGET_LABELS),
            "fold_csv": Path(fold_csv_path).name,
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
        },
    }
    oof = pd.DataFrame(
        {
            "id": train["id"].to_numpy(),
            "prompt_id": train["prompt_id"].to_numpy(),
            "fold": oof_folds,
            "y_true": y,
            "y_pred": predictions,
        }
    )
    for index, label in enumerate(TARGET_LABELS):
        oof[f"decision__{label}"] = scores[:, index]
    return oof, summary


def save_artifacts(
    oof: pd.DataFrame, metrics: dict[str, Any], output_dir: str | Path
) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    oof_path = destination / "oof_predictions.csv"
    metrics_path = destination / "metrics.json"
    oof.to_csv(oof_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return oof_path, metrics_path


def configuration(name: str) -> ExperimentConfig:
    try:
        return CONFIGS[name]
    except KeyError as error:
        raise ValueError(f"unknown EXP-005 configuration: {name}") from error
