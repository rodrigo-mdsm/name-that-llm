"""EXP-008: rerun the EXP-005 text candidate and EXP-007 with canonical folds."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning

from name_that_llm.experiment_005 import CONFIGS, build_pipeline as build_text_pipeline, config_metadata
from name_that_llm.experiment_007 import build_pipeline as build_stylometry_pipeline
from name_that_llm.stylometry import FEATURE_NAMES
from name_that_llm.validation import TARGET_LABELS, calculate_metrics, load_fold_assignments

EXPERIMENT_ID = "EXP-008"
TEXT_CONFIGURATION = "word_min_df_1"


class _RssSampler:
    """Sample this process's RSS while the paired OOF run is fitting models."""

    def __init__(self, interval_seconds: float = 0.1) -> None:
        self.interval_seconds = interval_seconds
        self.process = psutil.Process(os.getpid())
        self.stop_event = threading.Event()
        self.peak_rss = 0
        self.samples = 0
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
                self.samples += 1
            except psutil.Error:
                pass
            self.stop_event.wait(self.interval_seconds)

    def __enter__(self) -> "_RssSampler":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_event.set()
        self.thread.join()
        try:
            self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            self.samples += 1
        except psutil.Error:
            pass


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_train(train: pd.DataFrame) -> None:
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


def _summarize(y: np.ndarray, predictions: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    overall = calculate_metrics(y, predictions, labels=TARGET_LABELS)
    per_fold = []
    for fold in range(5):
        mask = folds == fold
        metric = calculate_metrics(y[mask], predictions[mask], labels=TARGET_LABELS)
        per_fold.append(
            {
                "fold": fold,
                "validation_rows": int(mask.sum()),
                "balanced_accuracy": metric["balanced_accuracy"],
                "macro_f1": metric["macro_f1"],
                "per_class_recall": metric["per_class_recall"],
                "confusion_matrix": np.asarray(metric["confusion_matrix"]).tolist(),
            }
        )
    fold_scores = [item["balanced_accuracy"] for item in per_fold]
    matrix = np.asarray(overall["confusion_matrix"])
    confusions = [
        {
            "true_label": TARGET_LABELS[row],
            "predicted_label": TARGET_LABELS[column],
            "count": int(matrix[row, column]),
        }
        for row in range(len(TARGET_LABELS))
        for column in range(len(TARGET_LABELS))
        if row != column and matrix[row, column] > 0
    ]
    confusions.sort(key=lambda item: item["count"], reverse=True)
    return {
        "fold_metrics": per_fold,
        "fold_balanced_accuracy": fold_scores,
        "mean_fold_balanced_accuracy": float(np.mean(fold_scores)),
        "std_fold_balanced_accuracy_sample": float(np.std(fold_scores, ddof=1)),
        "overall_oof": {
            **overall,
            "confusion_matrix": matrix.tolist(),
            "labels": list(overall["labels"]),
        },
        "largest_oof_confusions": confusions[:10],
    }


def run_experiment_008(
    train: pd.DataFrame,
    fold_csv_path: str | Path,
    *,
    metadata_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run both fixed configurations from scratch on the saved canonical folds."""
    _validate_train(train)
    fold_path = Path(fold_csv_path)
    fold_hash_before = _sha256_file(fold_path)
    load_kwargs = {"metadata_path": metadata_path} if metadata_path is not None else {}
    assignments, split_pairs = load_fold_assignments(fold_path, train, **load_kwargs)
    sidecar = Path(metadata_path) if metadata_path else fold_path.with_suffix(".json")
    provenance = json.loads(sidecar.read_text(encoding="utf-8"))
    fold_ids = assignments.sort_values("row_index", kind="stable")["fold"].to_numpy()

    y = train["model"].to_numpy()
    texts = train["text"].astype(str).to_numpy()
    n_rows = len(train)
    candidates = {
        "text_only": {
            "builder": lambda: build_text_pipeline(CONFIGS[TEXT_CONFIGURATION]),
            "predictions": np.full(n_rows, None, dtype=object),
            "scores": np.full((n_rows, len(TARGET_LABELS)), np.nan, dtype=np.float64),
            "folds": np.full(n_rows, -1, dtype=np.int64),
            "fold_metrics": [],
        },
        "text_plus_stylometry": {
            "builder": build_stylometry_pipeline,
            "predictions": np.full(n_rows, None, dtype=object),
            "scores": np.full((n_rows, len(TARGET_LABELS)), np.nan, dtype=np.float64),
            "folds": np.full(n_rows, -1, dtype=np.int64),
            "fold_metrics": [],
        },
    }
    class_column = {label: index for index, label in enumerate(TARGET_LABELS)}
    candidate_seconds = {name: 0.0 for name in candidates}
    evaluation_started = time.perf_counter()

    with _RssSampler() as sampler:
        for fold_number, (train_idx, valid_idx) in enumerate(split_pairs):
            if not np.array_equal(fold_ids[valid_idx], np.full(len(valid_idx), fold_number)):
                raise ValueError(f"fold {fold_number} validation rows do not align to assignments")
            for partition_name, indices in (("training", train_idx), ("validation", valid_idx)):
                missing = [label for label in TARGET_LABELS if label not in set(y[indices])]
                if missing:
                    raise ValueError(
                        f"fold {fold_number} {partition_name} is missing labels: {missing}"
                    )
            if set(train["prompt_id"].iloc[train_idx]) & set(train["prompt_id"].iloc[valid_idx]):
                raise ValueError(f"fold {fold_number} has prompt overlap")

            for name, candidate in candidates.items():
                started = time.perf_counter()
                estimator = candidate["builder"]()
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always", ConvergenceWarning)
                    estimator.fit(texts[train_idx], y[train_idx])
                fit_warnings = [
                    str(item.message)
                    for item in captured
                    if issubclass(item.category, ConvergenceWarning)
                ]
                classifier = estimator.named_steps["classifier"]
                classes = list(classifier.classes_)
                if set(classes) != set(TARGET_LABELS):
                    raise ValueError(f"fold {fold_number} {name} class set is incomplete")
                predicted = estimator.predict(texts[valid_idx])
                raw_scores = np.asarray(estimator.decision_function(texts[valid_idx]))
                if raw_scores.shape != (len(valid_idx), len(classes)):
                    raise ValueError(f"fold {fold_number} {name} score dimensions are invalid")
                aligned = np.empty((len(valid_idx), len(TARGET_LABELS)), dtype=np.float64)
                for source_col, label in enumerate(classes):
                    aligned[:, class_column[label]] = raw_scores[:, source_col]
                if not np.isfinite(aligned).all():
                    raise ValueError(f"fold {fold_number} {name} has non-finite scores")
                if np.any(candidate["folds"][valid_idx] != -1):
                    raise ValueError(f"fold {fold_number} {name} assigns an OOF row twice")
                candidate["predictions"][valid_idx] = predicted
                candidate["scores"][valid_idx] = aligned
                candidate["folds"][valid_idx] = fold_number
                elapsed = time.perf_counter() - started
                candidate_seconds[name] += elapsed
                metric = calculate_metrics(y[valid_idx], predicted, labels=TARGET_LABELS)
                fold_result = {
                    "fold": fold_number,
                    "execution_seconds": elapsed,
                    "convergence_warnings": fit_warnings,
                    "n_iter": np.asarray(classifier.n_iter_).astype(int).tolist(),
                    "validation_balanced_accuracy": metric["balanced_accuracy"],
                }
                if name == "text_plus_stylometry":
                    sty_pipe = dict(estimator.named_steps["features"].transformer_list)["stylometry"]
                    fold_result["stylometry_scaler_mean"] = sty_pipe.named_steps["scale"].mean_.astype(float).tolist()
                    fold_result["stylometry_scaler_scale"] = sty_pipe.named_steps["scale"].scale_.astype(float).tolist()
                candidate["fold_metrics"].append(fold_result)

    evaluation_seconds = time.perf_counter() - evaluation_started
    if _sha256_file(fold_path) != fold_hash_before:
        raise ValueError("saved canonical fold file changed during EXP-008")
    for name, candidate in candidates.items():
        if np.any(candidate["folds"] < 0) or any(value is None for value in candidate["predictions"]):
            raise ValueError(f"{name} did not produce exactly one OOF prediction per row")
        if not np.array_equal(candidate["folds"], fold_ids):
            raise ValueError(f"{name} OOF fold assignments differ from the saved folds")
        if not np.isfinite(candidate["scores"]).all():
            raise ValueError(f"{name} has incomplete or non-finite OOF scores")
        if not set(candidate["predictions"]).issubset(set(TARGET_LABELS)):
            raise ValueError(f"{name} predicted a label outside the official set")

    y_pred_text = candidates["text_only"]["predictions"]
    y_pred_sty = candidates["text_plus_stylometry"]["predictions"]
    text_summary = _summarize(y, y_pred_text, fold_ids)
    sty_summary = _summarize(y, y_pred_sty, fold_ids)
    fold_delta = [
        sty_summary["fold_balanced_accuracy"][fold]
        - text_summary["fold_balanced_accuracy"][fold]
        for fold in range(5)
    ]
    errors_text = y_pred_text != y
    errors_sty = y_pred_sty != y
    corrected = errors_text & ~errors_sty
    regressed = ~errors_text & errors_sty
    mean_delta = sty_summary["mean_fold_balanced_accuracy"] - text_summary["mean_fold_balanced_accuracy"]
    pooled_delta = sty_summary["overall_oof"]["balanced_accuracy"] - text_summary["overall_oof"]["balanced_accuracy"]

    metrics: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "status": "completed",
        "hypothesis": "Adding the same 30 stylometric features used in EXP-007 improves the EXP-005 word_min_df_1 text-only candidate on the canonical saved prompt-grouped folds.",
        "comparison": {
            "text_only": "EXP-005 word_min_df_1 configuration, rerun in this experiment",
            "text_plus_stylometry": "Exact EXP-007 configuration, rerun in this experiment",
            "paired_fold_balanced_accuracy_delta_stylometry_minus_text": fold_delta,
            "mean_fold_balanced_accuracy_delta": mean_delta,
            "pooled_oof_balanced_accuracy_delta": pooled_delta,
            "pooled_oof_macro_f1_delta": sty_summary["overall_oof"]["macro_f1"] - text_summary["overall_oof"]["macro_f1"],
            "folds_improved": int(sum(delta > 0 for delta in fold_delta)),
            "rows_corrected_from_text_only_errors": int(corrected.sum()),
            "text_only_correct_rows_regressed": int(regressed.sum()),
            "per_class_recall_delta": {
                label: sty_summary["overall_oof"]["per_class_recall"][label]
                - text_summary["overall_oof"]["per_class_recall"][label]
                for label in TARGET_LABELS
            },
        },
        "candidates": {
            "text_only": {
                "configuration": config_metadata(CONFIGS[TEXT_CONFIGURATION]),
                **text_summary,
                "execution_seconds": candidate_seconds["text_only"],
                "fold_execution": candidates["text_only"]["fold_metrics"],
                "convergence_warning_count": sum(len(item["convergence_warnings"]) for item in candidates["text_only"]["fold_metrics"]),
            },
            "text_plus_stylometry": {
                "configuration": {
                    "selected_exp005_configuration": config_metadata(CONFIGS[TEXT_CONFIGURATION]),
                    "stylometry_features": list(FEATURE_NAMES),
                    "stylometry_preprocessing": "extract fixed features, fit StandardScaler within each fold's training partition, row-normalize, convert to CSR; sparse union then row L2-normalize",
                    "implementation": "name_that_llm.experiment_007.build_pipeline",
                },
                **sty_summary,
                "execution_seconds": candidate_seconds["text_plus_stylometry"],
                "fold_execution": candidates["text_plus_stylometry"]["fold_metrics"],
                "convergence_warning_count": sum(len(item["convergence_warnings"]) for item in candidates["text_plus_stylometry"]["fold_metrics"]),
            },
        },
        "validation": {
            "splitter": provenance["splitter"]["name"],
            "n_splits": provenance["splitter"]["n_splits"],
            "random_state": provenance["splitter"]["random_state"],
            "target_column": "model",
            "grouping_column": "prompt_id",
            "class_order": list(TARGET_LABELS),
            "fold_csv": fold_path.name,
            "fold_csv_sha256": fold_hash_before,
            "source_data_fingerprint": provenance["source_data_fingerprint"],
            "group_overlap_by_fold": [0 for _ in split_pairs],
        },
        "prediction_scores": {
            "type": "uncalibrated LinearSVC decision_function scores",
            "class_order": list(TARGET_LABELS),
        },
        "runtime": {
            "evaluation_seconds": evaluation_seconds,
            "text_only_seconds": candidate_seconds["text_only"],
            "text_plus_stylometry_seconds": candidate_seconds["text_plus_stylometry"],
            "scope": "Fold model fits, validation predictions, and OOF metric calculation; excludes input loading and artifact serialization.",
        },
        "memory_measurement": {
            "method": "sampled current-process RSS every 0.1 seconds while fitting and predicting",
            "peak_rss_bytes": sampler.peak_rss,
            "peak_rss_mib": sampler.peak_rss / (1024**2),
            "sample_count": sampler.samples,
            "limitation": "Sampling can miss brief peaks; this is process RSS, not total system memory or process-tree working set.",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "psutil": psutil.__version__,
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
            "fold": fold_ids,
            "y_true": y,
            "text_only_y_pred": y_pred_text,
            "text_plus_stylometry_y_pred": y_pred_sty,
        }
    )
    for index, label in enumerate(TARGET_LABELS):
        oof[f"text_only_decision__{label}"] = candidates["text_only"]["scores"][:, index]
        oof[f"text_plus_stylometry_decision__{label}"] = candidates["text_plus_stylometry"]["scores"][:, index]
    return oof, metrics


def save_artifacts(oof: pd.DataFrame, metrics: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    oof_path = destination / "oof_predictions.csv"
    metrics_path = destination / "metrics.json"
    oof.to_csv(oof_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return oof_path, metrics_path
