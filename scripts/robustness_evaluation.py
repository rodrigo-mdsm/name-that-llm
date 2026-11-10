"""EXP-009: compare text-only and stylometry pipelines across fixed split seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm.experiment_005 import (  # noqa: E402
    CONFIGS,
    build_pipeline as build_text_pipeline,
    config_metadata,
)
from name_that_llm.experiment_007 import build_pipeline as build_stylometry_pipeline  # noqa: E402
from name_that_llm.stylometry import FEATURE_NAMES  # noqa: E402
from name_that_llm.validation import (  # noqa: E402
    TARGET_LABELS,
    build_fold_assignments,
    calculate_metrics,
    load_fold_assignments,
    save_fold_assignments,
    source_data_fingerprint,
    validate_fold_metadata,
    write_fold_metadata,
)

EXPERIMENT_ID = "EXP-009"
N_SPLITS = 5
SEEDS = (7, 21, 84, 123, 2026)
TEXT_CONFIGURATION = "word_min_df_1"


class RssSampler:
    """Sample current-process RSS during model fitting and prediction."""

    def __init__(self, interval_seconds: float = 0.1) -> None:
        self.interval_seconds = interval_seconds
        self.process = psutil.Process(os.getpid())
        self.stop_event = threading.Event()
        self.peak_rss = 0
        self.sample_count = 0
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.is_set():
            try:
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
                self.sample_count += 1
            except psutil.Error:
                pass
            self.stop_event.wait(self.interval_seconds)

    def __enter__(self) -> "RssSampler":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_event.set()
        self.thread.join()
        try:
            self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            self.sample_count += 1
        except psutil.Error:
            pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_for_record(path: Path) -> str:
    """Return a repo-relative path when possible, otherwise an absolute path."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def source_code_provenance() -> dict[str, Any]:
    """Bind a run to the runner and model/preprocessing source files."""
    source_paths = {
        "robustness_evaluation.py": Path(__file__).resolve(),
        "experiment_005.py": REPO_ROOT / "src" / "name_that_llm" / "experiment_005.py",
        "experiment_007.py": REPO_ROOT / "src" / "name_that_llm" / "experiment_007.py",
        "stylometry.py": REPO_ROOT / "src" / "name_that_llm" / "stylometry.py",
        "validation.py": REPO_ROOT / "src" / "name_that_llm" / "validation.py",
    }
    try:
        commit = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
        status = None
    return {
        "git_commit": commit,
        "working_tree_clean": None if status is None else not bool(status),
        "source_sha256": {
            name: sha256_file(path) for name, path in source_paths.items()
        },
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def validate_training_frame(train: pd.DataFrame) -> None:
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


def prepare_seed_folds(
    train: pd.DataFrame, reports_dir: Path, seed: int
) -> tuple[Path, str, list[tuple[np.ndarray, np.ndarray]]]:
    """Create or verify an immutable, provenance-bound fold artifact for a seed."""
    fold_path = reports_dir / f"robustness_folds_5_seed{seed}.csv"
    metadata_path = fold_path.with_suffix(".json")
    assignments = build_fold_assignments(train, n_splits=N_SPLITS, random_state=seed)
    if fold_path.exists():
        existing = pd.read_csv(fold_path)
        try:
            pd.testing.assert_frame_equal(
                existing.reset_index(drop=True), assignments.reset_index(drop=True)
            )
        except AssertionError as error:
            raise RuntimeError(
                f"Refusing to overwrite different fold assignments: {fold_path}"
            ) from error
    else:
        save_fold_assignments(assignments, fold_path)

    if metadata_path.exists():
        validate_fold_metadata(
            train, fold_path, metadata_path,
            n_splits=N_SPLITS, random_state=seed,
        )
    else:
        write_fold_metadata(
            train, fold_path, metadata_path,
            n_splits=N_SPLITS, random_state=seed,
        )
    loaded, splits = load_fold_assignments(
        fold_path, train, metadata_path=metadata_path,
        n_splits=N_SPLITS, random_state=seed,
    )
    expected_fingerprint = source_data_fingerprint(train)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["source_data_fingerprint"] != expected_fingerprint:
        raise ValueError(f"seed {seed} fold metadata uses a different source fingerprint")
    return fold_path, metadata["fold_csv_sha256"], splits


def summarize_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, fold_ids: np.ndarray
) -> dict[str, Any]:
    overall = calculate_metrics(y_true, y_pred, labels=TARGET_LABELS)
    fold_metrics = []
    for fold in range(N_SPLITS):
        mask = fold_ids == fold
        result = calculate_metrics(y_true[mask], y_pred[mask], labels=TARGET_LABELS)
        fold_metrics.append(
            {
                "fold": fold,
                "validation_rows": int(mask.sum()),
                "balanced_accuracy": result["balanced_accuracy"],
                "macro_f1": result["macro_f1"],
                "per_class_recall": result["per_class_recall"],
                "confusion_matrix": np.asarray(result["confusion_matrix"]).tolist(),
            }
        )
    fold_scores = [item["balanced_accuracy"] for item in fold_metrics]
    return {
        "fold_metrics": fold_metrics,
        "fold_balanced_accuracy": fold_scores,
        "mean_fold_balanced_accuracy": float(np.mean(fold_scores)),
        "std_fold_balanced_accuracy_sample": float(np.std(fold_scores, ddof=1)),
        "overall_oof": {
            **overall,
            "confusion_matrix": np.asarray(overall["confusion_matrix"]).tolist(),
            "labels": list(overall["labels"]),
        },
    }


def run_seed(
    train: pd.DataFrame,
    fold_path: Path,
    seed: int,
    split_pairs: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Refit both unchanged pipelines on a single saved seed's five folds."""
    assignments = pd.read_csv(fold_path).sort_values("row_index", kind="stable")
    fold_ids = assignments["fold"].to_numpy(dtype=np.int64)
    y = train["model"].to_numpy()
    texts = train["text"].astype(str).to_numpy()
    predictions: dict[str, np.ndarray] = {
        "text_only": np.full(len(train), None, dtype=object),
        "text_plus_stylometry": np.full(len(train), None, dtype=object),
    }
    scores = {
        key: np.full((len(train), len(TARGET_LABELS)), np.nan, dtype=np.float64)
        for key in predictions
    }
    builders = {
        "text_only": lambda: build_text_pipeline(CONFIGS[TEXT_CONFIGURATION]),
        "text_plus_stylometry": build_stylometry_pipeline,
    }
    class_columns = {label: index for index, label in enumerate(TARGET_LABELS)}
    fold_runtime = {key: [] for key in predictions}
    warnings_by_candidate = {key: 0 for key in predictions}
    run_started = time.perf_counter()

    for fold, (train_idx, valid_idx) in enumerate(split_pairs):
        if not np.all(fold_ids[valid_idx] == fold):
            raise ValueError(f"seed {seed} fold {fold}: saved assignments do not align")
        for part_name, indices in (("training", train_idx), ("validation", valid_idx)):
            absent = [label for label in TARGET_LABELS if label not in set(y[indices])]
            if absent:
                raise ValueError(f"seed {seed} fold {fold} {part_name} misses labels: {absent}")
        overlap = set(train["prompt_id"].iloc[train_idx]) & set(train["prompt_id"].iloc[valid_idx])
        if overlap:
            raise ValueError(f"seed {seed} fold {fold} has prompt overlap")

        for candidate_name, builder in builders.items():
            fit_started = time.perf_counter()
            estimator = builder()
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", ConvergenceWarning)
                estimator.fit(texts[train_idx], y[train_idx])
            warnings_found = [
                warning for warning in captured
                if issubclass(warning.category, ConvergenceWarning)
            ]
            warnings_by_candidate[candidate_name] += len(warnings_found)
            classifier = estimator.named_steps["classifier"]
            classes = list(classifier.classes_)
            if set(classes) != set(TARGET_LABELS):
                raise ValueError(f"seed {seed} fold {fold}: {candidate_name} class set incomplete")
            fold_pred = estimator.predict(texts[valid_idx])
            fold_scores = np.asarray(estimator.decision_function(texts[valid_idx]))
            if fold_scores.shape != (len(valid_idx), len(classes)):
                raise ValueError(f"seed {seed} fold {fold}: invalid score shape")
            aligned = np.empty((len(valid_idx), len(TARGET_LABELS)), dtype=np.float64)
            for source_column, label in enumerate(classes):
                aligned[:, class_columns[label]] = fold_scores[:, source_column]
            if not np.isfinite(aligned).all():
                raise ValueError(f"seed {seed} fold {fold}: non-finite scores")
            if np.any(predictions[candidate_name][valid_idx] != None):  # noqa: E711
                raise ValueError(f"seed {seed} fold {fold}: duplicate OOF assignment")
            predictions[candidate_name][valid_idx] = fold_pred
            scores[candidate_name][valid_idx] = aligned
            elapsed = time.perf_counter() - fit_started
            fold_runtime[candidate_name].append(elapsed)
            print(
                f"seed={seed} fold={fold} candidate={candidate_name} "
                f"BA={calculate_metrics(y[valid_idx], fold_pred, labels=TARGET_LABELS)['balanced_accuracy']:.6f} "
                f"elapsed={elapsed:.2f}s",
                flush=True,
            )

    for candidate_name in predictions:
        if any(item is None for item in predictions[candidate_name]):
            raise ValueError(f"seed {seed}: {candidate_name} OOF has missing predictions")
        if not np.isfinite(scores[candidate_name]).all():
            raise ValueError(f"seed {seed}: {candidate_name} OOF has invalid scores")
    if set(fold_ids) != set(range(N_SPLITS)):
        raise ValueError(f"seed {seed}: OOF folds do not match the saved fold IDs")

    text_metrics = summarize_predictions(y, predictions["text_only"], fold_ids)
    sty_metrics = summarize_predictions(y, predictions["text_plus_stylometry"], fold_ids)
    text_errors = predictions["text_only"] != y
    sty_errors = predictions["text_plus_stylometry"] != y
    fold_deltas = [
        sty_metrics["fold_balanced_accuracy"][fold]
        - text_metrics["fold_balanced_accuracy"][fold]
        for fold in range(N_SPLITS)
    ]
    recall_deltas = {
        label: sty_metrics["overall_oof"]["per_class_recall"][label]
        - text_metrics["overall_oof"]["per_class_recall"][label]
        for label in TARGET_LABELS
    }
    metrics = {
        "seed": seed,
        "fold_csv": fold_path.name,
        "fold_csv_sha256": sha256_file(fold_path),
        "text_only": {
            **text_metrics,
            "overall_oof_balanced_accuracy": text_metrics["overall_oof"]["balanced_accuracy"],
            "overall_oof_macro_f1": text_metrics["overall_oof"]["macro_f1"],
            "fold_execution_seconds": fold_runtime["text_only"],
            "convergence_warning_count": warnings_by_candidate["text_only"],
        },
        "text_plus_stylometry": {
            **sty_metrics,
            "overall_oof_balanced_accuracy": sty_metrics["overall_oof"]["balanced_accuracy"],
            "overall_oof_macro_f1": sty_metrics["overall_oof"]["macro_f1"],
            "fold_execution_seconds": fold_runtime["text_plus_stylometry"],
            "convergence_warning_count": warnings_by_candidate["text_plus_stylometry"],
        },
        "paired_comparison": {
            "fold_balanced_accuracy_delta_stylometry_minus_text": fold_deltas,
            "mean_fold_balanced_accuracy_delta": (
                sty_metrics["mean_fold_balanced_accuracy"]
                - text_metrics["mean_fold_balanced_accuracy"]
            ),
            "pooled_oof_balanced_accuracy_delta": (
                sty_metrics["overall_oof"]["balanced_accuracy"]
                - text_metrics["overall_oof"]["balanced_accuracy"]
            ),
            "pooled_oof_macro_f1_delta": (
                sty_metrics["overall_oof"]["macro_f1"]
                - text_metrics["overall_oof"]["macro_f1"]
            ),
            "folds_improved": int(sum(delta > 0 for delta in fold_deltas)),
            "rows_corrected_from_text_only_errors": int((text_errors & ~sty_errors).sum()),
            "text_only_correct_rows_regressed": int((~text_errors & sty_errors).sum()),
            "per_class_recall_delta": recall_deltas,
        },
        "evaluation_seconds": time.perf_counter() - run_started,
    }
    oof = pd.DataFrame(
        {
            "id": train["id"].to_numpy(),
            "prompt_id": train["prompt_id"].to_numpy(),
            "fold": fold_ids,
            "y_true": y,
            "text_only_y_pred": predictions["text_only"],
            "text_plus_stylometry_y_pred": predictions["text_plus_stylometry"],
        }
    )
    for index, label in enumerate(TARGET_LABELS):
        oof[f"text_only_decision__{label}"] = scores["text_only"][:, index]
        oof[f"text_plus_stylometry_decision__{label}"] = scores["text_plus_stylometry"][:, index]
    return oof, metrics


def aggregate_results(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    paired = [item["paired_comparison"] for item in seed_results]
    deltas = [item["mean_fold_balanced_accuracy_delta"] for item in paired]
    pooled_deltas = [item["pooled_oof_balanced_accuracy_delta"] for item in paired]
    macro_deltas = [item["pooled_oof_macro_f1_delta"] for item in paired]
    candidate_summary: dict[str, Any] = {}
    for key in ("text_only", "text_plus_stylometry"):
        candidate_summary[key] = {
            metric: {
                "per_seed": [result[key][metric] for result in seed_results],
                "mean_across_seeds": float(np.mean([result[key][metric] for result in seed_results])),
                "std_across_seeds_sample": float(np.std([result[key][metric] for result in seed_results], ddof=1)),
            }
            for metric in (
                "mean_fold_balanced_accuracy",
                "overall_oof_balanced_accuracy",
                "overall_oof_macro_f1",
            )
        }
    per_class = {}
    for label in TARGET_LABELS:
        seed_recall_deltas = [item["per_class_recall_delta"][label] for item in paired]
        per_class[label] = {
            "recall_delta_by_seed": seed_recall_deltas,
            "mean_recall_delta": float(np.mean(seed_recall_deltas)),
            "std_recall_delta_sample": float(np.std(seed_recall_deltas, ddof=1)),
            "seeds_improved": int(sum(value > 0 for value in seed_recall_deltas)),
            "seeds_declined": int(sum(value < 0 for value in seed_recall_deltas)),
        }
    return {
        "paired_mean_fold_balanced_accuracy_delta": {
            "per_seed": deltas,
            "mean": float(np.mean(deltas)),
            "std_sample": float(np.std(deltas, ddof=1)),
            "positive_seeds": int(sum(value > 0 for value in deltas)),
            "minimum": float(np.min(deltas)),
            "maximum": float(np.max(deltas)),
        },
        "paired_pooled_oof_balanced_accuracy_delta": {
            "per_seed": pooled_deltas,
            "mean": float(np.mean(pooled_deltas)),
            "std_sample": float(np.std(pooled_deltas, ddof=1)),
            "positive_seeds": int(sum(value > 0 for value in pooled_deltas)),
        },
        "paired_pooled_oof_macro_f1_delta": {
            "per_seed": macro_deltas,
            "mean": float(np.mean(macro_deltas)),
            "std_sample": float(np.std(macro_deltas, ddof=1)),
            "positive_seeds": int(sum(value > 0 for value in macro_deltas)),
        },
        "candidate_scores": candidate_summary,
        "per_class_recall_stylometry_minus_text": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=REPO_ROOT / "data" / "train.csv")
    parser.add_argument("--reports", type=Path, default=REPO_ROOT / "reports")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "outputs" / "robustness_evaluation"
    )
    args = parser.parse_args()
    args.train = args.train.resolve()
    args.reports = args.reports.resolve()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing results: {args.output}")
    train = pd.read_csv(args.train)
    validate_training_frame(train)
    source_fingerprint = source_data_fingerprint(train)
    code_provenance = source_code_provenance()

    fold_definitions = {}
    for seed in SEEDS:
        fold_path, fold_hash, split_pairs = prepare_seed_folds(train, args.reports, seed)
        fold_definitions[seed] = (fold_path, fold_hash, split_pairs)

    args.output.mkdir(parents=True)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest_path = args.output / "run_manifest.json"
    manifest: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "status": "running",
        "started_at_local": started_at,
        "seeds": list(SEEDS),
        "n_splits": N_SPLITS,
        "source_data_fingerprint": source_fingerprint,
        "code_provenance": code_provenance,
        "preserved_canonical_seed": 42,
    }
    write_json(manifest_path, manifest)
    seed_results = []
    total_started = time.perf_counter()
    sampler = RssSampler()
    sampler.__enter__()
    try:
        for seed in SEEDS:
            fold_path, fold_hash, split_pairs = fold_definitions[seed]
            if sha256_file(fold_path) != fold_hash:
                raise ValueError(f"seed {seed} fold artifact changed before fitting")
            oof, metrics = run_seed(train, fold_path, seed, split_pairs)
            if sha256_file(fold_path) != fold_hash:
                raise ValueError(f"seed {seed} fold artifact changed during fitting")
            seed_dir = args.output / f"seed_{seed}"
            seed_dir.mkdir()
            oof_path = seed_dir / "oof_predictions.csv"
            metrics_path = seed_dir / "metrics.json"
            oof.to_csv(oof_path, index=False)
            write_json(metrics_path, metrics)
            metrics["oof_predictions_path"] = path_for_record(oof_path)
            metrics["metrics_path"] = path_for_record(metrics_path)
            seed_results.append(metrics)
            manifest["completed_seeds"] = [item["seed"] for item in seed_results]
            write_json(manifest_path, manifest)
            paired_delta = metrics["paired_comparison"]["mean_fold_balanced_accuracy_delta"]
            print(
                f"completed seed={seed} text_mean_BA={metrics['text_only']['mean_fold_balanced_accuracy']:.6f} "
                f"stylometry_mean_BA={metrics['text_plus_stylometry']['mean_fold_balanced_accuracy']:.6f} "
                f"delta={paired_delta:+.6f}",
                flush=True,
            )
        evaluation_seconds = time.perf_counter() - total_started
    except BaseException as error:
        manifest.update(
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "completed_seeds": [item["seed"] for item in seed_results],
            }
        )
        write_json(manifest_path, manifest)
        raise
    finally:
        sampler.__exit__()

    aggregate = aggregate_results(seed_results)
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "status": "completed",
        "hypothesis": "The EXP-007 stylometry gain over the EXP-005 word_min_df_1 text-only pipeline persists across independently seeded prompt-grouped partitions.",
        "scope": {
            "data_source": path_for_record(args.train),
            "source_row_count": len(train),
            "source_data_fingerprint": source_fingerprint,
            "code_provenance": code_provenance,
            "candidate_text_only": config_metadata(CONFIGS[TEXT_CONFIGURATION]),
            "candidate_text_plus_stylometry": {
                "text_configuration": config_metadata(CONFIGS[TEXT_CONFIGURATION]),
                "stylometry_feature_names": list(FEATURE_NAMES),
                "pipeline": "name_that_llm.experiment_007.build_pipeline",
            },
            "preprocessing_boundary": "Every TF-IDF vectorizer and the stylometry StandardScaler is fitted only on each fold's training partition.",
            "seeds": list(SEEDS),
            "folds_per_seed": N_SPLITS,
            "splitter": "StratifiedGroupKFold(shuffle=True)",
            "target_column": "model",
            "grouping_column": "prompt_id",
            "canonical_seed_42_modified": False,
        },
        "per_seed": seed_results,
        "aggregate_across_seeds": aggregate,
        "runtime": {
            "evaluation_seconds": evaluation_seconds,
            "scope": "All five seed loops, including the 50 fold candidate fits, validation predictions, metric calculations, per-seed OOF/metrics writes and manifest updates; excludes input loading, fold artifact creation, cross-seed aggregation and final summary serialization.",
        },
        "memory_measurement": {
            "method": "sampled current-process RSS every 0.1 seconds during the seed loops, including model fitting, predictions, and per-seed artifact writes",
            "peak_rss_bytes": sampler.peak_rss,
            "peak_rss_mib": sampler.peak_rss / (1024**2),
            "sample_count": sampler.sample_count,
            "limitation": "Sampling can miss brief peaks; process RSS is not total system or process-tree memory.",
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
        "limitations": [
            "Five additional seeds are a robustness check, not a formal significance test.",
            "EXP-005 and EXP-007 were selected after prior same-fold comparisons, so earlier model-selection bias remains.",
            "The seeds repartition the same 150 prompts and do not establish hidden-test performance.",
            "Local measurements do not establish Kaggle offline runtime or system-wide peak memory.",
        ],
    }
    summary_path = args.output / "summary.json"
    write_json(summary_path, summary)
    manifest.update(
        {
            "status": "completed",
            "completed_seeds": list(SEEDS),
            "summary_path": path_for_record(summary_path),
            "finished_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    )
    write_json(manifest_path, manifest)
    delta = aggregate["paired_mean_fold_balanced_accuracy_delta"]
    print(
        f"EXP-009 complete: positive seeds={delta['positive_seeds']}/{len(SEEDS)}, "
        f"mean paired fold BA delta={delta['mean']:+.6f} (SD={delta['std_sample']:.6f}), "
        f"runtime={evaluation_seconds:.1f}s, sampled peak RSS={sampler.peak_rss / (1024**2):.1f} MiB",
        flush=True,
    )
    print(f"Summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
