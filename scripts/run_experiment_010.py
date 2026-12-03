"""Run EXP-010 group/feature ablations on saved prompt-grouped folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from name_that_llm.experiment_010 import (  # noqa: E402
    EXPERIMENT_ID,
    FEATURE_GROUPS,
    align_oof_to_training,
    build_ablation_pipeline,
    per_class_deltas,
    retained_feature_names,
    summarize_predictions,
    validate_feature_groups,
)
from name_that_llm.stylometry import FEATURE_NAMES  # noqa: E402
from name_that_llm.validation import (  # noqa: E402
    TARGET_LABELS,
    load_fold_assignments,
    source_data_fingerprint,
)

SEEDS = (42, 7, 21, 84, 123, 2026)
ROBUSTNESS_SEEDS = (7, 21, 84, 123, 2026)
DEFAULT_OUTPUT = ROOT / "outputs" / "exp010"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source_pair(train: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], Path]:
    """Load paired text/full predictions from EXP-008 or EXP-009."""
    if seed == 42:
        path = ROOT / "outputs/exp008/oof_predictions.csv"
        metrics_path = ROOT / "outputs/exp008/metrics.json"
        folds_path = ROOT / "reports/validation_folds_5_seed42.csv"
    else:
        path = ROOT / f"outputs/robustness_evaluation_provenance_rerun/seed_{seed}/oof_predictions.csv"
        metrics_path = path.with_name("metrics.json")
        folds_path = ROOT / f"reports/robustness_folds_5_seed{seed}.csv"
    if not path.is_file() or not metrics_path.is_file() or not folds_path.is_file():
        raise FileNotFoundError(f"seed {seed}: saved OOF, metrics and folds are all required")
    raw = pd.read_csv(path, dtype={"id": str, "prompt_id": str})
    metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
    if seed == 42:
        baseline_col, full_col = "text_only_y_pred", "text_plus_stylometry_y_pred"
        fold_hash = metadata["validation"]["fold_csv_sha256"]
    else:
        baseline_col, full_col = "text_only_y_pred", "text_plus_stylometry_y_pred"
        fold_hash = metadata["fold_csv_sha256"]
    required = {"id", "prompt_id", "fold", "y_true", baseline_col, full_col}
    if required.difference(raw.columns):
        raise ValueError(f"seed {seed}: incomplete reference OOF schema")
    sidecar = folds_path.with_suffix(".json")
    if sha256(folds_path) != json.loads(sidecar.read_text(encoding="utf-8"))["fold_csv_sha256"]:
        raise ValueError(f"seed {seed}: fold CSV checksum does not match sidecar")
    if fold_hash != sha256(folds_path):
        raise ValueError(f"seed {seed}: reference metrics do not use the saved fold CSV")
    assignments, splits = load_fold_assignments(
        folds_path,
        train,
        metadata_path=sidecar,
        n_splits=5,
        random_state=seed,
    )
    fold_ids = assignments.sort_values("row_index", kind="stable").fold.to_numpy()
    indexed = align_oof_to_training(
        raw, train, fold_ids, prediction_columns=(baseline_col, full_col)
    )
    if seed == 42:
        text_metrics = metadata["candidates"]["text_only"]
        full_metrics = metadata["candidates"]["text_plus_stylometry"]
    else:
        text_metrics = metadata["text_only"]
        full_metrics = metadata["text_plus_stylometry"]
    return indexed, {"metadata": metadata, "text_metrics": text_metrics, "full_metrics": full_metrics,
        "fold_ids": fold_ids, "splits": splits, "fold_path": folds_path,
        "baseline_col": baseline_col, "full_col": full_col}, path


def run_variant(
    train: pd.DataFrame,
    seed: int,
    variant_name: str,
    retained: tuple[str, ...],
    output_root: Path,
) -> dict[str, Any]:
    reference, context, reference_path = load_source_pair(train, seed)
    fold_ids = context["fold_ids"]
    y = train.model.to_numpy()
    text_pred = reference[context["baseline_col"]].to_numpy()
    full_pred = reference[context["full_col"]].to_numpy()
    text_summary = summarize_predictions(y, text_pred, fold_ids)
    full_summary = summarize_predictions(y, full_pred, fold_ids)
    for name, expected, actual in (
        ("text", context["text_metrics"], text_summary),
        ("full stylometry", context["full_metrics"], full_summary),
    ):
        for fold_index, fold_metric in enumerate(expected["fold_metrics"]):
            if not np.isclose(fold_metric["balanced_accuracy"], actual["fold_metrics"][fold_index]["balanced_accuracy"], rtol=0, atol=1e-12):
                raise ValueError(f"seed {seed}: saved {name} metrics mismatch for fold {fold_index}")
        expected_overall = expected["overall_oof"]
        if not np.isclose(expected_overall["balanced_accuracy"], actual["pooled_oof"]["balanced_accuracy"], rtol=0, atol=1e-12):
            raise ValueError(f"seed {seed}: saved {name} pooled OOF metric mismatch")
    predictions = np.empty(len(train), dtype=object)
    scores = np.empty((len(train), len(TARGET_LABELS)), dtype=np.float64)
    fold_runtime = []
    for fold, (train_idx, valid_idx) in enumerate(context["splits"]):
        start = time.perf_counter()
        estimator = build_ablation_pipeline(retained)
        estimator.fit(train.iloc[train_idx].text.to_numpy(), y[train_idx])
        predictions[valid_idx] = estimator.predict(train.iloc[valid_idx].text.to_numpy())
        raw_scores = np.asarray(estimator.decision_function(train.iloc[valid_idx].text.to_numpy()))
        classes = list(estimator.named_steps["classifier"].classes_)
        for label_index, label in enumerate(TARGET_LABELS):
            scores[valid_idx, label_index] = raw_scores[:, classes.index(label)]
        fold_runtime.append(time.perf_counter() - start)
        print(f"seed={seed} variant={variant_name} fold={fold} seconds={fold_runtime[-1]:.2f}", flush=True)

    if pd.isna(predictions).any() or not np.isfinite(scores).all():
        raise ValueError(f"seed {seed} variant {variant_name}: incomplete OOF predictions or scores")
    if not set(predictions).issubset(TARGET_LABELS) or len(fold_ids) != len(train):
        raise ValueError(f"seed {seed} variant {variant_name}: OOF label or fold integrity failure")
    metrics = summarize_predictions(y, predictions, fold_ids)
    rows = pd.DataFrame({
        "id": train.id,
        "prompt_id": train.prompt_id,
        "fold": fold_ids,
        "y_true": y,
        "text_only_y_pred": text_pred,
        "full_stylometry_y_pred": full_pred,
        "variant_y_pred": predictions,
    })
    for idx, label in enumerate(TARGET_LABELS):
        rows[f"decision__{label}"] = scores[:, idx]
    base_dir = output_root / variant_name / f"seed_{seed}"
    if base_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing EXP-010 results: {base_dir}")
    base_dir.mkdir(parents=True, exist_ok=False)
    rows.to_csv(base_dir / "oof_predictions.csv", index=False)
    result = {
        "experiment_id": EXPERIMENT_ID,
        "seed": seed,
        "variant": variant_name,
        "removed_features": sorted(set(FEATURE_NAMES_FOR_OUTPUT).difference(retained)),
        "retained_features": list(retained),
        "feature_count": len(retained),
        "configuration": "EXP-008 word_min_df_1 + EXP-007 three-branch LinearSVC; only stylometry column subset changed",
        "validation": {
            "splitter": "StratifiedGroupKFold",
            "n_splits": 5,
            "random_state": seed,
            "target_column": "model",
            "grouping_column": "prompt_id (grouping only, never predictive)",
            "fold_csv": context["fold_path"].relative_to(ROOT).as_posix(),
            "fold_csv_sha256": sha256(context["fold_path"]),
            "source_data_fingerprint": source_data_fingerprint(train),
            "reference_oof": reference_path.relative_to(ROOT).as_posix(),
            "zero_prompt_overlap": True,
            "preprocessing": "Each TF-IDF vectorizer and the StandardScaler are fit inside the training partition of each fold.",
        },
        "metrics": metrics,
        "reference_text_metrics": text_summary,
        "reference_full_metrics": full_summary,
        "delta_vs_full_pooled": {
            key: metrics["pooled_oof"][key] - full_summary["pooled_oof"][key]
            for key in ("balanced_accuracy", "accuracy", "macro_precision", "macro_recall", "macro_f1")
        },
        "delta_vs_full_mean_fold": {
            key: metrics["mean_fold"][key] - full_summary["mean_fold"][key]
            for key in metrics["mean_fold"]
        },
        "per_class_delta_vs_full": per_class_deltas(metrics, full_summary),
        "per_class_delta_vs_text": per_class_deltas(metrics, text_summary),
        "delta_vs_text_pooled": {
            key: metrics["pooled_oof"][key] - text_summary["pooled_oof"][key]
            for key in ("balanced_accuracy", "accuracy", "macro_precision", "macro_recall", "macro_f1")
        },
        "runtime": {"fold_seconds": fold_runtime, "total_seconds": float(sum(fold_runtime))},
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
        },
        "hardware": {"platform": platform.platform(), "processor": platform.processor(), "logical_cpu_count": __import__("os").cpu_count()},
    }
    (base_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("groups", "features"), default="groups")
    parser.add_argument("--train", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--feature-groups", nargs="+", choices=list(FEATURE_GROUPS))
    parser.add_argument("--features", nargs="+", choices=list(FEATURE_NAMES))
    args = parser.parse_args()
    validate_feature_groups()
    train = pd.read_csv(args.train, dtype={"id": str, "prompt_id": str})
    required = {"id", "prompt_id", "text", "model"}
    if required.difference(train.columns) or train[list(required)].isna().any().any() or train.id.duplicated().any():
        raise ValueError("training source must have complete unique id/prompt/text/model columns")
    if set(train.model.unique()) != set(TARGET_LABELS):
        raise ValueError("training labels do not match the official 18 classes")
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds).issubset(SEEDS):
        raise ValueError(f"seeds must be a unique subset of {SEEDS}")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "groups":
        variants = [(f"group_drop_{group}", retained_feature_names(drop_group=group)) for group in FEATURE_GROUPS]
    else:
        if bool(args.feature_groups) == bool(args.features):
            parser.error("provide exactly one of --features or --feature-groups for --stage features")
        selected_features = args.features or [
            feature for group in args.feature_groups for feature in FEATURE_GROUPS[group]
        ]
        if len(set(selected_features)) != len(selected_features):
            parser.error("--features must not contain duplicates")
        variants = [
            (
                f"feature_drop_{feature}",
                retained_feature_names(
                    drop_group=next(group for group, names in FEATURE_GROUPS.items() if feature in names),
                    drop_feature=feature,
                ),
            )
            for feature in selected_features
        ]
    started = time.perf_counter()
    records = []
    for variant_name, retained in variants:
        for seed in args.seeds:
            records.append(run_variant(train, seed, variant_name, retained, args.output))
    stage_result = {
        "experiment_id": EXPERIMENT_ID,
        "stage": args.stage,
        "seeds": args.seeds,
        "feature_groups": sorted({
            next(group for group, names in FEATURE_GROUPS.items() if feature in names)
            for feature in selected_features
        }) if args.stage == "features" else [],
        "variants": [{"name": name, "retained_features": list(retained)} for name, retained in variants],
        "results": [{"seed": item["seed"], "variant": item["variant"], "metrics_path": f"{item['variant']}/seed_{item['seed']}/metrics.json"} for item in records],
        "total_seconds": time.perf_counter() - started,
        "source_data_fingerprint": source_data_fingerprint(train),
    }
    manifest = args.output / f"{args.stage}_seeds_{'_'.join(map(str, args.seeds))}_manifest.json"
    if manifest.exists():
        raise FileExistsError(f"refusing to overwrite stage manifest: {manifest}")
    manifest.write_text(json.dumps(stage_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"stage": args.stage, "variants": len(variants), "runs": len(records), "seconds": stage_result["total_seconds"]}, indent=2))


FEATURE_NAMES_FOR_OUTPUT = tuple(name for group in FEATURE_GROUPS.values() for name in group)


if __name__ == "__main__":
    main()
