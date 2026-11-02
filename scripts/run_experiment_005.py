"""Run isolated, memory-monitored EXP-005 TF-IDF/LinearSVC ablations."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm.experiment_005 import (  # noqa: E402
    CONFIG_ORDER,
    REFERENCE_CONFIG,
    configuration,
    run_configuration,
    save_artifacts,
)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _tree_working_set_sample(
    root_pid: int,
    psutil_module: Any,
    tracked: dict[int, Any] | None = None,
    process_peak_working_sets: dict[int, int] | None = None,
) -> tuple[int, int, list[str]]:
    """Track a process tree and sample aggregate current working set in bytes."""
    errors: list[str] = []
    if tracked is None:
        tracked = {}
    if process_peak_working_sets is None:
        process_peak_working_sets = {}
    try:
        root = psutil_module.Process(root_pid)
        tracked.setdefault(root.pid, root)
    except psutil_module.NoSuchProcess:
        pass
    except (psutil_module.AccessDenied, OSError) as error:
        errors.append(f"process tree: {type(error).__name__}: {error}")
    for parent in list(tracked.values()):
        try:
            for child in parent.children(recursive=True):
                tracked.setdefault(child.pid, child)
        except psutil_module.NoSuchProcess:
            continue
        except (psutil_module.AccessDenied, OSError) as error:
            errors.append(
                f"pid {parent.pid} child enumeration: {type(error).__name__}: {error}"
            )
    rss_sum = 0
    count = 0
    for process in tracked.values():
        try:
            if process.is_running() and process.status() != psutil_module.STATUS_ZOMBIE:
                memory = process.memory_info()
                if not hasattr(memory, "wset") or not hasattr(memory, "peak_wset"):
                    errors.append(
                        f"pid {process.pid}: Windows wset/peak_wset fields unavailable"
                    )
                    continue
                rss_sum += int(memory.wset)
                process_peak_working_sets[process.pid] = max(
                    process_peak_working_sets.get(process.pid, 0),
                    int(memory.peak_wset),
                )
                count += 1
        except psutil_module.NoSuchProcess:
            continue
        except (psutil_module.AccessDenied, OSError) as error:
            errors.append(f"pid {process.pid}: {type(error).__name__}: {error}")
    return rss_sum, count, errors


def _terminate_process_tree(root_pid: int, psutil_module: Any) -> None:
    try:
        root = psutil_module.Process(root_pid)
        children = root.children(recursive=True)
    except psutil_module.NoSuchProcess:
        return
    for child in reversed(children):
        try:
            child.terminate()
        except psutil_module.NoSuchProcess:
            pass
    try:
        _, alive = psutil_module.wait_procs(children, timeout=2)
        for process in alive:
            try:
                process.kill()
            except psutil_module.NoSuchProcess:
                pass
    except psutil_module.Error:
        pass


def _terminate_tracked_processes(processes: dict[int, Any], psutil_module: Any) -> None:
    live = []
    for process in processes.values():
        try:
            if process.is_running():
                live.append(process)
        except psutil_module.NoSuchProcess:
            continue
    live.sort(key=lambda process: process.pid, reverse=True)
    for process in live:
        try:
            process.terminate()
        except psutil_module.NoSuchProcess:
            pass
    try:
        _, alive = psutil_module.wait_procs(live, timeout=2)
        for process in alive:
            try:
                process.kill()
            except psutil_module.NoSuchProcess:
                pass
    except psutil_module.Error:
        pass


def _run_worker(
    name: str,
    output_dir: Path,
    *,
    train_path: Path,
    folds_path: Path,
    metadata_path: Path | None,
    remaining_seconds: float,
    sample_interval_seconds: float = 0.1,
) -> dict[str, Any]:
    """Run one configuration as an isolated process and sample its process tree."""
    try:
        import psutil
    except ImportError as error:
        raise RuntimeError(
            "psutil is required for approved process-tree memory monitoring; "
            "install nothing automatically and resolve the environment first"
        ) from error
    memory_fields = psutil.Process().memory_info()
    if not hasattr(memory_fields, "wset") or not hasattr(memory_fields, "peak_wset"):
        raise RuntimeError("Windows process working-set peak fields are unavailable")

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-config",
        name,
        "--output",
        str(output_dir),
        "--train",
        str(train_path),
        "--folds",
        str(folds_path),
    ]
    if metadata_path is not None:
        command.extend(["--metadata", str(metadata_path)])
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    started = time.perf_counter()
    peak_rss = 0
    peak_process_count = 0
    samples = 0
    process_peak_working_sets: dict[int, int] = {}
    sampling_errors: list[str] = []
    timed_out = False
    tracked = {process.pid: psutil.Process(process.pid)}

    try:
        while True:
            if time.perf_counter() - started >= remaining_seconds:
                timed_out = True
                _terminate_tracked_processes(tracked, psutil)
                _terminate_process_tree(process.pid, psutil)
                break
            current_working_set, current_count, errors = _tree_working_set_sample(
                process.pid, psutil, tracked, process_peak_working_sets
            )
            sampling_errors.extend(errors)
            if current_count:
                samples += 1
                peak_rss = max(peak_rss, current_working_set)
                peak_process_count = max(peak_process_count, current_count)
            root_alive = process.poll() is None
            descendant_alive = any(
                pid != process.pid
                and _is_process_alive(observed, psutil)
                for pid, observed in tracked.items()
            )
            if not root_alive and not descendant_alive:
                break
            time.sleep(sample_interval_seconds)
        output, _ = process.communicate(timeout=5)
    except KeyboardInterrupt:
        _terminate_tracked_processes(tracked, psutil)
        _terminate_process_tree(process.pid, psutil)
        process.communicate()
        raise

    wall_seconds = time.perf_counter() - started
    print(output, end="" if output.endswith("\n") else "\n")
    reliable = samples > 0 and not sampling_errors and not timed_out
    memory = {
        "status": "measured" if reliable else "unavailable_or_incomplete",
        "peak_sampled_process_tree_working_set_bytes": peak_rss if reliable else None,
        "peak_sampled_process_tree_working_set_mib": (
            peak_rss / (1024**2) if reliable else None
        ),
        "sum_individual_process_peak_working_set_bytes_upper_bound": (
            sum(process_peak_working_sets.values()) if reliable else None
        ),
        "sum_individual_process_peak_working_set_mib_upper_bound": (
            sum(process_peak_working_sets.values()) / (1024**2) if reliable else None
        ),
        "scope": "Python worker and live descendant processes; sampled aggregate working set",
        "method": "Windows psutil Process.memory_info().wset sampled every 100 ms; records OS-maintained peak_wset for each observed process",
        "sample_interval_seconds": sample_interval_seconds,
        "sample_count": samples,
        "largest_observed_process_count": peak_process_count,
        "psutil_version": psutil.__version__,
        "sampling_errors": sampling_errors,
        "system_memory_interpretation": "process-tree working set only; not total system memory consumption",
    }
    return {
        "returncode": process.returncode,
        "timed_out": timed_out,
        "wall_clock_seconds": wall_seconds,
        "memory_measurement": memory,
    }


def _is_process_alive(process: Any, psutil_module: Any) -> bool:
    try:
        return process.is_running() and process.status() != psutil_module.STATUS_ZOMBIE
    except psutil_module.NoSuchProcess:
        return False


def _assert_reference_matches(saved_dir: Path, rerun_dir: Path) -> dict[str, Any]:
    """Fail closed unless the EXP-004 rerun matches its existing OOF reference."""
    saved_oof = pd.read_csv(saved_dir / "oof_predictions.csv")
    rerun_oof = pd.read_csv(rerun_dir / "oof_predictions.csv")
    if saved_oof.columns.tolist() != rerun_oof.columns.tolist():
        raise ValueError("EXP-004 reference rerun OOF schema differs")
    identity = ["id", "prompt_id", "fold", "y_true", "y_pred"]
    if not saved_oof[identity].equals(rerun_oof[identity]):
        raise ValueError("EXP-004 reference rerun OOF identity/predictions differ")
    score_columns = [column for column in saved_oof if column.startswith("decision__")]
    if score_columns != [column for column in rerun_oof if column.startswith("decision__")]:
        raise ValueError("EXP-004 reference rerun decision-score columns differ")
    if not np.allclose(
        saved_oof[score_columns].to_numpy(),
        rerun_oof[score_columns].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError("EXP-004 reference rerun decision scores differ")

    saved_metrics = json.loads((saved_dir / "metrics.json").read_text(encoding="utf-8"))
    rerun_metrics = json.loads((rerun_dir / "metrics.json").read_text(encoding="utf-8"))
    saved_config = saved_metrics["configuration"]
    rerun_config = rerun_metrics["configuration"]
    if saved_config["linear_svc"] != rerun_config["linear_svc"]:
        raise ValueError("EXP-004 reference rerun LinearSVC parameters differ")
    if saved_config["feature_union"]["transformer_weights"] != rerun_config["feature_union"]["transformer_weights"]:
        raise ValueError("EXP-004 reference rerun branch weights differ")
    if saved_config["combined_normalizer"] != rerun_config["combined_normalizer"]:
        raise ValueError("EXP-004 reference rerun normalizer differs")
    for branch in ("char", "word"):
        saved_branch = saved_config["feature_union"]["branches"][branch]
        rerun_branch = rerun_config["character_tfidf" if branch == "char" else "word_tfidf"]
        for key, value in saved_branch.items():
            if rerun_branch.get(key) != value:
                raise ValueError(
                    f"EXP-004 reference rerun {branch} vectorizer differs at {key}"
                )
    scalar_paths = [
        ("mean_fold_balanced_accuracy",),
        ("std_fold_balanced_accuracy_sample",),
        ("overall_oof", "balanced_accuracy"),
        ("overall_oof", "macro_f1"),
    ]
    for path in scalar_paths:
        left, right = saved_metrics, rerun_metrics
        for key in path:
            left, right = left[key], right[key]
        if not math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"EXP-004 reference rerun metrics differ at {'.'.join(path)}")
    if saved_metrics["overall_oof"]["confusion_matrix"] != rerun_metrics["overall_oof"]["confusion_matrix"]:
        raise ValueError("EXP-004 reference rerun pooled confusion matrix differs")
    if saved_metrics["overall_oof"]["per_class_recall"] != rerun_metrics["overall_oof"]["per_class_recall"]:
        raise ValueError("EXP-004 reference rerun pooled class recalls differ")
    if len(saved_metrics["fold_metrics"]) != len(rerun_metrics["fold_metrics"]):
        raise ValueError("EXP-004 reference rerun fold metric count differs")
    for fold, (saved_fold, rerun_fold) in enumerate(
        zip(saved_metrics["fold_metrics"], rerun_metrics["fold_metrics"])
    ):
        for key in (
            "fold", "balanced_accuracy", "macro_f1", "per_class_recall",
            "confusion_matrix", "vocabulary_size", "n_iter",
        ):
            if saved_fold.get(key) != rerun_fold.get(key):
                raise ValueError(f"EXP-004 reference rerun fold {fold} differs at {key}")
    return {
        "status": "verified",
        "rows": int(len(saved_oof)),
        "identity_prediction_fold_match": True,
        "decision_scores_match_with_tolerance": {"rtol": 1e-10, "atol": 1e-12},
        "reported_metric_values_match": True,
    }


def _comparison(reference_dir: Path, candidate_dir: Path, name: str) -> dict[str, Any]:
    reference = pd.read_csv(reference_dir / "oof_predictions.csv").set_index("id")
    candidate = pd.read_csv(candidate_dir / "oof_predictions.csv").set_index("id")
    if set(reference.index) != set(candidate.index):
        raise ValueError(f"{name} OOF IDs do not match EXP-004")
    candidate = candidate.loc[reference.index]
    if not np.array_equal(reference.y_true.to_numpy(), candidate.y_true.to_numpy()):
        raise ValueError(f"{name} true labels do not match EXP-004 by ID")
    if not np.array_equal(reference.fold.to_numpy(), candidate.fold.to_numpy()):
        raise ValueError(f"{name} fold assignments do not match EXP-004 by ID")

    corrected = (reference.y_pred != reference.y_true) & (candidate.y_pred == candidate.y_true)
    introduced = (reference.y_pred == reference.y_true) & (candidate.y_pred != candidate.y_true)
    ref_metrics = json.loads((reference_dir / "metrics.json").read_text(encoding="utf-8"))
    cand_metrics = json.loads((candidate_dir / "metrics.json").read_text(encoding="utf-8"))
    labels = ref_metrics["overall_oof"]["labels"]
    per_class = {
        label: {
            "reference_recall": ref_metrics["overall_oof"]["per_class_recall"][label],
            "candidate_recall": cand_metrics["overall_oof"]["per_class_recall"][label],
            "recall_delta": (
                cand_metrics["overall_oof"]["per_class_recall"][label]
                - ref_metrics["overall_oof"]["per_class_recall"][label]
            ),
            "corrected_errors": int(
                ((corrected) & (reference.y_true == label)).sum()
            ),
            "introduced_errors": int(
                ((introduced) & (reference.y_true == label)).sum()
            ),
        }
        for label in labels
    }
    folds = []
    for fold in range(5):
        mask = reference.fold == fold
        folds.append(
            {
                "fold": fold,
                "reference_balanced_accuracy": ref_metrics["fold_metrics"][fold]["balanced_accuracy"],
                "candidate_balanced_accuracy": cand_metrics["fold_metrics"][fold]["balanced_accuracy"],
                "balanced_accuracy_delta": (
                    cand_metrics["fold_metrics"][fold]["balanced_accuracy"]
                    - ref_metrics["fold_metrics"][fold]["balanced_accuracy"]
                ),
                "corrected_errors": int(corrected[mask].sum()),
                "introduced_errors": int(introduced[mask].sum()),
            }
        )
    return {
        "configuration_id": name,
        "aligned_rows": int(len(reference)),
        "mean_fold_balanced_accuracy_delta": (
            cand_metrics["mean_fold_balanced_accuracy"]
            - ref_metrics["mean_fold_balanced_accuracy"]
        ),
        "pooled_oof_balanced_accuracy_delta": (
            cand_metrics["overall_oof"]["balanced_accuracy"]
            - ref_metrics["overall_oof"]["balanced_accuracy"]
        ),
        "oof_macro_f1_delta": (
            cand_metrics["overall_oof"]["macro_f1"]
            - ref_metrics["overall_oof"]["macro_f1"]
        ),
        "corrected_errors": int(corrected.sum()),
        "introduced_errors": int(introduced.sum()),
        "per_class": per_class,
        "folds": folds,
        "reference_confusion_matrix": ref_metrics["overall_oof"]["confusion_matrix"],
        "candidate_confusion_matrix": cand_metrics["overall_oof"]["confusion_matrix"],
        "reference_metrics_path": str(reference_dir / "metrics.json"),
        "candidate_metrics_path": str(candidate_dir / "metrics.json"),
    }


def _worker_main(args: argparse.Namespace) -> int:
    train_path = args.train
    folds_path = args.folds
    train = pd.read_csv(train_path)
    oof, metrics = run_configuration(
        train,
        folds_path,
        configuration(args.worker_config),
        metadata_path=args.metadata,
    )
    oof_path, metrics_path = save_artifacts(oof, metrics, args.output)
    print(
        f"Completed {args.worker_config}: "
        f"mean fold BA={metrics['mean_fold_balanced_accuracy']:.9f}, "
        f"OOF BA={metrics['overall_oof']['balanced_accuracy']:.9f}, "
        f"OOF macro F1={metrics['overall_oof']['macro_f1']:.9f}, "
        f"evaluation={metrics['evaluation_seconds']:.3f}s"
    )
    for fold in metrics["fold_metrics"]:
        print(
            f"fold {fold['fold']}: n_iter_={fold['n_iter']}; "
            f"convergence_warnings={len(fold['convergence_warnings'])}; "
            f"vocabulary={fold['vocabulary_size']}"
        )
        for warning in fold["convergence_warnings"]:
            print(f"CONVERGENCE WARNING fold {fold['fold']}: {warning}")
    print(f"OOF: {oof_path}")
    print(f"Metrics: {metrics_path}")
    return 0


def _supervisor_main(args: argparse.Namespace) -> int:
    if os.name != "nt":
        raise RuntimeError("EXP-005 process-tree working-set monitoring requires Windows")
    output_root = args.output
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite existing EXP-005 outputs: {output_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    budget_seconds = args.budget_minutes * 60
    started = time.perf_counter()
    manifest: dict[str, Any] = {
        "experiment_id": "EXP-005",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_budget_minutes": args.budget_minutes,
        "configuration_order": list(CONFIG_ORDER),
        "status": "running",
        "configurations": {name: {"status": "pending"} for name in CONFIG_ORDER},
    }
    manifest_path = output_root / "run_manifest.json"
    _write_json(manifest_path, manifest)

    for name in CONFIG_ORDER:
        remaining = budget_seconds - (time.perf_counter() - started)
        if remaining <= 0:
            manifest["status"] = "budget_exceeded"
            break
        destination = output_root / name
        run_info = _run_worker(
            name,
            destination,
            train_path=args.train,
            folds_path=args.folds,
            metadata_path=args.metadata,
            remaining_seconds=remaining,
        )
        entry = manifest["configurations"][name]
        entry.update(run_info)
        entry["status"] = (
            "timed_out"
            if run_info["timed_out"]
            else "completed"
            if run_info["returncode"] == 0
            else "failed"
        )
        _write_json(manifest_path, manifest)
        if run_info["returncode"] == 0 and not run_info["timed_out"]:
            metrics_path = destination / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics["memory_measurement"] = run_info["memory_measurement"]
            _write_json(metrics_path, metrics)
        if entry["status"] != "completed":
            manifest["status"] = entry["status"]
            break

        if name == REFERENCE_CONFIG:
            try:
                manifest["reference_check"] = _assert_reference_matches(
                    REPO_ROOT / "outputs" / "exp004", destination
                )
            except Exception as error:
                manifest["reference_check"] = {
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                }
                manifest["status"] = "reference_mismatch"
                _write_json(manifest_path, manifest)
                print(f"EXP-004 reference mismatch: {error}", file=sys.stderr)
                return 2
            _write_json(manifest_path, manifest)

        if entry["memory_measurement"]["status"] != "measured":
            manifest.setdefault("limitations", []).append(
                f"{name}: peak process-tree working set unavailable or incomplete"
            )
        if entry["memory_measurement"]["status"] != "measured":
            print(
                f"Warning: memory measurement incomplete for {name}; "
                "Phase 2 must remain open."
            )

    all_completed = all(
        manifest["configurations"][name].get("status") == "completed"
        for name in CONFIG_ORDER
    )
    if all_completed:
        reference_dir = output_root / REFERENCE_CONFIG
        comparisons = [
            _comparison(reference_dir, output_root / name, name)
            for name in CONFIG_ORDER
            if name != REFERENCE_CONFIG
        ]
        _write_json(
            output_root / "comparison_summary.json",
            {
                "reference_configuration": REFERENCE_CONFIG,
                "selection_metric": "mean fold balanced accuracy",
                "statistical_significance_claimed": False,
                "hidden_test_performance_claimed": False,
                "comparisons": comparisons,
            },
        )
        memory_complete = all(
            manifest["configurations"][name]["memory_measurement"]["status"] == "measured"
            for name in CONFIG_ORDER
        )
        manifest["status"] = "completed" if memory_complete else "completed_memory_incomplete"
    else:
        for name in CONFIG_ORDER:
            if manifest["configurations"][name].get("status") == "pending":
                manifest["configurations"][name]["status"] = "not_started"
        if manifest["status"] == "running":
            manifest["status"] = "incomplete"
    manifest["wall_clock_elapsed_seconds"] = time.perf_counter() - started
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(manifest_path, manifest)
    print(f"EXP-005 status: {manifest['status']}; manifest: {manifest_path}")
    return 0 if all_completed else 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=REPO_ROOT / "data" / "train.csv")
    parser.add_argument(
        "--folds",
        type=Path,
        default=REPO_ROOT / "reports" / "validation_folds_5_seed42.csv",
    )
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "exp005")
    parser.add_argument("--budget-minutes", type=float, default=30.0)
    parser.add_argument("--worker-config", choices=CONFIG_ORDER, default=None)
    args = parser.parse_args()
    if args.worker_config:
        return _worker_main(args)
    return _supervisor_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
