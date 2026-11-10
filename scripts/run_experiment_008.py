"""Run the approved EXP-008 paired comparison on canonical saved folds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm.experiment_008 import run_experiment_008, save_artifacts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=REPO_ROOT / "data" / "train.csv")
    parser.add_argument(
        "--folds",
        type=Path,
        default=REPO_ROOT / "reports" / "validation_folds_5_seed42.csv",
    )
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "exp008")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(
            f"output directory already exists; choose a fresh --output path: {args.output}"
        )
    train = pd.read_csv(args.train)
    oof, metrics = run_experiment_008(
        train, args.folds, metadata_path=args.metadata
    )
    oof_path, metrics_path = save_artifacts(oof, metrics, args.output)
    comparison = metrics["comparison"]
    print(
        f"Completed EXP-008: fold BA delta={comparison['paired_fold_balanced_accuracy_delta_stylometry_minus_text']}, "
        f"mean delta={comparison['mean_fold_balanced_accuracy_delta']:+.9f}, "
        f"pooled OOF delta={comparison['pooled_oof_balanced_accuracy_delta']:+.9f}, "
        f"runtime={metrics['runtime']['evaluation_seconds']:.3f}s, "
        f"sampled peak RSS={metrics['memory_measurement']['peak_rss_mib']:.1f} MiB"
    )
    print(f"OOF predictions: {oof_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
