"""Run combined character and word TF-IDF + Logistic Regression."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm.experiment_003 import (  # noqa: E402
    run_experiment_003,
    save_experiment_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=REPO_ROOT / "data" / "train.csv")
    parser.add_argument(
        "--folds",
        type=Path,
        default=REPO_ROOT / "reports" / "validation_folds_5_seed42.csv",
    )
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "outputs" / "exp003"
    )
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    oof, summary = run_experiment_003(
        train, args.folds, metadata_path=args.metadata
    )
    oof_path, metrics_path = save_experiment_artifacts(oof, summary, args.output)
    print(
        f"Completed {summary['experiment_id']}: "
        f"mean fold BA={summary['mean_fold_balanced_accuracy']:.6f}, "
        f"OOF BA={summary['overall_oof']['balanced_accuracy']:.6f}, "
        f"OOF macro F1={summary['overall_oof']['macro_f1']:.6f}, "
        f"runtime={summary['execution_seconds']:.3f}s"
    )
    print("Vocabulary sizes by fold:")
    for fold in summary["fold_metrics"]:
        print(
            f"  fold {fold['fold']}: char={fold['vocabulary_size']['char']}, "
            f"word={fold['vocabulary_size']['word']}"
        )
    print(f"OOF predictions: {oof_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
