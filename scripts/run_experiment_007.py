"""Run EXP-007 with the selected EXP-005 TF-IDF candidate plus stylometry."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm.experiment_007 import run_experiment_007, save_artifacts  # noqa: E402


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
        "--exp004-oof",
        type=Path,
        default=REPO_ROOT / "outputs" / "exp004" / "oof_predictions.csv",
    )
    parser.add_argument(
        "--exp005-oof",
        type=Path,
        default=(
            REPO_ROOT
            / "outputs"
            / "exp005"
            / "word_min_df_1"
            / "oof_predictions.csv"
        ),
    )
    parser.add_argument(
        "--exp006-oof",
        type=Path,
        default=REPO_ROOT / "outputs" / "exp006" / "oof_predictions.csv",
    )
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "exp007")
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(
            f"output directory already exists; choose a fresh --output path: {args.output}"
        )
    train = pd.read_csv(args.train)
    oof, summary = run_experiment_007(
        train,
        args.folds,
        args.exp005_oof,
        exp004_oof_path=args.exp004_oof,
        exp006_oof_path=args.exp006_oof,
        metadata_path=args.metadata,
    )
    oof_path, metrics_path = save_artifacts(oof, summary, args.output)
    comparison = summary["comparison_to_exp005"]
    print(
        f"Completed {summary['experiment_id']}: "
        f"fold BA={[round(item['balanced_accuracy'], 6) for item in summary['fold_metrics']]}, "
        f"mean fold BA={summary['mean_fold_balanced_accuracy']:.6f}, "
        f"OOF BA={summary['overall_oof']['balanced_accuracy']:.6f}, "
        f"OOF macro F1={summary['overall_oof']['macro_f1']:.6f}, "
        f"OOF BA delta vs EXP-005={comparison['oof_balanced_accuracy_delta']:+.6f}"
    )
    print(
        "EXP-005 error overlap: "
        f"corrected={comparison['corrected_exp005_errors']}, "
        f"regressed={comparison['regressed_exp005_correct']}"
    )
    print(f"OOF predictions: {oof_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
