"""Generate and persist the canonical prompt-grouped validation assignment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from name_that_llm.validation import (  # noqa: E402
    build_fold_assignments,
    folds_from_assignments,
    save_fold_assignments,
    validate_fold_metadata,
    write_fold_metadata,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=REPO_ROOT / "data" / "train.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "validation_folds_5_seed42.csv",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    assignments = build_fold_assignments(
        train, n_splits=args.folds, random_state=args.seed
    )
    metadata_path = args.output.with_suffix(".json")
    if args.output.exists():
        existing = pd.read_csv(args.output)
        folds_from_assignments(train, existing)
        try:
            pd.testing.assert_frame_equal(existing, assignments)
        except AssertionError as error:
            raise RuntimeError(
                f"Refusing to overwrite existing fold assignments at {args.output}; "
                "the generated splits differ. Review the protocol and artifact first."
            ) from error
    else:
        save_fold_assignments(assignments, args.output)
    if metadata_path.exists():
        validate_fold_metadata(
            train,
            args.output,
            metadata_path,
            n_splits=args.folds,
            random_state=args.seed,
        )
    else:
        write_fold_metadata(
            train,
            args.output,
            metadata_path,
            n_splits=args.folds,
            random_state=args.seed,
        )
    print(
        f"Verified {len(assignments)} row assignments across {args.folds} folds; "
        f"CSV: {args.output}; metadata: {metadata_path}"
    )


if __name__ == "__main__":
    main()
