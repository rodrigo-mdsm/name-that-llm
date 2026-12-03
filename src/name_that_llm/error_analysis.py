"""Reusable checks and summaries for paired out-of-fold predictions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ALIGNMENT_COLUMNS = ("id", "prompt_id", "fold", "y_true")


def align_oof(
    left: pd.DataFrame,
    right: pd.DataFrame,
    labels: Sequence[str],
    left_prediction: str = "y_pred",
    right_prediction: str = "y_pred",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return rows in identical ID order or fail on any pairing ambiguity."""
    required = set(ALIGNMENT_COLUMNS) | {left_prediction}
    if missing := required.difference(left.columns):
        raise ValueError(f"left OOF data missing columns: {sorted(missing)}")
    required = set(ALIGNMENT_COLUMNS) | {right_prediction}
    if missing := required.difference(right.columns):
        raise ValueError(f"right OOF data missing columns: {sorted(missing)}")
    for name, frame in (("left", left), ("right", right)):
        if frame["id"].isna().any() or frame["id"].duplicated().any():
            raise ValueError(f"{name} OOF IDs must be non-null and unique")
    a = left.sort_values("id").reset_index(drop=True)
    b = right.sort_values("id").reset_index(drop=True)
    if not a["id"].equals(b["id"]):
        raise ValueError("OOF ID coverage differs")
    for column in ("prompt_id", "fold", "y_true"):
        if not a[column].equals(b[column]):
            raise ValueError(f"OOF alignment differs for {column}")
    known = set(labels)
    for name, frame, prediction in (("left", a, left_prediction), ("right", b, right_prediction)):
        if not set(frame["y_true"]).issubset(known) or not set(frame[prediction]).issubset(known):
            raise ValueError(f"{name} OOF labels contain unknown classes")
    return a, b


def class_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> pd.DataFrame:
    """Compute support, precision, recall, F1 and row-normalized confusion."""
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0
    )
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": support}, index=list(labels))


def paired_outcomes(y_true: Sequence[str], baseline: Sequence[str], candidate: Sequence[str]) -> dict[str, int]:
    """Count paired correctness outcomes without assuming independent rows."""
    truth, base, cand = map(np.asarray, (y_true, baseline, candidate))
    if not (len(truth) == len(base) == len(cand)):
        raise ValueError("paired prediction arrays must have equal length")
    base_ok, cand_ok = base == truth, cand == truth
    return {
        "corrected": int((~base_ok & cand_ok).sum()),
        "regressed": int((base_ok & ~cand_ok).sum()),
        "wrong_both": int((~base_ok & ~cand_ok).sum()),
        "correct_both": int((base_ok & cand_ok).sum()),
        "baseline_only_correct": int((base_ok & ~cand_ok).sum()),
        "candidate_only_correct": int((~base_ok & cand_ok).sum()),
    }


def transition_counts(y_true: Sequence[str], before: Sequence[str], after: Sequence[str]) -> pd.DataFrame:
    """Count (truth, previous prediction, new prediction) transitions."""
    frame = pd.DataFrame({"y_true": y_true, "before": before, "after": after})
    return frame.groupby(["y_true", "before", "after"], observed=True).size().rename("count").reset_index()


def normalized_confusion(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> pd.DataFrame:
    """Return per-true-class normalized confusion in the supplied order."""
    matrix = confusion_matrix(y_true, y_pred, labels=list(labels), normalize="true")
    return pd.DataFrame(matrix, index=list(labels), columns=list(labels))
