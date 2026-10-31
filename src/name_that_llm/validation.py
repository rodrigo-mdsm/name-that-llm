"""Prompt-grouped folds and classification metrics for competition experiments."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

TARGET_LABELS: tuple[str, ...] = (
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
)

FOLD_COLUMNS = ("row_index", "id", "prompt_id", "fold")


def make_group_folds(
    y: Sequence[Any],
    groups: Sequence[Any],
    *,
    n_splits: int = 5,
    random_state: int = 42,
    required_labels: Sequence[Any] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified, group-disjoint folds and enforce validation label coverage.

    Labels and groups are used only to construct splits; ``groups`` must never be
    passed as a predictive feature. The default required labels are the 18 exact
    competition targets. No fallback splitter is selected automatically.
    """
    y_array = np.asarray(y)
    groups_array = np.asarray(groups)
    if y_array.ndim != 1 or groups_array.ndim != 1:
        raise ValueError("y and groups must be one-dimensional sequences")
    if len(y_array) != len(groups_array):
        raise ValueError("y and groups must have the same number of rows")
    if len(y_array) == 0:
        raise ValueError("cannot split an empty dataset")
    if pd.isna(y_array).any() or pd.isna(groups_array).any():
        raise ValueError("y and groups must not contain missing values")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(np.unique(groups_array)) < n_splits:
        raise ValueError(
            f"n_splits={n_splits} exceeds the number of distinct groups "
            f"({len(np.unique(groups_array))})"
        )

    labels = tuple(required_labels) if required_labels is not None else TARGET_LABELS
    actual_labels = set(np.unique(y_array).tolist())
    missing_from_data = [label for label in labels if label not in actual_labels]
    unexpected = sorted(actual_labels - set(labels), key=str)
    if missing_from_data or unexpected:
        raise ValueError(
            "target labels do not match the required label set; "
            f"missing={missing_from_data}, unexpected={unexpected}"
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    splits = list(splitter.split(np.zeros(len(y_array)), y_array, groups_array))
    _validate_splits(splits, y_array, groups_array, labels)
    return splits


def _validate_splits(
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    groups: np.ndarray,
    labels: Sequence[Any],
) -> None:
    all_indices = set(range(len(y)))
    for fold_number, (train_idx, valid_idx) in enumerate(splits):
        train_idx = np.asarray(train_idx)
        valid_idx = np.asarray(valid_idx)
        if np.intersect1d(train_idx, valid_idx).size:
            raise ValueError(f"fold {fold_number} has row-index overlap")
        if set(train_idx) | set(valid_idx) != all_indices:
            raise ValueError(f"fold {fold_number} does not partition all rows")
        overlap = set(groups[train_idx]).intersection(groups[valid_idx])
        if overlap:
            raise ValueError(
                f"fold {fold_number} has prompt overlap: {sorted(overlap, key=str)}"
            )
        present = set(np.unique(y[valid_idx]).tolist())
        missing = [label for label in labels if label not in present]
        train_present = set(np.unique(y[train_idx]).tolist())
        missing_train = [label for label in labels if label not in train_present]
        if missing or missing_train:
            raise ValueError(
                f"StratifiedGroupKFold fold {fold_number} is missing required "
                f"labels: training={missing_train}, validation={missing}; keep "
                "the requested split method unchanged and explicitly review "
                "an alternative."
            )


def build_fold_assignments(
    frame: pd.DataFrame,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    id_col: str = "id",
    group_col: str = "prompt_id",
    target_col: str = "model",
) -> pd.DataFrame:
    """Return one persisted validation-fold assignment per source row."""
    required = {id_col, group_col, target_col}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"training frame is missing required columns: {sorted(missing)}")
    if frame[id_col].isna().any() or frame[id_col].duplicated().any():
        raise ValueError(f"{id_col} must be non-null and unique")

    splits = make_group_folds(
        frame[target_col].to_numpy(),
        frame[group_col].to_numpy(),
        n_splits=n_splits,
        random_state=random_state,
    )
    fold_by_row = np.full(len(frame), -1, dtype=np.int64)
    for fold_number, (_, valid_idx) in enumerate(splits):
        if np.any(fold_by_row[valid_idx] != -1):
            raise ValueError("a row was assigned to validation more than once")
        fold_by_row[valid_idx] = fold_number
    if np.any(fold_by_row < 0):
        raise ValueError("some rows were not assigned to a validation fold")

    return pd.DataFrame(
        {
            "row_index": np.arange(len(frame), dtype=np.int64),
            "id": frame[id_col].to_numpy(),
            "prompt_id": frame[group_col].to_numpy(),
            "fold": fold_by_row,
        },
        columns=FOLD_COLUMNS,
    )


def folds_from_assignments(
    frame: pd.DataFrame,
    assignments: pd.DataFrame,
    *,
    id_col: str = "id",
    group_col: str = "prompt_id",
    target_col: str = "model",
    required_labels: Sequence[Any] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reconstruct and validate folds from a saved assignment table."""
    missing = set(FOLD_COLUMNS).difference(assignments.columns)
    if missing:
        raise ValueError(f"assignment table is missing columns: {sorted(missing)}")
    if len(assignments) != len(frame):
        raise ValueError("assignment row count does not match training frame")
    ordered = assignments.sort_values("row_index", kind="stable").reset_index(drop=True)
    if not np.array_equal(ordered["row_index"].to_numpy(), np.arange(len(frame))):
        raise ValueError("row_index must contain each source row index exactly once")
    if not np.array_equal(ordered["id"].to_numpy(), frame[id_col].to_numpy()):
        raise ValueError("saved IDs do not match the current training row order")
    if not np.array_equal(
        ordered["prompt_id"].to_numpy(), frame[group_col].to_numpy()
    ):
        raise ValueError("saved prompt IDs do not match the current training data")

    fold_values = ordered["fold"].to_numpy()
    unique_folds = np.unique(fold_values)
    expected_folds = np.arange(len(unique_folds))
    if not np.array_equal(unique_folds, expected_folds):
        raise ValueError("fold values must be contiguous integers starting at zero")
    labels = tuple(required_labels) if required_labels is not None else TARGET_LABELS
    y = frame[target_col].to_numpy()
    groups = frame[group_col].to_numpy()
    splits = []
    for fold_number in unique_folds:
        valid_idx = np.flatnonzero(fold_values == fold_number)
        train_idx = np.flatnonzero(fold_values != fold_number)
        splits.append((train_idx, valid_idx))
    _validate_splits(splits, y, groups, labels)
    return splits


def save_fold_assignments(assignments: pd.DataFrame, path: str | Path) -> None:
    """Write assignments as CSV, creating the parent directory when needed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(destination, index=False)


def source_data_fingerprint(
    frame: pd.DataFrame,
    *,
    columns: Sequence[str] = ("id", "prompt_id", "text", "model"),
) -> str:
    """Hash ordered source schema and values so fold artifacts bind to the data."""
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"source frame is missing fingerprint columns: {sorted(missing)}")
    source = frame.loc[:, list(columns)]
    if source.isna().any().any():
        raise ValueError("source fingerprint columns must not contain missing values")
    payload = {
        "columns": list(columns),
        "dtypes": [str(source[column].dtype) for column in columns],
        "row_count": len(source),
        "rows": source.astype(object).values.tolist(),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_fold_metadata(
    frame: pd.DataFrame,
    fold_csv_path: str | Path,
    metadata_path: str | Path | None = None,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    target_col: str = "model",
    group_col: str = "prompt_id",
) -> Path:
    """Write provenance for an existing fold CSV without changing that CSV."""
    fold_path = Path(fold_csv_path)
    if not fold_path.is_file():
        raise FileNotFoundError(f"fold CSV does not exist: {fold_path}")
    metadata_file = (
        Path(metadata_path) if metadata_path is not None else fold_path.with_suffix(".json")
    )
    # Validate the assignments against the current source before attesting to them.
    assignments = pd.read_csv(fold_path)
    folds = folds_from_assignments(
        frame,
        assignments,
        target_col=target_col,
        group_col=group_col,
    )
    if len(folds) != n_splits:
        raise ValueError(
            f"fold CSV contains {len(folds)} folds; metadata requests {n_splits}"
        )
    expected_assignments = build_fold_assignments(
        frame,
        n_splits=n_splits,
        random_state=random_state,
        target_col=target_col,
        group_col=group_col,
    )
    try:
        pd.testing.assert_frame_equal(
            assignments.sort_values("row_index", kind="stable").reset_index(drop=True),
            expected_assignments,
        )
    except AssertionError as error:
        raise ValueError(
            "fold CSV assignments do not match the configured deterministic splitter"
        ) from error
    metadata = {
        "metadata_schema_version": 1,
        "splitter": {
            "name": "StratifiedGroupKFold",
            "n_splits": n_splits,
            "shuffle": True,
            "random_state": random_state,
        },
        "target_column": target_col,
        "grouping_column": group_col,
        "source_data_fingerprint": source_data_fingerprint(frame),
        "fold_csv_sha256": _sha256_file(fold_path),
        "source_row_count": len(frame),
        "official_class_labels": list(TARGET_LABELS),
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
    }
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata_file


def validate_fold_metadata(
    frame: pd.DataFrame,
    fold_csv_path: str | Path,
    metadata_path: str | Path,
    *,
    n_splits: int = 5,
    random_state: int = 42,
    target_col: str = "model",
    group_col: str = "prompt_id",
) -> dict[str, Any]:
    """Fail closed if provenance or either fingerprint disagrees with this run."""
    fold_path = Path(fold_csv_path)
    metadata_file = Path(metadata_path)
    if not metadata_file.is_file():
        raise FileNotFoundError(f"fold metadata sidecar does not exist: {metadata_file}")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    expected = {
        "metadata_schema_version": 1,
        "splitter": {
            "name": "StratifiedGroupKFold",
            "n_splits": n_splits,
            "shuffle": True,
            "random_state": random_state,
        },
        "target_column": target_col,
        "grouping_column": group_col,
        "source_data_fingerprint": source_data_fingerprint(frame),
        "fold_csv_sha256": _sha256_file(fold_path),
        "source_row_count": len(frame),
        "official_class_labels": list(TARGET_LABELS),
    }
    differences = {
        key: {"expected": value, "found": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if differences:
        raise ValueError(f"fold provenance metadata mismatch: {differences}")
    versions = metadata.get("versions")
    required_versions = {"python", "scikit_learn", "pandas"}
    if not isinstance(versions, dict) or not required_versions.issubset(versions):
        raise ValueError(
            "fold provenance metadata is missing runtime versions: "
            f"{sorted(required_versions)}"
        )
    return metadata


def load_fold_assignments(
    path: str | Path,
    frame: pd.DataFrame,
    *,
    metadata_path: str | Path | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    id_col: str = "id",
    group_col: str = "prompt_id",
    target_col: str = "model",
    required_labels: Sequence[Any] | None = None,
) -> tuple[pd.DataFrame, list[tuple[np.ndarray, np.ndarray]]]:
    """Read saved assignments and return the validated table and split indices."""
    assignments = pd.read_csv(path)
    if metadata_path is None:
        metadata_path = Path(path).with_suffix(".json")
    validate_fold_metadata(
        frame,
        path,
        metadata_path,
        n_splits=n_splits,
        random_state=random_state,
        target_col=target_col,
        group_col=group_col,
    )
    splits = folds_from_assignments(
        frame,
        assignments,
        id_col=id_col,
        group_col=group_col,
        target_col=target_col,
        required_labels=required_labels,
    )
    if len(splits) != n_splits:
        raise ValueError(
            f"fold artifact contains {len(splits)} folds; expected {n_splits}"
        )
    return assignments, splits


def calculate_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    labels: Sequence[Any] = TARGET_LABELS,
) -> dict[str, Any]:
    """Calculate balanced accuracy, macro F1, class recalls and confusion matrix."""
    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)
    labels = tuple(labels)
    if true_array.ndim != 1 or pred_array.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional sequences")
    if len(true_array) != len(pred_array):
        raise ValueError("y_true and y_pred must have the same number of rows")
    if len(true_array) == 0:
        raise ValueError("metrics require at least one row")
    unknown = (set(np.unique(true_array)) | set(np.unique(pred_array))) - set(labels)
    if unknown:
        raise ValueError(f"observed labels are not in labels: {sorted(unknown, key=str)}")

    recalls = recall_score(
        true_array, pred_array, labels=labels, average=None, zero_division=0
    )
    return {
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(
            f1_score(
                true_array,
                pred_array,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "per_class_recall": dict(zip(labels, recalls.astype(float).tolist())),
        "confusion_matrix": confusion_matrix(
            true_array, pred_array, labels=labels
        ),
        "labels": labels,
    }
