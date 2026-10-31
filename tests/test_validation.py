from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from name_that_llm.validation import (  # noqa: E402
    TARGET_LABELS,
    build_fold_assignments,
    calculate_metrics,
    folds_from_assignments,
    load_fold_assignments,
    make_group_folds,
    save_fold_assignments,
    source_data_fingerprint,
    write_fold_metadata,
)


@pytest.fixture
def balanced_frame() -> pd.DataFrame:
    rows = []
    for prompt_number in range(10):
        for label_number, label in enumerate(TARGET_LABELS):
            rows.append(
                {
                    "id": f"{prompt_number}-{label_number}",
                    "prompt_id": f"prompt-{prompt_number}",
                    "model": label,
                    "text": f"example {prompt_number} {label}",
                }
            )
    return pd.DataFrame(rows)


def test_five_folds_are_prompt_disjoint_and_cover_all_labels(
    balanced_frame: pd.DataFrame,
) -> None:
    folds = make_group_folds(
        balanced_frame["model"],
        balanced_frame["prompt_id"],
        n_splits=5,
        random_state=42,
    )
    assert len(folds) == 5
    for train_idx, valid_idx in folds:
        assert set(balanced_frame.iloc[train_idx].prompt_id).isdisjoint(
            set(balanced_frame.iloc[valid_idx].prompt_id)
        )
        assert set(balanced_frame.iloc[train_idx].model) == set(TARGET_LABELS)
        assert set(balanced_frame.iloc[valid_idx].model) == set(TARGET_LABELS)
        assert set(train_idx).isdisjoint(set(valid_idx))


def test_fold_generation_is_deterministic(balanced_frame: pd.DataFrame) -> None:
    first = build_fold_assignments(balanced_frame)
    second = build_fold_assignments(balanced_frame)
    pd.testing.assert_frame_equal(first, second)


def test_saved_fold_assignments_round_trip(
    balanced_frame: pd.DataFrame,
) -> None:
    assignments = build_fold_assignments(balanced_frame)
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        path = Path(temp_dir) / "folds.csv"
        save_fold_assignments(assignments, path)
        write_fold_metadata(balanced_frame, path)
        restored, folds = load_fold_assignments(path, balanced_frame)
        pd.testing.assert_frame_equal(restored, assignments)
        assert len(folds) == 5
        assert all(len(valid_idx) > 0 for _, valid_idx in folds)


def test_saved_assignments_reject_mismatched_source_rows(
    balanced_frame: pd.DataFrame,
) -> None:
    assignments = build_fold_assignments(balanced_frame)
    changed = balanced_frame.copy()
    changed.loc[0, "prompt_id"] = "different-prompt"
    with pytest.raises(ValueError, match="prompt IDs do not match"):
        folds_from_assignments(changed, assignments)


def test_splitter_fails_when_each_validation_fold_cannot_cover_labels() -> None:
    y = np.array(["a", "b", "a", "a", "a", "a"])
    groups = np.array(["g0", "g0", "g1", "g2", "g3", "g4"])
    with pytest.warns(UserWarning, match="less than n_splits"):
        with pytest.raises(ValueError, match="missing required labels"):
            make_group_folds(
                y,
                groups,
                n_splits=5,
                random_state=42,
                required_labels=("a", "b"),
            )


def test_source_fingerprint_detects_text_and_label_changes(
    balanced_frame: pd.DataFrame,
) -> None:
    baseline = source_data_fingerprint(balanced_frame)
    changed_text = balanced_frame.copy()
    changed_text.loc[0, "text"] = "modified source passage"
    assert source_data_fingerprint(changed_text) != baseline

    changed_label = balanced_frame.copy()
    changed_label.loc[0, "model"] = TARGET_LABELS[1]
    assert source_data_fingerprint(changed_label) != baseline


def test_loader_rejects_source_content_changes(
    balanced_frame: pd.DataFrame,
) -> None:
    assignments = build_fold_assignments(balanced_frame)
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        path = Path(temp_dir) / "folds.csv"
        save_fold_assignments(assignments, path)
        write_fold_metadata(balanced_frame, path)
        changed = balanced_frame.copy()
        changed.loc[0, "text"] = "changed while id and prompt stayed fixed"
        with pytest.raises(ValueError, match="source_data_fingerprint"):
            load_fold_assignments(path, changed)


def test_metadata_rejects_modified_fold_csv(
    balanced_frame: pd.DataFrame,
) -> None:
    assignments = build_fold_assignments(balanced_frame)
    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp_dir:
        path = Path(temp_dir) / "folds.csv"
        save_fold_assignments(assignments, path)
        write_fold_metadata(balanced_frame, path)
        altered = pd.read_csv(path)
        altered.loc[0, "fold"] = (int(altered.loc[0, "fold"]) + 1) % 5
        altered.to_csv(path, index=False)
        with pytest.raises(ValueError, match="fold_csv_sha256"):
            load_fold_assignments(path, balanced_frame)


def test_metrics_match_known_two_class_example() -> None:
    result = calculate_metrics(
        ["a", "a", "b", "b"],
        ["a", "b", "b", "b"],
        labels=("a", "b"),
    )
    assert result["balanced_accuracy"] == pytest.approx(0.75)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert result["per_class_recall"] == {"a": 0.5, "b": 1.0}
    np.testing.assert_array_equal(
        result["confusion_matrix"], np.array([[1, 1], [0, 2]])
    )


def test_metrics_reject_unknown_labels() -> None:
    with pytest.raises(ValueError, match="not in labels"):
        calculate_metrics(["a"], ["other"], labels=("a", "b"))
