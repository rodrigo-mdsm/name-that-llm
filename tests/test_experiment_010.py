import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from name_that_llm.experiment_010 import (
    FEATURE_GROUPS,
    align_oof_to_training,
    build_ablation_pipeline,
    extract_selected_feature_matrix,
    per_class_deltas,
    retained_feature_names,
    summarize_predictions,
    validate_feature_groups,
)
from name_that_llm.stylometry import FEATURE_NAMES, extract_feature_matrix
from name_that_llm.validation import TARGET_LABELS


def test_feature_groups_partition_all_features_once():
    validate_feature_groups()
    names = [name for group in FEATURE_GROUPS.values() for name in group]
    assert len(names) == len(set(names)) == 30
    assert set(names) == set(FEATURE_NAMES)


def test_each_group_removal_retains_exact_complement_in_stable_order():
    for group, removed in FEATURE_GROUPS.items():
        retained = retained_feature_names(drop_group=group)
        assert retained == tuple(name for name in FEATURE_NAMES if name not in removed)
        assert not (set(retained) & set(removed))
    with pytest.raises(ValueError, match="unknown feature group"):
        retained_feature_names(drop_group="not_a_group")


def test_individual_feature_removal_drops_only_the_selected_feature():
    feature = "digit_ratio"
    retained = retained_feature_names(drop_group="numbers_formatting", drop_feature=feature)
    assert retained == tuple(name for name in FEATURE_NAMES if name != feature)
    assert len(retained) == len(FEATURE_NAMES) - 1
    with pytest.raises(ValueError, match="must belong"):
        retained_feature_names(drop_group="lexical", drop_feature=feature)


def test_selected_extraction_preserves_feature_values_and_order():
    text = ["A short sentence. Another!"]
    selected = ("digit_ratio", "word_count", "uppercase_ratio")
    matrix = extract_selected_feature_matrix(text, feature_names=selected)
    expected = extract_feature_matrix(text)
    indices = [FEATURE_NAMES.index(name) for name in selected]
    np.testing.assert_array_equal(matrix, expected[:, indices])
    with pytest.raises(ValueError, match="unknown stylometric features"):
        extract_selected_feature_matrix(text, feature_names=("made_up",))


def test_ablation_pipeline_clones_and_only_changes_numeric_columns():
    retained = retained_feature_names(drop_group="capitalization")
    pipeline = build_ablation_pipeline(retained)
    cloned = clone(pipeline)
    assert cloned.get_params()["features__stylometry__extract__kw_args"]["feature_names"] == retained
    assert cloned.get_params()["features__char__ngram_range"] == (2, 5)
    assert cloned.get_params()["features__word__min_df"] == 1
    assert cloned.get_params()["classifier__C"] == 1.0


def test_metrics_and_paired_class_deltas_are_consistent():
    truth = np.asarray(TARGET_LABELS * 2, dtype=object)
    prediction = truth.copy()
    folds = np.repeat([0, 1], len(TARGET_LABELS))
    metrics = summarize_predictions(truth, prediction, folds)
    assert metrics["pooled_oof"]["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["pooled_oof"]["accuracy"] == pytest.approx(1.0)
    assert metrics["mean_fold"]["macro_f1"] == pytest.approx(1.0)
    assert metrics["pooled_oof"]["per_class"][TARGET_LABELS[0]]["support"] == 2
    deltas = per_class_deltas(metrics, metrics)
    assert all(all(value == 0.0 for value in class_delta.values()) for class_delta in deltas.values())
    with pytest.raises(ValueError, match="equal non-zero"):
        summarize_predictions([TARGET_LABELS[0]], [], [0])


def test_oof_alignment_matches_source_ids_prompts_labels_and_folds():
    train = pd.DataFrame({
        "id": ["id-a", "id-b"],
        "prompt_id": ["prompt-1", "prompt-2"],
        "text": ["text a", "text b"],
        "model": [TARGET_LABELS[0], TARGET_LABELS[1]],
    })
    oof = pd.DataFrame({
        "id": ["id-b", "id-a"],
        "prompt_id": ["prompt-2", "prompt-1"],
        "fold": [1, 0],
        "y_true": [TARGET_LABELS[1], TARGET_LABELS[0]],
        "y_pred": [TARGET_LABELS[1], TARGET_LABELS[0]],
    })
    aligned = align_oof_to_training(oof, train, [0, 1], prediction_columns=("y_pred",))
    assert aligned.id.tolist() == train.id.tolist()
    assert aligned.y_true.tolist() == train.model.tolist()
    for column, values, message in (
        ("prompt_id", ["wrong", "prompt-1"], "prompt IDs"),
        ("y_true", [TARGET_LABELS[0], TARGET_LABELS[0]], "true labels"),
        ("fold", [0, 0], "fold assignments"),
        ("id", ["id-a", "id-a"], "unique"),
    ):
        changed = oof.copy()
        changed[column] = values
        with pytest.raises(ValueError, match=message):
            align_oof_to_training(changed, train, [0, 1], prediction_columns=("y_pred",))
